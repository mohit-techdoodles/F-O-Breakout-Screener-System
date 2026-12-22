"""
Module: live_automation_workflow.py
Part II of Technical Specification: Live Automation, Dual-Trigger Scheduled Alerts & Telegram Push.

Implements:
  - `send_telegram_alert(setups, header)` (TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID strictly from env)
  - NSE Holiday Guard (skips weekend/NSE holidays cleanly with zero stale alerts)
  - `run_intraday_ih_scan()` (10:16 AM IST): Top 3 Initial Hour + Monday 1st-Hour Red/R1 setups
  - `run_eod_swing_scan()` (03:35 PM IST): Top 5 EOD Swing + Sector Rotation + Confluence Score setups
  - CLI entrypoint: `python live_automation_workflow.py --job intraday_ih_scan|eod_swing_scan [--dry-run]`
"""

import argparse
import datetime
import html
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from fo_stocks import TOP_30_LIQUID, get_fo_universe
from screener_v2_engine import (
    fetch_daily_1y_data_v2,
    fetch_intraday_data_v2,
    fetch_universe_data_v2,
)
import dual_30w_sma_gatekeeper_engine
from swing_optimization_filters import fetch_benchmark_daily_data
from sector_rotation_engine import RotationConfig, apply_sector_gatekeeper, run_sector_rotation_pipeline
import monday_r1_rejection_scanner
import spot_fut_email_alerts
import telegram_bot_watchlist
from fno_derivatives_risk_layer import (
    MAX_RISK_INR,
    ROLLOVER_DAYS_THRESHOLD,
    enrich_screener_v2_with_risk_layer,
    is_nse_trading_day,
)
from master_confluence_dedup import (
    DEFAULT_COOLDOWN_DB_PATH,
    enrich_master_confluence_df,
    should_dispatch_alert,
)


def send_telegram_alert(
    setups: List[Dict[str, Any]],
    header: str,
    broadcast_authorized: bool = False,
) -> bool:
    """
    Spec Section 2.2 Telegram Push Dispatcher.
    Reads `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` strictly from environment variables.
    When `broadcast_authorized=True`, also sends to every user chat registered via `/start`.
    Returns True if dispatched, False if setups empty or credentials absent.
    """
    if not setups:
        return False

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not bot_token:
        raise EnvironmentError("TELEGRAM_BOT_TOKEN environment variable must be set.")

    bot_id = bot_token.split(":", 1)[0].strip() if ":" in bot_token else ""
    env_cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if broadcast_authorized:
        cfg = telegram_bot_watchlist.load_telegram_watchlist_config()
        targets = telegram_bot_watchlist._resolve_target_chat_ids(cfg, bot_token=bot_token)
        if not targets:
            if env_cid and env_cid == bot_id:
                raise ValueError(
                    "TELEGRAM_CHAT_ID matches your bot's own ID (bots cannot message themselves). "
                    "Send /start to your bot or set TELEGRAM_CHAT_ID to your personal user chat ID."
                )
            raise EnvironmentError(
                "TELEGRAM_CHAT_ID or at least one /start-registered Telegram chat is required."
            )
    else:
        chat_id = env_cid
        if bot_id and chat_id == bot_id:
            valid_auth = [
                c for c in telegram_bot_watchlist.load_telegram_watchlist_config().get("authorized_chat_ids", [])
                if c and c != bot_id
            ]
            if valid_auth:
                chat_id = valid_auth[0]
            else:
                raise ValueError(
                    "TELEGRAM_CHAT_ID matches your bot's own ID (bots cannot message themselves). "
                    "Send /start to your bot or set TELEGRAM_CHAT_ID to your personal user chat ID."
                )
        if not chat_id:
            raise EnvironmentError(
                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables must be set."
            )
        targets = [chat_id]

    lines = [f"<b>{html.escape(header)}</b>", ""]
    for idx, s in enumerate(setups, start=1):
        sym = html.escape(str(s.get("symbol", "")))
        direction = html.escape(str(s.get("direction", "")))
        contract = html.escape(str(s.get("contract_series", "")))
        ivp_tag = html.escape(str(s.get("ivp_tag", "")))
        lines.append(
            f"{idx}. <b>{sym}</b> ({direction}) | Score: {s['score']}/100\n"
            f"   Entry: {s['entry']} | SL: {s['sl']} | T1: {s['t1']} | T2: {s['t2']}\n"
            f"   Contract: {contract} | IVP: {s['ivp']}% ({ivp_tag})\n"
            f"   Lots: {s['recommended_lots']} (Risk/Lot: ₹{s['risk_per_lot_inr']})"
        )

    msg_text = "\n".join(lines)
    sent_any = False
    for target_cid in targets:
        payload = {
            "chat_id": target_cid,
            "text": msg_text,
            "parse_mode": "HTML",
        }
        resp = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json=payload,
            timeout=15,
        )
        if not resp.ok:
            err_txt = f"Telegram API error ({resp.status_code}) for chat_id={target_cid}: {resp.text}"
            print(err_txt)
            if not broadcast_authorized:
                resp.raise_for_status()
            continue
        sent_any = True
    return sent_any


def _dataframe_to_alert_payloads(df_top: pd.DataFrame, setup_override: Optional[str] = None) -> List[Dict[str, Any]]:
    """Converts enriched Risk-Layer DataFrame rows into Telegram payload dictionaries."""
    payloads: List[Dict[str, Any]] = []
    if df_top is None or df_top.empty:
        return payloads

    for _, r in df_top.iterrows():
        payloads.append({
            "symbol": str(r.get("Symbol", "")),
            "direction": str(r.get("Risk_Direction", "BULLISH")),
            "setup_type": setup_override or str(r.get("Primary_Setup_Type", "SCREENER_V2")),
            "score": round(float(r.get("Confluence_Score", 0.0)), 1),
            "master_score": int(r.get("Master_Confluence_Score", 0) or 0),
            "structural_state": str(r.get("Master_Structural_State", "NONE")),
            "entry": round(float(r.get("Plan_Entry", 0.0)), 2),
            "sl": round(float(r.get("Plan_SL", 0.0)), 2),
            "t1": round(float(r.get("Plan_T1", 0.0)), 2),
            "t2": round(float(r.get("Plan_T2", 0.0)), 2),
            "contract_series": str(r.get("Contract_Series", "CURRENT_MONTH")),
            "ivp": round(float(r.get("IVP", 50.0)), 1),
            "ivp_tag": str(r.get("IVP_Tag", "NEUTRAL_STANDARD")),
            "recommended_lots": int(r.get("Recommended_Lots", 0)),
            "risk_per_lot_inr": round(float(r.get("Risk_Per_Lot_INR", 0.0)), 2),
        })
    return payloads


def _build_per_symbol_daily_map(daily_raw: Any, symbols: List[str]) -> Dict[str, pd.DataFrame]:
    """Splits MultiIndex yfinance daily download into per-symbol DataFrames for 252d HVP calculation."""
    out: Dict[str, pd.DataFrame] = {}
    if isinstance(daily_raw, dict):
        return daily_raw
    if daily_raw is None or not isinstance(daily_raw, pd.DataFrame) or daily_raw.empty:
        return out
    for sym in symbols:
        yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
        try:
            if isinstance(daily_raw.columns, pd.MultiIndex):
                if yf_sym in daily_raw.columns.levels[0]:
                    out[sym] = daily_raw[yf_sym].dropna(how="all")
                elif "Ticker" in daily_raw.columns.names:
                    out[sym] = daily_raw.xs(yf_sym, axis=1, level="Ticker").dropna(how="all")
        except Exception:
            pass
    return out


def _fetch_universe_bundle(syms: List[str]) -> Dict[str, Any]:
    """Fetches daily, intraday, benchmark, and computed Screener V2 data in a single pass."""
    d_1y = fetch_daily_1y_data_v2(syms)
    d_intra = fetch_intraday_data_v2(syms, timeframe="15m")
    d_bench = fetch_benchmark_daily_data("NIFTY_TOTAL_MARKET")
    raw_df, _ = fetch_universe_data_v2(
        syms, timeframe="15m", df_1y=d_1y, df_intraday=d_intra, df_benchmark=d_bench
    )
    return {
        "d_1y": d_1y,
        "d_intra": d_intra,
        "d_bench": d_bench,
        "raw_df": raw_df,
    }


def _filter_cooldown_candidates(
    df_candidates: pd.DataFrame,
    cooldown_sec: int,
    cooldown_db_path: str = DEFAULT_COOLDOWN_DB_PATH,
    min_master_score: float = 65.0,
    top_n: int = 5,
    record_if_dispatched: bool = True,
) -> pd.DataFrame:
    """Rank candidates by Master_Confluence_Score DESC and enforce SQLite cooldown/upgrade rules."""
    if df_candidates is None or df_candidates.empty:
        return pd.DataFrame()
    work = df_candidates.copy()
    if "Master_Confluence_Score" not in work.columns:
        work = enrich_master_confluence_df(work)
    sort_cols = ["Master_Confluence_Score"]
    if "Confluence_Score" in work.columns:
        sort_cols.append("Confluence_Score")
    work = work.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))

    kept_idx: List[Any] = []
    for idx, row in work.iterrows():
        sym = str(row.get("Symbol", "")).strip()
        if not sym:
            continue
        state = str(row.get("Master_Structural_State", "NONE"))
        m_score = float(row.get("Master_Confluence_Score", 0) or 0.0)
        if should_dispatch_alert(
            db_path=cooldown_db_path,
            symbol=sym,
            new_state=state,
            new_score=m_score,
            min_score=min_master_score,
            cooldown_sec=cooldown_sec,
            record_if_dispatched=record_if_dispatched,
        ):
            kept_idx.append(idx)
            if len(kept_idx) >= int(top_n):
                break
    return work.loc[kept_idx].reset_index(drop=True) if kept_idx else work.iloc[0:0].copy()


def run_intraday_ih_scan(
    universe_symbols: Optional[List[str]] = None,
    max_risk_inr: float = MAX_RISK_INR,
    rollover_days: int = ROLLOVER_DAYS_THRESHOLD,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
    precomputed_bundle: Optional[Dict[str, Any]] = None,
    cooldown_db_path: str = DEFAULT_COOLDOWN_DB_PATH,
    use_cooldown_gate: bool = True,
    min_master_score: float = 65.0,
) -> Dict[str, Any]:
    """
    Job 1 (10:16 AM IST): Runs Initial Hour Breakout/Break-in and Monday 1st-Hour Red /
    Weekly R1 Rejection filters, enriches with NSE F&O Risk Layer & Master Confluence,
    applies SQLite 4h (14400s) cooldown deduplication, and pushes Top 3 to Telegram.
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {"status": "skipped_holiday", "date": str(now_ist.date()), "setups": []}

    syms = universe_symbols if universe_symbols is not None else get_fo_universe()
    bundle = precomputed_bundle if precomputed_bundle is not None else _fetch_universe_bundle(syms)
    d_1y = bundle["d_1y"]
    raw_df = bundle["raw_df"].copy() if isinstance(bundle.get("raw_df"), pd.DataFrame) else pd.DataFrame()
    if raw_df.empty:
        return {"status": "no_data", "date": str(now_ist.date()), "setups": []}

    try:
        record_midweek_unconfirmed_tickers(raw_df, now_ist=now_ist)
    except Exception:
        pass

    daily_map = _build_per_symbol_daily_map(d_1y, syms)
    try:
        record_midweek_unconfirmed_tickers(raw_df, now_ist=now_ist)
    except Exception:
        pass
    enriched = enrich_screener_v2_with_risk_layer(
        raw_df,
        daily_cache=daily_map,
        max_risk_inr=max_risk_inr,
        rollover_days=rollover_days,
    )
    enriched = enrich_master_confluence_df(enriched)

    # Filter Initial Hour active breakouts/breakins
    ih_mask = (
        (enriched.get("Opt_A_Bull", False) == True)
        | (enriched.get("Opt_A_Bear", False) == True)
        | (enriched.get("Opt_B_Bull", False) == True)
        | (enriched.get("Opt_B_Bear", False) == True)
        | (enriched.get("Opt_C_Bull", False) == True)
        | (enriched.get("Opt_C_Bear", False) == True)
    )

    # On Mondays, merge Monday 1st-Hour Red / Weekly R1 Rejections cleanly
    mon_r1_syms = set()
    if now_ist.weekday() == 0:
        try:
            df_mon = monday_r1_rejection_scanner.run_scanner(syms[:40])
            if not df_mon.empty and "symbol" in df_mon.columns:
                mon_r1_syms = set(df_mon["symbol"].astype(str).str.upper().tolist())
        except Exception:
            mon_r1_syms = set()

    if mon_r1_syms:
        mon_mask = enriched["Symbol"].astype(str).str.upper().isin(mon_r1_syms)
        enriched.loc[mon_mask, "Confluence_Score"] = (enriched.loc[mon_mask, "Confluence_Score"] + 15.0).clip(upper=100.0)
        enriched.loc[mon_mask, "Primary_Setup_Type"] = "MON_1H_R1_REJ"
        enriched.loc[mon_mask, "Risk_Direction"] = "BEARISH"
        ih_mask = ih_mask | mon_mask

    candidates = enriched[
        ih_mask & (enriched["Actionable"] == True) & (enriched["Is_In_Ban"] == False)
    ]
    if use_cooldown_gate:
        actionable = _filter_cooldown_candidates(
            candidates,
            cooldown_sec=14400,
            cooldown_db_path=cooldown_db_path,
            min_master_score=min_master_score,
            top_n=3,
            record_if_dispatched=send_alert,
        )
    else:
        actionable = candidates.sort_values(
            by=["Master_Confluence_Score", "Confluence_Score"], ascending=[False, False]
        ).head(3)

    setups = _dataframe_to_alert_payloads(actionable)
    dispatched = False
    if send_alert and setups:
        dispatched = send_telegram_alert(
            setups,
            header=f"10:16 AM IST — Intraday IH & R1 Top {len(setups)} Setups ({now_ist.strftime('%d %b %Y')})",
            broadcast_authorized=True,
        )

    return {
        "status": "ok",
        "date": str(now_ist.date()),
        "count": len(setups),
        "dispatched": dispatched,
        "setups": setups,
    }


def run_eod_swing_scan(
    universe_symbols: Optional[List[str]] = None,
    max_risk_inr: float = MAX_RISK_INR,
    rollover_days: int = ROLLOVER_DAYS_THRESHOLD,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
    precomputed_bundle: Optional[Dict[str, Any]] = None,
    cooldown_db_path: str = DEFAULT_COOLDOWN_DB_PATH,
    use_cooldown_gate: bool = True,
    min_master_score: float = 65.0,
) -> Dict[str, Any]:
    """
    Job 2 (03:35 PM IST): Refreshes Sector Rotation, Weekly Swing filters, and 0-100 Confluence Scores.
    Enriches with F&O Risk Layer and pushes Top 5 next-day swing setups to Telegram.
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {"status": "skipped_holiday", "date": str(now_ist.date()), "setups": []}

    syms = universe_symbols if universe_symbols is not None else get_fo_universe()
    bundle = precomputed_bundle if precomputed_bundle is not None else _fetch_universe_bundle(syms)
    d_1y = bundle["d_1y"]
    raw_df = bundle["raw_df"].copy() if isinstance(bundle.get("raw_df"), pd.DataFrame) else pd.DataFrame()
    if raw_df.empty:
        return {"status": "no_data", "date": str(now_ist.date()), "setups": []}

    try:
        record_midweek_unconfirmed_tickers(raw_df, now_ist=now_ist)
    except Exception:
        pass

    try:
        rot_res = run_sector_rotation_pipeline(
            cfg=RotationConfig(),
            daily_stock_data=d_1y,
            period="1y",
            use_parquet_cache=False,
        )
        raw_df = apply_sector_gatekeeper(raw_df, rot_res.get("summary_df", pd.DataFrame()), mode="Off")
    except Exception:
        pass

    daily_map = _build_per_symbol_daily_map(d_1y, syms)
    try:
        record_midweek_unconfirmed_tickers(raw_df, now_ist=now_ist)
    except Exception:
        pass
    enriched = enrich_screener_v2_with_risk_layer(
        raw_df,
        daily_cache=daily_map,
        max_risk_inr=max_risk_inr,
        rollover_days=rollover_days,
    )
    enriched = enrich_master_confluence_df(enriched)

    candidates = enriched[
        (enriched["Actionable"] == True) & (enriched["Is_In_Ban"] == False) & (enriched["Confluence_Score"] >= 20.0)
    ]
    if use_cooldown_gate:
        actionable = _filter_cooldown_candidates(
            candidates,
            cooldown_sec=86400,
            cooldown_db_path=cooldown_db_path,
            min_master_score=min_master_score,
            top_n=5,
            record_if_dispatched=send_alert,
        )
    else:
        actionable = candidates.sort_values(
            by=["Master_Confluence_Score", "Confluence_Score"], ascending=[False, False]
        ).head(5)

    setups = _dataframe_to_alert_payloads(actionable)
    dispatched = False
    if send_alert and setups:
        dispatched = send_telegram_alert(
            setups,
            header=f"03:35 PM IST — EOD Swing Top {len(setups)} Setups ({now_ist.strftime('%d %b %Y')})",
            broadcast_authorized=True,
        )

    return {
        "status": "ok",
        "date": str(now_ist.date()),
        "count": len(setups),
        "dispatched": dispatched,
        "setups": setups,
    }


def run_combined_scan(
    scan_kind: str,
    universe_symbols: Optional[List[str]] = None,
    max_risk_inr: float = MAX_RISK_INR,
    rollover_days: int = ROLLOVER_DAYS_THRESHOLD,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
) -> Dict[str, Any]:
    """
    Runs Telegram F&O scan + Spot/Future .70/.75 email scan in a single data-fetch pass.
    `scan_kind` must be 'intraday_ih_and_email' (10:16 AM IST) or 'eod_swing_and_email' (03:35 PM IST).
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {
            "status": "skipped_holiday",
            "date": str(now_ist.date()),
            "telegram": {"status": "skipped_holiday", "setups": []},
            "email": {"status": "skipped_holiday", "matched_count": 0},
        }

    syms = universe_symbols if universe_symbols is not None else get_fo_universe()
    bundle = _fetch_universe_bundle(syms)

    if scan_kind == "intraday_ih_and_email":
        tg_res = run_intraday_ih_scan(
            universe_symbols=syms,
            max_risk_inr=max_risk_inr,
            rollover_days=rollover_days,
            send_alert=send_alert,
            skip_holiday_check=True,
            precomputed_bundle=bundle,
        )
        sess_lbl = "Intraday Check"
    elif scan_kind == "eod_swing_and_email":
        tg_res = run_eod_swing_scan(
            universe_symbols=syms,
            max_risk_inr=max_risk_inr,
            rollover_days=rollover_days,
            send_alert=send_alert,
            skip_holiday_check=True,
            precomputed_bundle=bundle,
        )
        sess_lbl = "Closing Summary"
    else:
        raise ValueError(f"Unsupported combined scan_kind: {scan_kind}")

    try:
        email_res = spot_fut_email_alerts.run_spot_fut_70_75_email_scan(
            session_label=sess_lbl,
            precomputed_df=bundle.get("raw_df"),
            send_email=send_alert,
            skip_holiday_check=True,
        )
    except Exception as exc:
        email_res = {
            "status": "email_error",
            "date": str(now_ist.date()),
            "evaluated_count": 0,
            "matched_count": 0,
            "dispatched": False,
            "error": str(exc),
        }

    return {
        "status": "ok",
        "date": str(now_ist.date()),
        "telegram": tg_res,
        "email": email_res,
    }


def record_midweek_unconfirmed_tickers(
    raw_df: Optional[pd.DataFrame],
    now_ist: Optional[datetime.datetime] = None,
    config_path: Optional[Path] = None,
) -> int:
    """Persist symbols flagged UNCONFIRMED_BULL / UNCONFIRMED_BEAR Mon-Thu for Friday 15:15 IST Weekly Lock."""
    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return 0
    if "Weekly_Confirm_Status" not in raw_df.columns or "Symbol" not in raw_df.columns:
        return 0

    dt_ist = now_ist or datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if dt_ist.weekday() >= 4:
        return 0

    unconf = raw_df[raw_df["Weekly_Confirm_Status"].astype(str).isin(("UNCONFIRMED_BULL", "UNCONFIRMED_BEAR"))]
    if unconf.empty:
        return 0

    iso_y, iso_w, _ = dt_ist.isocalendar()
    week_key = f"{iso_y}-W{iso_w:02d}"
    cfg = telegram_bot_watchlist.load_telegram_watchlist_config(config_path=config_path)
    tracker = cfg.setdefault("unconfirmed_week_tracker", {})
    wk_map = tracker.setdefault(week_key, {})
    added = 0
    for _, row in unconf.iterrows():
        sym = str(row.get("Symbol", "")).replace(".NS", "").strip().upper()
        if not sym:
            continue
        wk_map[sym] = {
            "status": str(row.get("Weekly_Confirm_Status")),
            "sma_30w": float(row.get("Stock_30W_SMA", 0.0)) if pd.notna(row.get("Stock_30W_SMA")) else None,
            "ltp": float(row.get("LTP", 0.0)) if pd.notna(row.get("LTP")) else None,
            "recorded_date": str(dt_ist.date()),
        }
        added += 1
    if added > 0:
        telegram_bot_watchlist.save_telegram_watchlist_config(cfg, config_path=config_path)
    return added


def run_friday_weekly_lock_scan(
    universe_symbols: Optional[List[str]] = None,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
    precomputed_bundle: Optional[Dict[str, Any]] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Spec Section 7.2 (Friday 3:15 PM IST Weekly Lock Alert):
    Re-evaluates tickers flagged UNCONFIRMED earlier in the week (plus active crossers)
    and dispatches a summary separating confirmed holds into the weekly close vs failed traps.
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {"status": "skipped_holiday", "date": str(now_ist.date()), "confirmed_count": 0, "failed_count": 0, "dispatched": False}

    iso_y, iso_w, _ = now_ist.isocalendar()
    week_key = f"{iso_y}-W{iso_w:02d}"
    cfg = telegram_bot_watchlist.load_telegram_watchlist_config(config_path=config_path)
    tracked_week = (cfg.get("unconfirmed_week_tracker") or {}).get(week_key, {})
    tracked_syms = [str(k).upper() for k in tracked_week.keys()]

    syms = universe_symbols if universe_symbols is not None else get_fo_universe()
    scan_syms = list(dict.fromkeys([str(s).strip().upper() for s in syms] + tracked_syms))

    if precomputed_bundle is not None:
        d_1y = precomputed_bundle.get("d_1y", pd.DataFrame())
        raw_df = precomputed_bundle.get("raw_df", pd.DataFrame())
    else:
        d_1y = fetch_daily_1y_data_v2(scan_syms)
        raw_df = pd.DataFrame()

    daily_map = _build_per_symbol_daily_map(d_1y, scan_syms)
    ltp_map: Dict[str, float] = {}
    if isinstance(raw_df, pd.DataFrame) and not raw_df.empty and "Symbol" in raw_df.columns and "LTP" in raw_df.columns:
        for _, r in raw_df.iterrows():
            if pd.notna(r.get("LTP")):
                ltp_map[str(r["Symbol"]).strip().upper()] = float(r["LTP"])

    confirmed_holds: List[Dict[str, Any]] = []
    failed_traps: List[Dict[str, Any]] = []
    still_unconfirmed: List[Dict[str, Any]] = []

    eval_syms = tracked_syms if tracked_syms else scan_syms
    for sym in eval_syms:
        df_d = daily_map.get(sym)
        if df_d is None or not isinstance(df_d, pd.DataFrame) or df_d.empty or "Close" not in df_d.columns:
            continue
        live_ltp = ltp_map.get(sym)
        curr_px = float(live_ltp) if live_ltp else float(pd.to_numeric(df_d["Close"], errors="coerce").dropna().iloc[-1])
        gate = dual_30w_sma_gatekeeper_engine.evaluate_30w_ma_gatekeeper(df_d, require_slope=False, live_ltp=live_ltp)
        sma_val = gate.get("stock_30w_sma")
        dist_pct = gate.get("stock_30w_dist_pct")
        if pd.isna(sma_val):
            continue

        prior_info = tracked_week.get(sym, {})
        prior_status = str(prior_info.get("status", ""))
        item = {
            "symbol": sym,
            "ltp": round(curr_px, 2),
            "sma_30w": float(sma_val),
            "dist_pct": float(dist_pct) if pd.notna(dist_pct) else 0.0,
            "prior_status": prior_status or "LIVE_SCAN",
        }
        if prior_status == "UNCONFIRMED_BULL":
            if curr_px > float(sma_val):
                item["outcome"] = "HOLD_BULL (>30W)"
                confirmed_holds.append(item)
            else:
                item["outcome"] = "FAILED_BULL_TRAP (<30W)"
                failed_traps.append(item)
        elif prior_status == "UNCONFIRMED_BEAR":
            if curr_px < float(sma_val):
                item["outcome"] = "HOLD_BEAR (<30W)"
                confirmed_holds.append(item)
            else:
                item["outcome"] = "FAILED_BEAR_TRAP (>30W)"
                failed_traps.append(item)
        else:
            cc = dual_30w_sma_gatekeeper_engine.evaluate_weekly_confirmation_and_chop(df_d, live_ltp=live_ltp)
            st_lbl = cc.get("weekly_confirm_status", "")
            if st_lbl in ("UNCONFIRMED_BULL", "UNCONFIRMED_BEAR"):
                item["outcome"] = st_lbl
                still_unconfirmed.append(item)

    lines = [
        f"<b>🔒 Friday 3:15 PM IST Weekly Lock Summary ({now_ist.strftime('%d %b %Y')} • {week_key})</b>",
        "",
        f"<b>✅ Confirmed Holding Into Weekly Close ({len(confirmed_holds)}):</b>",
    ]
    if confirmed_holds:
        for it in confirmed_holds[:20]:
            lines.append(
                f"• <b>{html.escape(it['symbol'])}</b> — ₹{it['ltp']:,.2f} vs 30W ₹{it['sma_30w']:,.2f} "
                f"({it['dist_pct']:+.2f}%) | {html.escape(it['outcome'])}"
            )
    else:
        lines.append("• None from tracked mid-week UNCONFIRMED crossovers.")

    lines.extend(["", f"<b>⚠️ Failed / Reclaimed Traps ({len(failed_traps)}):</b>"])
    if failed_traps:
        for it in failed_traps[:20]:
            lines.append(
                f"• <b>{html.escape(it['symbol'])}</b> — ₹{it['ltp']:,.2f} vs 30W ₹{it['sma_30w']:,.2f} "
                f"({it['dist_pct']:+.2f}%) | {html.escape(it['outcome'])}"
            )
    else:
        lines.append("• No failed mid-week crossovers.")

    if still_unconfirmed:
        lines.extend(["", f"<b>⏳ Late-Week Crossovers Near Close ({len(still_unconfirmed)}):</b>"])
        for it in still_unconfirmed[:15]:
            lines.append(
                f"• <b>{html.escape(it['symbol'])}</b> — ₹{it['ltp']:,.2f} ({it['dist_pct']:+.2f}%) | {html.escape(it['outcome'])}"
            )

    msg_text = "\n".join(lines)
    dispatched = False
    if send_alert:
        bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not bot_token:
            raise EnvironmentError("TELEGRAM_BOT_TOKEN environment variable must be set.")
        targets = telegram_bot_watchlist._resolve_target_chat_ids(cfg, bot_token=bot_token)
        if not targets:
            raise EnvironmentError("TELEGRAM_CHAT_ID or at least one /start-registered Telegram chat is required.")
        chunks = telegram_bot_watchlist._chunk_html_lines(lines) if hasattr(telegram_bot_watchlist, "_chunk_html_lines") else [msg_text]
        for cid in targets:
            if telegram_bot_watchlist.send_telegram_raw_messages(chunks, chat_id=cid, bot_token=bot_token):
                dispatched = True

    return {
        "status": "ok",
        "date": str(now_ist.date()),
        "week_key": week_key,
        "confirmed_count": len(confirmed_holds),
        "failed_count": len(failed_traps),
        "still_unconfirmed_count": len(still_unconfirmed),
        "confirmed_holds": confirmed_holds,
        "failed_traps": failed_traps,
        "still_unconfirmed": still_unconfirmed,
        "message": msg_text,
        "dispatched": dispatched,
    }


def run_telegram_two_scenario_job(
    universe_symbols: Optional[List[str]] = None,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
    precomputed_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Flushes any queued Telegram watchlist edits (`/add`, `/remove`, inline toggles),
    then runs Scenario 1 (Telegram Watchlist .70/.75) and Scenario 2 (Intraday F&O
    Spot/Future High/Low .70/.75) in a single pass.
    """
    if send_alert and os.environ.get("TELEGRAM_BOT_TOKEN", "").strip():
        try:
            telegram_bot_watchlist.process_pending_telegram_updates(timeout=0)
        except Exception:
            pass

    return telegram_bot_watchlist.run_telegram_two_scenario_scan(
        universe_symbols=universe_symbols,
        precomputed_df=precomputed_df,
        send_alert=send_alert,
        skip_holiday_check=skip_holiday_check,
        include_scenario1=True,
        include_scenario2=True,
        include_empty_notices=True,
    )


def main():
    parser = argparse.ArgumentParser(description="NSE F&O Dual-Trigger Telegram & Spot/Fut Email Alert Runner")
    parser.add_argument(
        "--job",
        required=True,
        choices=[
            "intraday_ih_scan",
            "eod_swing_scan",
            "spot_fut_email_intraday",
            "spot_fut_email_closing",
            "intraday_ih_and_email",
            "eod_swing_and_email",
            "telegram_two_scenario_70_75",
            "friday_weekly_lock",
            "build_screener_snapshot",
            "option_a_worker",
            "render_free_worker",
        ],
        help="Scheduled job to run.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Compute setups without posting to Telegram/Email.")
    parser.add_argument("--top30", action="store_true", help="Scan TOP_30_LIQUID instead of full F&O universe.")
    args = parser.parse_args()

    if args.job in ("option_a_worker", "render_free_worker"):
        telegram_bot_watchlist.run_telegram_polling_loop(
            auto_schedule=True,
            continuous_70_75=True,
            monitor_interval_seconds=180,
            with_email=bool(os.environ.get("SMTP_EMAIL") and os.environ.get("SMTP_APP_PASSWORD")),
            enable_health_server=(args.job == "render_free_worker" or bool(os.environ.get("PORT"))),
        )
        return

    if args.job == "telegram_two_scenario_70_75":
        syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
        res = run_telegram_two_scenario_job(
            universe_symbols=syms,
            send_alert=not args.dry_run,
            skip_holiday_check=args.dry_run,
        )
        print(
            f"[telegram_two_scenario_70_75] status={res.get('status')} date={res.get('date')} "
            f"watchlist={res.get('watchlist_count', 0)} s1_matches={res.get('scenario1_count', 0)} "
            f"s2_matches={res.get('scenario2_count', 0)} dispatched={res.get('dispatched', False)}"
        )
        for idx, msg in enumerate(res.get("messages", []), start=1):
            print(f"\n--- Telegram Msg {idx} ({len(msg)} chars) ---\n{msg}")
        return

    if args.job in ("intraday_ih_and_email", "eod_swing_and_email"):
        syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
        combined = run_combined_scan(args.job, universe_symbols=syms, send_alert=not args.dry_run)
        tg_res = combined.get("telegram", {})
        em_res = combined.get("email", {})
        print(
            f"[{args.job}] status={combined.get('status')} date={combined.get('date')} "
            f"tg_status={tg_res.get('status')} setups={len(tg_res.get('setups', []))} "
            f"tg_dispatched={tg_res.get('dispatched', False)}"
        )
        for s in tg_res.get("setups", []):
            print(f"  - {s['symbol']} ({s['direction']}) | Score {s['score']} | {s['contract_series']} | Lots {s['recommended_lots']}")
        print(
            f"  [email] status={em_res.get('status')} evaluated={em_res.get('evaluated_count', 0)} "
            f"matched={em_res.get('matched_count', 0)} dispatched={em_res.get('dispatched', False)}"
        )
        if em_res.get("error"):
            print(f"  [email_error] {em_res['error']}")
        m_df = em_res.get("matches_df", pd.DataFrame())
        if isinstance(m_df, pd.DataFrame) and not m_df.empty:
            for _, r in m_df.iterrows():
                print(f"  - {r['Symbol']} | {r['Matched_Fields']} | Spot={r['Spot_Close']} | Fut={r['Fut_Close']}")
        return

    if args.job in ("spot_fut_email_intraday", "spot_fut_email_closing"):
        sess_lbl = "Closing Summary" if args.job == "spot_fut_email_closing" else "Intraday Check"
        res = spot_fut_email_alerts.run_spot_fut_70_75_email_scan(
            session_label=sess_lbl,
            send_email=not args.dry_run,
        )
        print(
            f"[{args.job}] status={res.get('status')} date={res.get('date')} "
            f"evaluated={res.get('evaluated_count', 0)} matched={res.get('matched_count', 0)} "
            f"dispatched={res.get('dispatched', False)}"
        )
        m_df = res.get("matches_df", pd.DataFrame())
        if isinstance(m_df, pd.DataFrame) and not m_df.empty:
            for _, r in m_df.iterrows():
                print(f"  - {r['Symbol']} | {r['Matched_Fields']} | Spot={r['Spot_Close']} | Fut={r['Fut_Close']}")
        return

    if args.job == "build_screener_snapshot":
        import screener_snapshot_worker
        syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
        res = screener_snapshot_worker.build_screener_snapshot_once(universe_symbols=syms)
        print(
            f"[build_screener_snapshot] status={res.get('status')} rows={res.get('rows', 0)} "
            f"hc={res.get('high_confluence', 0)} size={res.get('size_kb', 0)}KB time={res.get('elapsed_ms', 0)}ms"
        )
        return

    if args.job == "friday_weekly_lock":
        syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
        res = run_friday_weekly_lock_scan(
            universe_symbols=syms,
            send_alert=not args.dry_run,
            skip_holiday_check=args.dry_run,
        )
        print(
            f"[friday_weekly_lock] status={res.get('status')} date={res.get('date')} "
            f"confirmed={res.get('confirmed_count', 0)} failed={res.get('failed_count', 0)} "
            f"dispatched={res.get('dispatched', False)}"
        )
        if res.get("message"):
            print(res["message"])
        return

    syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
    if args.job == "intraday_ih_scan":
        res = run_intraday_ih_scan(universe_symbols=syms, send_alert=not args.dry_run)
    else:
        res = run_eod_swing_scan(universe_symbols=syms, send_alert=not args.dry_run)

    print(f"[{args.job}] status={res.get('status')} date={res.get('date')} setups={len(res.get('setups', []))}")
    for s in res.get("setups", []):
        print(f"  - {s['symbol']} ({s['direction']}) | Score {s['score']} | {s['contract_series']} | Lots {s['recommended_lots']}")


if __name__ == "__main__":
    main()
