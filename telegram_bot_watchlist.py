"""
Module: telegram_bot_watchlist.py
Telegram Watchlist Selector & Two-Scenario Exact .70 / .75 Dispatcher:

Scenario 1 — Telegram Watchlist (.70 / .75 Spot & Future High / Low / Close):
  - Client selects stocks directly from Telegram (interactive inline buttons by Top-30,
    Sector, or A-Z pages, plus `/add`, `/remove`, `/watchlist`, `/clear`).
  - Persists to `telegram_watchlist_config.json` (independent per-chat & global watchlist).
  - Monitors selected watchlist stocks for exact .70 / .75 across Spot Close, Spot High,
    Spot Low, Fut Close, Fut High, and Fut Low.

Scenario 2 — Intraday F&O Stocks (.70 / .75 Spot & Future High / Low):
  - Scans the intraday F&O universe (`VERIFIED_FO_STOCKS`) for exact .70 / .75 hits
    specifically on Intraday Spot High/Low and Future High/Low (Cost-of-Carry model),
    highlighting stocks with active 1H Breakouts (`Opt A/B/C`) first.

Can be used both:
  1. Interactive local bot daemon: `python telegram_bot_watchlist.py --poll`
     (instant replies to `/start`, `hi`, button clicks, `/add`, `/scan`, `/intraday`)
  2. Scheduled/on-demand one-shot runner: `python live_automation_workflow.py --job telegram_two_scenario_70_75`
"""

import argparse
import datetime
from difflib import get_close_matches
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from fo_stocks import BANK_NIFTY, NIFTY_50, TOP_30_LIQUID, get_fo_universe
from fno_derivatives_risk_layer import is_nse_trading_day
from screener_v2_engine import (
    ensure_decimal_columns,
    fetch_daily_1y_data_v2,
    fetch_intraday_data_v2,
    fetch_universe_data_v2,
)
from sector_rotation_engine import STOCK_SECTOR_MAP
from swing_optimization_filters import fetch_benchmark_daily_data

DEFAULT_TG_CONFIG_PATH: Path = Path(__file__).resolve().parent / "telegram_watchlist_config.json"
DEFAULT_EMAIL_CONFIG_PATH: Path = Path(__file__).resolve().parent / "email_alert_config.json"
MAX_TELEGRAM_MESSAGE_CHARS: int = 3800

SECTOR_PICKER_LABELS: List[Tuple[str, str]] = [
    ("NIFTY_BANK", "🏦 Banks"),
    ("NIFTY_PSUBANK", "🏛️ PSU Banks"),
    ("NIFTY_FIN_SERVICE", "💳 Fin Services"),
    ("NIFTY_IT", "💻 IT"),
    ("NIFTY_AUTO", "🚗 Auto"),
    ("NIFTY_PHARMA", "💊 Pharma"),
    ("NIFTY_ENERGY", "⚡ Energy & Power"),
    ("NIFTY_METAL", "🪙 Metal"),
    ("NIFTY_INFRA", "🏗️ Infra & Cement"),
    ("NIFTY_FMCG", "🛒 FMCG"),
    ("NIFTY_CONSUMPTION", "🛍️ Consumption"),
    ("NIFTY_MNC", "🧪 Chem & MNC"),
    ("NIFTY_REALTY", "🏢 Realty"),
    ("NIFTY_MEDIA", "📺 Media"),
]


# =====================================================================
# 1. PERSISTENT TELEGRAM WATCHLIST & STATE STORAGE
# =====================================================================

def _clean_symbol_list(symbols: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in symbols or []:
        s = str(raw).strip().upper()
        if s.endswith(".NS"):
            s = s[:-3]
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_telegram_watchlist_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads Telegram watchlist, authorized chat IDs, and bot update offset safely."""
    target = Path(config_path) if config_path is not None else DEFAULT_TG_CONFIG_PATH
    defaults: Dict[str, Any] = {
        "watchlist_symbols": [],
        "chat_watchlists": {},
        "authorized_chat_ids": [],
        "pending_input_mode": {},
        "sent_matches_by_date": {},
        "fired_exact_slots": [],
        "unconfirmed_week_tracker": {},
        "last_update_id": 0,
        "updated_at_ist": "",
    }
    if not target.exists():
        return defaults
    try:
        with _CONFIG_LOCK:
            raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return defaults
        chat_wl_raw = raw.get("chat_watchlists", {})
        chat_wl: Dict[str, List[str]] = {}
        if isinstance(chat_wl_raw, dict):
            for cid, syms in chat_wl_raw.items():
                chat_wl[str(cid)] = _clean_symbol_list(syms)
        auth_ids = []
        seen_cid = set()
        for cid in raw.get("authorized_chat_ids", []):
            c_str = str(cid).strip()
            if c_str and c_str not in seen_cid:
                seen_cid.add(c_str)
                auth_ids.append(c_str)
        pending_raw = raw.get("pending_input_mode", {})
        pending_map = {str(k): str(v) for k, v in pending_raw.items()} if isinstance(pending_raw, dict) else {}
        sent_raw = raw.get("sent_matches_by_date", {})
        sent_map: Dict[str, List[str]] = {}
        if isinstance(sent_raw, dict):
            for dt_k, keys_v in sent_raw.items():
                if isinstance(keys_v, list):
                    sent_map[str(dt_k)] = [str(x) for x in keys_v]
        fired_slots = [str(x) for x in (raw.get("fired_exact_slots") or []) if str(x).strip()]
        raw_tracker = raw.get("unconfirmed_week_tracker")
        tracker_map = dict(raw_tracker) if isinstance(raw_tracker, dict) else {}
        return {
            "watchlist_symbols": _clean_symbol_list(raw.get("watchlist_symbols", [])),
            "chat_watchlists": chat_wl,
            "authorized_chat_ids": auth_ids,
            "pending_input_mode": pending_map,
            "sent_matches_by_date": sent_map,
            "fired_exact_slots": fired_slots,
            "unconfirmed_week_tracker": tracker_map,
            "last_update_id": int(raw.get("last_update_id", 0) or 0),
            "updated_at_ist": str(raw.get("updated_at_ist", "")),
        }
    except Exception:
        return defaults


_GIST_FILENAME: str = "telegram_watchlist_config.json"
_LAST_GIST_STATE_SIG: Optional[str] = None
_CONFIG_LOCK = threading.RLock()
_SCAN_LOCK = threading.Lock()


def _gist_credentials() -> Tuple[str, str]:
    gist_id = os.environ.get("TG_STATE_GIST_ID", "").strip()
    token = (os.environ.get("GH_GIST_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    return gist_id, token


def _state_signature(payload: Dict[str, Any]) -> str:
    core = {
        "watchlist_symbols": payload.get("watchlist_symbols", []),
        "chat_watchlists": payload.get("chat_watchlists", {}),
        "authorized_chat_ids": payload.get("authorized_chat_ids", []),
        "sent_matches_by_date": payload.get("sent_matches_by_date", {}),
        "fired_exact_slots": payload.get("fired_exact_slots", []),
        "unconfirmed_week_tracker": payload.get("unconfirmed_week_tracker", {}),
        "last_update_id": payload.get("last_update_id", 0),
    }
    return json.dumps(core, sort_keys=True)


def pull_config_from_gist(config_path: Optional[Path] = None) -> bool:
    """
    Loads persisted Telegram watchlist & daily dedupe state from a private GitHub Gist
    (used on ephemeral hosts like Render Free so state survives container restarts/sleeps).
    """
    global _LAST_GIST_STATE_SIG
    gist_id, tok = _gist_credentials()
    if not gist_id or not tok:
        return False

    target = Path(config_path) if config_path is not None else DEFAULT_TG_CONFIG_PATH
    try:
        resp = requests.get(
            f"https://api.github.com/gists/{gist_id}",
            headers={
                "Authorization": f"Bearer {tok}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "nse-fo-telegram-bot",
            },
            timeout=15,
        )
        if not resp.ok:
            print(f"[gist_sync] Pull warning ({resp.status_code}): {resp.text[:200]}")
            return False
        files = resp.json().get("files", {}) if isinstance(resp.json(), dict) else {}
        f_obj = files.get(_GIST_FILENAME)
        if not f_obj or not isinstance(f_obj.get("content"), str):
            return False
        parsed = json.loads(f_obj["content"])
        if not isinstance(parsed, dict):
            return False
        target.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        _LAST_GIST_STATE_SIG = _state_signature(parsed)
        print(
            f"[gist_sync] Restored state from Gist: watchlist={len(parsed.get('watchlist_symbols', []))}, "
            f"chats={len(parsed.get('authorized_chat_ids', []))}"
        )
        return True
    except Exception as exc:
        print(f"[gist_sync] Pull error: {exc}")
        return False


def push_config_to_gist(payload: Dict[str, Any], force: bool = False) -> bool:
    """Persists Telegram watchlist & daily dedupe state to GitHub Gist when changed."""
    global _LAST_GIST_STATE_SIG
    gist_id, tok = _gist_credentials()
    if not gist_id or not tok:
        return False

    sig = _state_signature(payload)
    if not force and sig == _LAST_GIST_STATE_SIG:
        return True

    try:
        resp = requests.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers={
                "Authorization": f"Bearer {tok}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "nse-fo-telegram-bot",
            },
            json={
                "files": {
                    _GIST_FILENAME: {"content": json.dumps(payload, indent=2)}
                }
            },
            timeout=15,
        )
        if not resp.ok:
            print(f"[gist_sync] Push warning ({resp.status_code}): {resp.text[:200]}")
            return False
        _LAST_GIST_STATE_SIG = sig
        return True
    except Exception as exc:
        print(f"[gist_sync] Push error: {exc}")
        return False


def save_telegram_watchlist_config(
    cfg: Dict[str, Any],
    config_path: Optional[Path] = None,
    sync_gist: Optional[bool] = None,
) -> Dict[str, Any]:
    """Persists Telegram watchlist state cleanly to JSON (and GitHub Gist when configured)."""
    target = Path(config_path) if config_path is not None else DEFAULT_TG_CONFIG_PATH
    now_dt = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    now_ist = now_dt.strftime("%Y-%m-%d %H:%M:%S IST")
    today_str = str(now_dt.date())

    raw_sent = cfg.get("sent_matches_by_date") or {}
    pruned_sent: Dict[str, List[str]] = {}
    if isinstance(raw_sent, dict) and today_str in raw_sent:
        pruned_sent[today_str] = list(dict.fromkeys(str(x) for x in raw_sent[today_str]))

    raw_slots = cfg.get("fired_exact_slots") or []
    pruned_slots = [str(x) for x in raw_slots if str(x).startswith(today_str)]

    raw_tracker = cfg.get("unconfirmed_week_tracker") or {}
    pruned_tracker: Dict[str, Any] = {}
    if isinstance(raw_tracker, dict):
        for wk_k in sorted(raw_tracker.keys(), reverse=True)[:2]:
            if isinstance(raw_tracker[wk_k], dict):
                pruned_tracker[str(wk_k)] = dict(raw_tracker[wk_k])

    clean_payload = {
        "watchlist_symbols": _clean_symbol_list(cfg.get("watchlist_symbols", [])),
        "chat_watchlists": {
            str(k): _clean_symbol_list(v)
            for k, v in (cfg.get("chat_watchlists") or {}).items()
        },
        "authorized_chat_ids": [str(x).strip() for x in (cfg.get("authorized_chat_ids") or []) if str(x).strip()],
        "pending_input_mode": {
            str(k): str(v)
            for k, v in (cfg.get("pending_input_mode") or {}).items()
            if v
        },
        "sent_matches_by_date": pruned_sent,
        "fired_exact_slots": pruned_slots,
        "unconfirmed_week_tracker": pruned_tracker,
        "last_update_id": int(cfg.get("last_update_id", 0) or 0),
        "updated_at_ist": now_ist,
    }
    with _CONFIG_LOCK:
        target.write_text(json.dumps(clean_payload, indent=2), encoding="utf-8")
        should_sync = (config_path is None) if sync_gist is None else bool(sync_gist)
        if should_sync:
            push_config_to_gist(clean_payload)
    return clean_payload


def get_watchlist_for_chat(
    chat_id: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> List[str]:
    """Returns selected watchlist symbols for `chat_id`, falling back to global `watchlist_symbols`."""
    cfg = load_telegram_watchlist_config(config_path=config_path)
    if chat_id is not None:
        cid = str(chat_id).strip()
        if cid in cfg["chat_watchlists"]:
            return list(cfg["chat_watchlists"][cid])
    return list(cfg["watchlist_symbols"])


def _set_watchlist_for_chat(
    symbols: Iterable[str],
    chat_id: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = load_telegram_watchlist_config(config_path=config_path)
    cleaned = _clean_symbol_list(symbols)
    cfg["watchlist_symbols"] = cleaned
    if chat_id is not None:
        cid = str(chat_id).strip()
        cfg["chat_watchlists"][cid] = cleaned
        if cid and cid not in cfg["authorized_chat_ids"]:
            cfg["authorized_chat_ids"].append(cid)
    return save_telegram_watchlist_config(cfg, config_path=config_path)


_DYNAMIC_NSE_VALID_CACHE: Dict[str, bool] = {}
_NON_TICKER_STOPWORDS = {"HI", "HELLO", "HEY", "OK", "YES", "NO", "THANKS", "THANK", "PLEASE", "BYE", "START", "HELP", "SCAN", "MENU"}


def _verify_live_nse_symbol(sym: str) -> bool:
    """Validates any NSE equity/F&O ticker not in static `VERIFIED_FO_STOCKS` via Yahoo Finance `.NS`."""
    clean = sym.strip().upper()
    if not clean or clean in _NON_TICKER_STOPWORDS or not re.match(r"^[A-Z0-9&-]{2,15}$", clean):
        return False
    if clean in _DYNAMIC_NSE_VALID_CACHE:
        return _DYNAMIC_NSE_VALID_CACHE[clean]
    try:
        import yfinance as yf
        hist = yf.Ticker(f"{clean}.NS").history(period="5d")
        is_valid = isinstance(hist, pd.DataFrame) and not hist.empty
    except Exception:
        is_valid = False
    _DYNAMIC_NSE_VALID_CACHE[clean] = is_valid
    return is_valid


def parse_stock_symbols_input(raw_text: str, allow_dynamic_nse: bool = False) -> Tuple[List[str], List[str]]:
    """
    Parses user-provided ticker tokens (comma/space/newline separated) against `get_fo_universe()`.
    When `allow_dynamic_nse=True`, also validates any other NSE `.NS` symbol live via yfinance.
    Returns `(valid_symbols, invalid_tokens)`.
    """
    universe = set(get_fo_universe())
    tokens = [t.strip().upper() for t in re.split(r"[\s,;|\n]+", raw_text or "") if t.strip()]
    valid: List[str] = []
    invalid: List[str] = []
    seen_v = set()
    seen_i = set()
    for tok in tokens:
        if tok.startswith("/") or tok.startswith("@"):
            continue
        sym = tok[:-3] if tok.endswith(".NS") else tok
        if sym in universe or (allow_dynamic_nse and _verify_live_nse_symbol(sym)):
            if sym not in seen_v:
                seen_v.add(sym)
                valid.append(sym)
        else:
            if sym and sym not in seen_i:
                seen_i.add(sym)
                invalid.append(sym)
    return valid, invalid


def add_watchlist_symbols(
    symbols: Iterable[str],
    chat_id: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Adds symbols to the Telegram watchlist and returns `{added, already_present, watchlist}`."""
    current = get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)
    cur_set = set(current)
    added: List[str] = []
    already: List[str] = []
    for raw in _clean_symbol_list(symbols):
        if raw in cur_set:
            already.append(raw)
        else:
            cur_set.add(raw)
            current.append(raw)
            added.append(raw)
    _set_watchlist_for_chat(current, chat_id=chat_id, config_path=config_path)
    return {"added": added, "already_present": already, "watchlist": current}


def remove_watchlist_symbols(
    symbols: Iterable[str],
    chat_id: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Removes symbols from the Telegram watchlist and returns `{removed, not_found, watchlist}`."""
    current = get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)
    cur_set = set(current)
    targets = set(_clean_symbol_list(symbols))
    removed = [s for s in _clean_symbol_list(symbols) if s in cur_set]
    not_found = [s for s in _clean_symbol_list(symbols) if s not in cur_set]
    updated = [s for s in current if s not in targets]
    _set_watchlist_for_chat(updated, chat_id=chat_id, config_path=config_path)
    return {"removed": removed, "not_found": not_found, "watchlist": updated}


def toggle_watchlist_symbol(
    symbol: str,
    chat_id: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    """Toggles `symbol` in the watchlist; returns `(is_now_in_watchlist, updated_watchlist)`."""
    sym = _clean_symbol_list([symbol])
    if not sym:
        return False, get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)
    s = sym[0]
    current = get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)
    if s in current:
        res = remove_watchlist_symbols([s], chat_id=chat_id, config_path=config_path)
        return False, res["watchlist"]
    res = add_watchlist_symbols([s], chat_id=chat_id, config_path=config_path)
    return True, res["watchlist"]


def load_email_watchlist_into_telegram(
    chat_id: Optional[str] = None,
    config_path: Optional[Path] = None,
    email_config_path: Optional[Path] = None,
) -> List[str]:
    """Copies saved watchlist symbols from `email_alert_config.json` into Telegram watchlist."""
    src = Path(email_config_path) if email_config_path is not None else DEFAULT_EMAIL_CONFIG_PATH
    syms = list(TOP_30_LIQUID)
    if src.exists():
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            raw_s = _clean_symbol_list(data.get("watchlist_symbols", []))
            if raw_s:
                syms = raw_s
        except Exception:
            pass
    _set_watchlist_for_chat(syms, chat_id=chat_id, config_path=config_path)
    return syms


# =====================================================================
# 2. SCENARIO 1 & SCENARIO 2 EXACT .70 / .75 EXTRACTORS
# =====================================================================

def _paise(val: Any) -> int:
    try:
        f = float(val)
        if pd.isna(f) or f <= 0:
            return -1
        return int(round(f * 100.0)) % 100
    except Exception:
        return -1


def _row_has_1h_breakout(row: pd.Series) -> Tuple[bool, str]:
    bull = bool(row.get("Opt_A_Bull", False)) or bool(row.get("Opt_B_Bull", False)) or bool(row.get("Opt_C_Bull", False))
    bear = bool(row.get("Opt_A_Bear", False)) or bool(row.get("Opt_B_Bear", False)) or bool(row.get("Opt_C_Bear", False))
    if bull and bear:
        return True, "1H Bull/Bear"
    if bull:
        return True, "1H Bull Break"
    if bear:
        return True, "1H Bear Break"
    status_str = str(row.get("One_Hour_Break_Status", "") or "")
    if "Break" in status_str or "Hold" in status_str:
        return True, status_str
    return False, str(row.get("One_Hour_Break_Status", "N/A") or "N/A")


def _extract_matches_for_specs(
    df_source: pd.DataFrame,
    price_specs: List[Tuple[str, str, str]],
    watchlist_symbols: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    if df_source is None or df_source.empty:
        return pd.DataFrame()

    df = ensure_decimal_columns(df_source.copy())
    if watchlist_symbols is not None:
        watch_set = set(_clean_symbol_list(watchlist_symbols))
        if not watch_set:
            return pd.DataFrame()
        df = df[df["Symbol"].astype(str).str.strip().str.upper().isin(watch_set)].copy()

    if df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        hits: List[str] = []
        hit_scopes = set()
        spot_hit = False
        fut_hit = False
        for col, label, scope in price_specs:
            p = _paise(row.get(col))
            if p in (70, 75):
                hits.append(f"{label} (.{p:02d})")
                hit_scopes.add(scope)
                if "Spot" in label:
                    spot_hit = True
                if "Fut" in label:
                    fut_hit = True

        if not hits:
            continue

        if "Closing" in hit_scopes and "Intraday" in hit_scopes:
            scope_str = "Intraday H/L & Closing"
        elif "Closing" in hit_scopes:
            scope_str = "Closing"
        else:
            scope_str = "Intraday High/Low"

        has_1h, brk_lbl = _row_has_1h_breakout(row)
        spot_c = round(float(row.get("Spot_Close", row.get("LTP", 0.0))), 2)
        spot_h = round(float(row.get("Spot_High", row.get("Day_High", 0.0))), 2)
        spot_l = round(float(row.get("Spot_Low", row.get("Day_Low", 0.0))), 2)
        fut_c = round(float(row.get("Fut_Close", row.get("LTP", 0.0))), 2)
        fut_h = round(float(row.get("Fut_High", row.get("Day_High", 0.0))), 2)
        fut_l = round(float(row.get("Fut_Low", row.get("Day_Low", 0.0))), 2)
        chg = round(float(row.get("Chg%", 0.0)), 2) if pd.notna(row.get("Chg%")) else 0.0

        priority = (
            (100 if has_1h else 0)
            + (20 if (spot_hit and fut_hit) else 0)
            + len(hits) * 5
        )
        rows.append({
            "Symbol": str(row.get("Symbol", "")).strip().upper(),
            "Chg%": chg,
            "Matched_Fields": ", ".join(hits),
            "Match_Scope": scope_str,
            "Hit_Count": len(hits),
            "Spot_And_Fut_Hit": bool(spot_hit and fut_hit),
            "Has_1H_Breakout": bool(has_1h),
            "One_Hour_Break_Status": brk_lbl,
            "Spot_Close": spot_c,
            "Spot_High": spot_h,
            "Spot_Low": spot_l,
            "Fut_Close": fut_c,
            "Fut_High": fut_h,
            "Fut_Low": fut_l,
            "_priority": priority,
        })

    if not rows:
        return pd.DataFrame()

    out_df = (
        pd.DataFrame(rows)
        .sort_values(by=["_priority", "Hit_Count", "Symbol"], ascending=[False, False, True])
        .drop(columns=["_priority"])
        .reset_index(drop=True)
    )
    return out_df


def extract_telegram_two_scenarios(
    df_universe: pd.DataFrame,
    watchlist_symbols: Iterable[str],
) -> Dict[str, Any]:
    """
    Evaluates BOTH Telegram .70 / .75 scenarios from `df_universe`:
      - Scenario 1 (`scenario1_watchlist_df`): Client's Telegram Watchlist stocks hitting
        exact .70/.75 across Spot & Future (High, Low, Close).
      - Scenario 2 (`scenario2_intraday_df`): Intraday F&O universe stocks hitting exact
        .70/.75 across Intraday Spot High/Low and Future High/Low (sorted by active 1H
        breakout + Spot&Fut dual hits first).
    """
    clean_watch = _clean_symbol_list(watchlist_symbols)

    watchlist_specs = [
        ("Spot_High", "Spot High", "Intraday"),
        ("Spot_Low", "Spot Low", "Intraday"),
        ("Fut_High", "Fut High", "Intraday"),
        ("Fut_Low", "Fut Low", "Intraday"),
        ("Spot_Close", "Spot Close", "Closing"),
        ("Fut_Close", "Fut Close", "Closing"),
    ]
    intraday_hl_specs = [
        ("Spot_High", "Spot High", "Intraday"),
        ("Spot_Low", "Spot Low", "Intraday"),
        ("Fut_High", "Fut High", "Intraday"),
        ("Fut_Low", "Fut Low", "Intraday"),
    ]

    s1_df = _extract_matches_for_specs(
        df_universe,
        price_specs=watchlist_specs,
        watchlist_symbols=clean_watch,
    ) if clean_watch else pd.DataFrame()

    s2_df = _extract_matches_for_specs(
        df_universe,
        price_specs=intraday_hl_specs,
        watchlist_symbols=None,
    )

    evaluated_universe = int(len(df_universe)) if df_universe is not None else 0
    return {
        "watchlist_symbols": clean_watch,
        "watchlist_count": len(clean_watch),
        "universe_count": evaluated_universe,
        "scenario1_watchlist_df": s1_df,
        "scenario2_intraday_df": s2_df,
    }


def extract_open_high_low_matches(
    df_universe: pd.DataFrame,
    watchlist_symbols: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Identifies F&O stocks where today's Open equals High (Bearish: `Open = High`)
    or today's Open equals Low (Bullish: `Open = Low`).
    Uses precomputed `Is_Open_Equal_High`/`Is_Open_Equal_Low` when available, or
    derives cleanly from `Day_Open` vs `OHOL_High`/`Day_High`/`Spot_High` and `OHOL_Low`/`Day_Low`/`Spot_Low`.
    """
    if df_universe is None or df_universe.empty:
        return {
            "universe_count": 0,
            "open_eq_low_df": pd.DataFrame(),
            "open_eq_high_df": pd.DataFrame(),
            "combined_df": pd.DataFrame(),
        }

    watch_set = set(_clean_symbol_list(watchlist_symbols or []))
    rows_low: List[Dict[str, Any]] = []
    rows_high: List[Dict[str, Any]] = []

    for _, row in df_universe.iterrows():
        sym = str(row.get("Symbol", "")).strip().upper()
        if not sym:
            continue

        day_open = float(row.get("Day_Open", row.get("Open", 0.0)) or 0.0)
        high_val = float(row.get("OHOL_High", row.get("Day_High", row.get("Spot_High", 0.0))) or 0.0)
        low_val = float(row.get("OHOL_Low", row.get("Day_Low", row.get("Spot_Low", 0.0))) or 0.0)
        ltp = float(row.get("Spot_Close", row.get("LTP", 0.0)) or 0.0)
        chg = round(float(row.get("Chg%", 0.0)), 2) if pd.notna(row.get("Chg%")) else 0.0

        has_precomp_h = "Is_Open_Equal_High" in df_universe.columns and pd.notna(row.get("Is_Open_Equal_High"))
        has_precomp_l = "Is_Open_Equal_Low" in df_universe.columns and pd.notna(row.get("Is_Open_Equal_Low"))

        if has_precomp_h and has_precomp_l:
            is_oh = bool(row.get("Is_Open_Equal_High"))
            is_ol = bool(row.get("Is_Open_Equal_Low"))
        else:
            valid_bar = day_open > 0 and high_val > low_val
            is_oh = bool(valid_bar and abs(round(day_open, 2) - round(high_val, 2)) <= 1e-6)
            is_ol = bool(valid_bar and abs(round(day_open, 2) - round(low_val, 2)) <= 1e-6)

        if not is_oh and not is_ol:
            continue

        has_1h, brk_lbl = _row_has_1h_breakout(row)
        in_wl = sym in watch_set
        rec = {
            "Symbol": sym,
            "Chg%": chg,
            "Day_Open": round(day_open, 2),
            "Day_High": round(high_val, 2),
            "Day_Low": round(low_val, 2),
            "LTP": round(ltp, 2),
            "In_Watchlist": in_wl,
            "Has_1H_Breakout": bool(has_1h),
            "One_Hour_Break_Status": brk_lbl,
        }
        if is_ol:
            rows_low.append({
                **rec,
                "Condition": "OPEN_EQ_LOW",
                "Matched_Fields": "Open = Low",
                "_sort_key": (1 if in_wl else 0, 1 if has_1h else 0, chg),
            })
        if is_oh:
            rows_high.append({
                **rec,
                "Condition": "OPEN_EQ_HIGH",
                "Matched_Fields": "Open = High",
                "_sort_key": (1 if in_wl else 0, 1 if has_1h else 0, -chg),
            })

    def _finalize(lst: List[Dict[str, Any]]) -> pd.DataFrame:
        if not lst:
            return pd.DataFrame()
        df_tmp = pd.DataFrame(lst).sort_values(by="_sort_key", ascending=False).drop(columns=["_sort_key"])
        return df_tmp.reset_index(drop=True)

    df_low = _finalize(rows_low)
    df_high = _finalize(rows_high)
    frames = [f for f in (df_low, df_high) if not f.empty]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return {
        "universe_count": int(len(df_universe)),
        "open_eq_low_df": df_low,
        "open_eq_high_df": df_high,
        "combined_df": combined,
    }


# =====================================================================
# 3. TELEGRAM HTML MESSAGE FORMATTERS & CHUNKED SENDER
# =====================================================================

def _format_stock_line_html(r: pd.Series) -> str:
    sym = html.escape(str(r["Symbol"]))
    chg = float(r.get("Chg%", 0.0))
    hits = html.escape(str(r.get("Matched_Fields", "")))
    brk = html.escape(str(r.get("One_Hour_Break_Status", "N/A")))
    tag = "🔥 " if bool(r.get("Has_1H_Breakout", False)) else "• "
    return (
        f"{tag}<b>{sym}</b> ({chg:+.2f}%) — <code>{hits}</code>\n"
        f"   Spot H/L: {r['Spot_High']:.2f} / {r['Spot_Low']:.2f} (C: {r['Spot_Close']:.2f})\n"
        f"   Fut  H/L: {r['Fut_High']:.2f} / {r['Fut_Low']:.2f} (C: {r['Fut_Close']:.2f}) | {brk}"
    )


def _chunk_html_blocks(header_html: str, entry_blocks: List[str], footer_html: str = "") -> List[str]:
    """Splits long Telegram HTML lists cleanly without breaking tags or 4096-char limit."""
    if not entry_blocks:
        msg = header_html + ("\n" + footer_html if footer_html else "")
        return [msg]

    messages: List[str] = []
    cur_lines = [header_html, ""]
    cur_len = len(header_html) + 1

    for idx, block in enumerate(entry_blocks, start=1):
        add_len = len(block) + 2
        reserve = len(footer_html) + 2 if idx == len(entry_blocks) and footer_html else 0
        if cur_len + add_len + reserve > MAX_TELEGRAM_MESSAGE_CHARS and len(cur_lines) > 2:
            messages.append("\n".join(cur_lines).strip())
            cont_header = f"{header_html} <i>(cont.)</i>"
            cur_lines = [cont_header, "", block]
            cur_len = len(cont_header) + 2 + len(block)
        else:
            cur_lines.append(block)
            cur_lines.append("")
            cur_len += add_len

    if footer_html:
        cur_lines.append(footer_html)
    messages.append("\n".join(cur_lines).strip())
    return messages


def _format_ohol_line_html(r: pd.Series) -> str:
    sym = html.escape(str(r["Symbol"]))
    chg = float(r.get("Chg%", 0.0))
    brk = html.escape(str(r.get("One_Hour_Break_Status", "N/A")))
    star = "⭐ " if bool(r.get("In_Watchlist", False)) else ("🔥 " if bool(r.get("Has_1H_Breakout", False)) else "• ")
    return (
        f"{star}<b>{sym}</b> ({chg:+.2f}%) — Open: <code>{r['Day_Open']:.2f}</code> | "
        f"H/L: {r['Day_High']:.2f} / {r['Day_Low']:.2f} | LTP: {r['LTP']:.2f} ({brk})"
    )


def format_open_high_low_messages(
    ohol_res: Dict[str, Any],
    scan_time_ist: str,
    include_empty_notices: bool = True,
    max_rows_per_side: int = 35,
) -> List[str]:
    """Formats Open = Low (Bullish) and Open = High (Bearish) lists cleanly for Telegram."""
    df_low: pd.DataFrame = ohol_res.get("open_eq_low_df", pd.DataFrame())
    df_high: pd.DataFrame = ohol_res.get("open_eq_high_df", pd.DataFrame())
    univ_count = int(ohol_res.get("universe_count", 0))

    if df_low.empty and df_high.empty:
        if not include_empty_notices:
            return []
        return [
            f"📊 <b>OPEN = HIGH / OPEN = LOW ({html.escape(scan_time_ist)})</b>\n\n"
            f"ℹ️ No F&amp;O stocks currently satisfy exact <code>Open = High</code> or <code>Open = Low</code> across {univ_count} scanned stocks."
        ]

    messages: List[str] = []
    if not df_low.empty:
        shown = df_low.head(max_rows_per_side) if max_rows_per_side > 0 else df_low
        hdr_l = (
            f"🟢 <b>OPEN = LOW (Bullish Buyers) — {len(df_low)} / {univ_count} F&amp;O Stocks</b>\n"
            f"🕒 {html.escape(scan_time_ist)}"
        )
        blocks_l = [_format_ohol_line_html(r) for _, r in shown.iterrows()]
        foot_l = ""
        if len(df_low) > len(shown):
            rem = ", ".join(df_low.iloc[len(shown):]["Symbol"].astype(str).tolist())
            foot_l = f"<i>+{len(df_low) - len(shown)} more Open=Low: {html.escape(rem)}</i>"
        messages.extend(_chunk_html_blocks(hdr_l, blocks_l, footer_html=foot_l))

    if not df_high.empty:
        shown = df_high.head(max_rows_per_side) if max_rows_per_side > 0 else df_high
        hdr_h = (
            f"🔴 <b>OPEN = HIGH (Bearish Sellers) — {len(df_high)} / {univ_count} F&amp;O Stocks</b>\n"
            f"🕒 {html.escape(scan_time_ist)}"
        )
        blocks_h = [_format_ohol_line_html(r) for _, r in shown.iterrows()]
        foot_h = ""
        if len(df_high) > len(shown):
            rem = ", ".join(df_high.iloc[len(shown):]["Symbol"].astype(str).tolist())
            foot_h = f"<i>+{len(df_high) - len(shown)} more Open=High: {html.escape(rem)}</i>"
        messages.extend(_chunk_html_blocks(hdr_h, blocks_h, footer_html=foot_h))

    return messages


def format_telegram_two_scenario_messages(
    scenarios_res: Dict[str, Any],
    scan_time_ist: str,
    include_scenario1: bool = True,
    include_scenario2: bool = True,
    include_empty_notices: bool = True,
    max_intraday_rows: int = 35,
) -> List[str]:
    """
    Formats Scenario 1 (Watchlist .70/.75 Spot/Future H/L/C) and
    Scenario 2 (Intraday F&O .70/.75 Spot/Future H/L) into Telegram-safe HTML messages.
    """
    messages: List[str] = []
    s1_df: pd.DataFrame = scenarios_res.get("scenario1_watchlist_df", pd.DataFrame())
    s2_df: pd.DataFrame = scenarios_res.get("scenario2_intraday_df", pd.DataFrame())
    watch_count = int(scenarios_res.get("watchlist_count", 0))
    univ_count = int(scenarios_res.get("universe_count", 0))

    if include_scenario1:
        s1_header = (
            f"📋 <b>SCENARIO 1: Watchlist .70 / .75 (Spot &amp; Future H/L/C)</b>\n"
            f"🕒 {html.escape(scan_time_ist)} | Matched: <b>{len(s1_df)}</b> / {watch_count} selected"
        )
        if watch_count == 0:
            if include_empty_notices:
                messages.append(
                    f"{s1_header}\n\n"
                    f"ℹ️ Your Telegram Watchlist is empty. Use /add RELIANCE TCS or tap <b>➕ Select Stocks</b> in /start."
                )
        elif s1_df.empty:
            if include_empty_notices:
                messages.append(
                    f"{s1_header}\n\n"
                    f"ℹ️ No selected watchlist stocks currently hit exact <code>.70</code> / <code>.75</code>."
                )
        else:
            blocks = [_format_stock_line_html(r) for _, r in s1_df.iterrows()]
            messages.extend(_chunk_html_blocks(s1_header, blocks))

    if include_scenario2:
        s2_header = (
            f"⚡ <b>SCENARIO 2: Intraday F&amp;O .70 / .75 (Spot &amp; Future High/Low)</b>\n"
            f"🕒 {html.escape(scan_time_ist)} | Matched: <b>{len(s2_df)}</b> / {univ_count} F&amp;O stocks"
        )
        if s2_df.empty:
            if include_empty_notices:
                messages.append(
                    f"{s2_header}\n\n"
                    f"ℹ️ No F&amp;O stocks currently hit exact <code>.70</code> / <code>.75</code> on Intraday Spot/Future High or Low."
                )
        else:
            shown_df = s2_df.head(max_intraday_rows) if max_intraday_rows > 0 else s2_df
            blocks = [_format_stock_line_html(r) for _, r in shown_df.iterrows()]
            footer = ""
            if len(s2_df) > len(shown_df):
                rem_syms = ", ".join(s2_df.iloc[len(shown_df):]["Symbol"].astype(str).tolist())
                footer = f"<i>+{len(s2_df) - len(shown_df)} more H/L .70/.75: {html.escape(rem_syms)}</i>"
            messages.extend(_chunk_html_blocks(s2_header, blocks, footer_html=footer))

    return messages


def _resolve_bot_token() -> str:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise EnvironmentError("TELEGRAM_BOT_TOKEN environment variable must be set.")
    return token


def _tg_api_call(
    method: str,
    payload: Optional[Dict[str, Any]] = None,
    bot_token: Optional[str] = None,
    timeout: int = 25,
) -> Dict[str, Any]:
    tok = (bot_token or _resolve_bot_token()).strip()
    url = f"https://api.telegram.org/bot{tok}/{method}"
    resp = requests.post(url, json=payload or {}, timeout=timeout)
    if not resp.ok:
        err_msg = f"Telegram API error ({method}, {resp.status_code}): {resp.text}"
        print(err_msg)
        raise RuntimeError(err_msg)
    return resp.json()


def send_telegram_raw_messages(
    messages: List[str],
    chat_id: Optional[str] = None,
    bot_token: Optional[str] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> bool:
    """Sends one or more pre-formatted HTML messages cleanly to `chat_id` (or `TELEGRAM_CHAT_ID`)."""
    if not messages:
        return False
    target_chat = (chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    if not target_chat:
        raise EnvironmentError("TELEGRAM_CHAT_ID or explicit chat_id is required to send Telegram messages.")

    tok = (bot_token or _resolve_bot_token()).strip()
    for idx, msg in enumerate(messages):
        payload: Dict[str, Any] = {
            "chat_id": target_chat,
            "text": msg,
            "parse_mode": "HTML",
        }
        if reply_markup is not None and idx == len(messages) - 1:
            payload["reply_markup"] = reply_markup
        _tg_api_call("sendMessage", payload=payload, bot_token=tok, timeout=15)
    return True


def fetch_universe_df_for_telegram(universe_symbols: Optional[List[str]] = None) -> pd.DataFrame:
    """Fetches current F&O intraday + daily Screener V2 DataFrame for Telegram .70/.75 scenarios."""
    from fo_stocks import get_fo_universe as _get_fo

    syms = universe_symbols if universe_symbols is not None else _get_fo()
    d_1y = fetch_daily_1y_data_v2(syms)
    d_intra = fetch_intraday_data_v2(syms, timeframe="15m")
    d_bench = fetch_benchmark_daily_data("NIFTY_TOTAL_MARKET")
    raw_df, _ = fetch_universe_data_v2(
        syms, timeframe="15m", df_1y=d_1y, df_intraday=d_intra, df_benchmark=d_bench
    )
    return raw_df


def _bot_id_from_token(bot_token: Optional[str] = None) -> str:
    tok = (bot_token if bot_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    return tok.split(":", 1)[0].strip() if ":" in tok else ""


def _resolve_target_chat_ids(
    cfg: Dict[str, Any],
    explicit_chat_id: Optional[str] = None,
    bot_token: Optional[str] = None,
) -> List[str]:
    bot_id = _bot_id_from_token(bot_token)
    if explicit_chat_id:
        cid = str(explicit_chat_id).strip()
        return [] if (bot_id and cid == bot_id) else ([cid] if cid else [])
    targets: List[str] = []
    env_cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if env_cid:
        if bot_id and env_cid == bot_id:
            print(
                f"[telegram] Ignoring TELEGRAM_CHAT_ID={env_cid} because that is the bot's own ID. "
                f"Message /start to your bot in Telegram to register your personal chat_id automatically."
            )
        else:
            targets.append(env_cid)
    for c in cfg.get("authorized_chat_ids", []):
        c_str = str(c).strip()
        if c_str and c_str != bot_id and c_str not in targets:
            targets.append(c_str)
    return targets


def filter_unseen_matches_and_collect_keys(
    df_matches: pd.DataFrame,
    scenario_code: str,
    chat_id: str,
    seen_keys: Iterable[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Filters `df_matches` so each `(scenario, chat_id, symbol, hit_field)` fires at most ONCE
    per trading day. Returns `(unseen_df, new_dedupe_keys)`.
    """
    if df_matches is None or df_matches.empty:
        return pd.DataFrame(), []

    seen_set = set(str(k) for k in seen_keys)
    new_rows: List[Dict[str, Any]] = []
    new_keys: List[str] = []

    for _, row in df_matches.iterrows():
        sym = str(row.get("Symbol", "")).strip().upper()
        tokens = [t.strip() for t in str(row.get("Matched_Fields", "")).split(",") if t.strip()]
        fresh_tokens: List[str] = []
        for tok in tokens:
            k = f"{scenario_code}|{chat_id}|{sym}|{tok}"
            if k not in seen_set:
                fresh_tokens.append(tok)
                new_keys.append(k)
        if fresh_tokens:
            row_dict = row.to_dict()
            row_dict["Matched_Fields"] = ", ".join(fresh_tokens)
            new_rows.append(row_dict)

    if not new_rows:
        return pd.DataFrame(), []
    return pd.DataFrame(new_rows).reset_index(drop=True), new_keys


def run_continuous_two_scenario_tick(
    universe_symbols: Optional[List[str]] = None,
    precomputed_df: Optional[pd.DataFrame] = None,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
    include_open_hl: bool = True,
    config_path: Optional[Path] = None,
    bot_token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Option A continuous monitor tick:
      - Evaluates Scenario 1 (Watchlist .70/.75 Spot/Future H/L/C), Scenario 2
        (Intraday F&O .70/.75 Spot/Future H/L), AND Open=High / Open=Low in a single fetch.
      - Fires Telegram IMMEDIATELY upon a match, strictly ONCE per `(symbol, hit_field)` per day.
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    today_str = str(now_ist.date())
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {"status": "skipped_holiday", "date": today_str, "new_s1_count": 0, "new_s2_count": 0, "new_ohol_count": 0, "dispatched": False}

    cfg = load_telegram_watchlist_config(config_path=config_path)
    targets = _resolve_target_chat_ids(cfg, bot_token=bot_token)
    if not targets:
        return {"status": "no_target_chat", "date": today_str, "new_s1_count": 0, "new_s2_count": 0, "new_ohol_count": 0, "dispatched": False}

    all_watch_syms = set(cfg.get("watchlist_symbols", []))
    for cid in targets:
        all_watch_syms.update(get_watchlist_for_chat(chat_id=cid, config_path=config_path))

    if precomputed_df is not None and not precomputed_df.empty:
        raw_df = precomputed_df.copy()
    else:
        combined_syms = (
            sorted(set(get_fo_universe()) | all_watch_syms)
            if universe_symbols is None
            else universe_symbols
        )
        raw_df = fetch_universe_df_for_telegram(universe_symbols=combined_syms)

    if raw_df is None or raw_df.empty:
        return {"status": "no_data", "date": today_str, "new_s1_count": 0, "new_s2_count": 0, "new_ohol_count": 0, "dispatched": False}

    # Ensure any custom watchlist symbol absent from raw_df (e.g., --top30 testing) is also present
    existing_syms = set(raw_df["Symbol"].astype(str).str.strip().str.upper().tolist())
    missing_watch = sorted(s for s in all_watch_syms if s not in existing_syms)
    if missing_watch and precomputed_df is None:
        extra_df = fetch_universe_df_for_telegram(universe_symbols=missing_watch)
        if not extra_df.empty:
            raw_df = pd.concat([raw_df, extra_df], ignore_index=True)

    # Evaluate Scenario 2 once across universe; Scenario 1 & Open=H/L per chat watchlist
    s2_full_res = extract_telegram_two_scenarios(raw_df, watchlist_symbols=[])
    s2_raw_df = s2_full_res["scenario2_intraday_df"]
    scan_time_str = now_ist.strftime("%d %b %Y, %I:%M %p IST")

    seen_today = set(cfg.get("sent_matches_by_date", {}).get(today_str, []))
    newly_committed_keys: List[str] = []
    total_new_s1 = 0
    total_new_s2 = 0
    total_new_ohol = 0
    dispatched = False

    for cid in targets:
        wl_syms = get_watchlist_for_chat(chat_id=cid, config_path=config_path)
        s1_res = extract_telegram_two_scenarios(raw_df, watchlist_symbols=wl_syms)
        s1_raw_df = s1_res["scenario1_watchlist_df"]

        s1_new_df, s1_keys = filter_unseen_matches_and_collect_keys(s1_raw_df, "S1", cid, seen_today)
        s2_new_df, s2_keys = filter_unseen_matches_and_collect_keys(s2_raw_df, "S2", cid, seen_today)

        ohol_keys: List[str] = []
        ohol_msgs: List[str] = []
        new_ohol_cnt = 0
        if include_open_hl:
            ohol_res = extract_open_high_low_matches(raw_df, watchlist_symbols=wl_syms)
            ohol_new_df, ohol_keys = filter_unseen_matches_and_collect_keys(ohol_res["combined_df"], "OHOL", cid, seen_today)
            if not ohol_new_df.empty:
                new_ohol_cnt = len(ohol_new_df)
                df_low_new = ohol_new_df[ohol_new_df["Condition"] == "OPEN_EQ_LOW"].reset_index(drop=True)
                df_high_new = ohol_new_df[ohol_new_df["Condition"] == "OPEN_EQ_HIGH"].reset_index(drop=True)
                ohol_msgs = format_open_high_low_messages(
                    {"universe_count": len(raw_df), "open_eq_low_df": df_low_new, "open_eq_high_df": df_high_new},
                    scan_time_ist=scan_time_str,
                    include_empty_notices=False,
                )

        if s1_new_df.empty and s2_new_df.empty and not ohol_msgs:
            continue

        total_new_s1 += len(s1_new_df)
        total_new_s2 += len(s2_new_df)
        total_new_ohol += new_ohol_cnt

        payload_res = {
            "watchlist_count": len(wl_syms),
            "universe_count": int(len(raw_df)),
            "scenario1_watchlist_df": s1_new_df,
            "scenario2_intraday_df": s2_new_df,
        }
        msgs = format_telegram_two_scenario_messages(
            payload_res,
            scan_time_ist=scan_time_str,
            include_scenario1=not s1_new_df.empty,
            include_scenario2=not s2_new_df.empty,
            include_empty_notices=False,
        )
        msgs.extend(ohol_msgs)

        if msgs and send_alert:
            try:
                send_telegram_raw_messages(msgs, chat_id=cid, bot_token=bot_token)
                dispatched = True
                seen_today.update(s1_keys)
                seen_today.update(s2_keys)
                seen_today.update(ohol_keys)
                newly_committed_keys.extend(s1_keys)
                newly_committed_keys.extend(s2_keys)
                newly_committed_keys.extend(ohol_keys)
            except Exception as send_exc:
                print(f"[option_a_worker] Send skipped for chat_id={cid}: {send_exc}")
        elif msgs and not send_alert:
            newly_committed_keys.extend(s1_keys)
            newly_committed_keys.extend(s2_keys)
            newly_committed_keys.extend(ohol_keys)

    if newly_committed_keys and send_alert:
        latest_cfg = load_telegram_watchlist_config(config_path=config_path)
        day_list = latest_cfg.setdefault("sent_matches_by_date", {}).setdefault(today_str, [])
        day_list.extend(newly_committed_keys)
        save_telegram_watchlist_config(latest_cfg, config_path=config_path)

    return {
        "status": "ok",
        "date": today_str,
        "scan_time_ist": scan_time_str,
        "new_s1_count": total_new_s1,
        "new_s2_count": total_new_s2,
        "new_ohol_count": total_new_ohol,
        "new_keys_count": len(newly_committed_keys),
        "dispatched": dispatched,
    }


def run_telegram_two_scenario_scan(
    chat_id: Optional[str] = None,
    universe_symbols: Optional[List[str]] = None,
    precomputed_df: Optional[pd.DataFrame] = None,
    send_alert: bool = True,
    skip_holiday_check: bool = False,
    include_scenario1: bool = True,
    include_scenario2: bool = True,
    include_open_hl: bool = True,
    include_empty_notices: bool = True,
    config_path: Optional[Path] = None,
    bot_token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs Scenario 1 (Watchlist .70/.75 Spot & Future H/L/C), Scenario 2
    (Intraday F&O .70/.75 Spot & Future H/L), and Open = High / Open = Low list.
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {
            "status": "skipped_holiday",
            "date": str(now_ist.date()),
            "scenario1_count": 0,
            "scenario2_count": 0,
            "open_eq_low_count": 0,
            "open_eq_high_count": 0,
            "dispatched": False,
        }

    cfg = load_telegram_watchlist_config(config_path=config_path)
    watchlist_syms = get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)

    if precomputed_df is not None and not precomputed_df.empty:
        raw_df = precomputed_df.copy()
        existing = set(raw_df["Symbol"].astype(str).str.strip().str.upper().tolist())
        missing = [s for s in watchlist_syms if s not in existing]
        if missing:
            extra_df = fetch_universe_df_for_telegram(missing)
            if not extra_df.empty:
                raw_df = pd.concat([raw_df, extra_df], ignore_index=True)
    else:
        combined_syms = (
            sorted(set(get_fo_universe()) | set(watchlist_syms))
            if universe_symbols is None
            else universe_symbols
        )
        raw_df = fetch_universe_df_for_telegram(universe_symbols=combined_syms)

    res = extract_telegram_two_scenarios(raw_df, watchlist_symbols=watchlist_syms)
    ohol_res = extract_open_high_low_matches(raw_df, watchlist_symbols=watchlist_syms) if include_open_hl else {
        "universe_count": res["universe_count"],
        "open_eq_low_df": pd.DataFrame(),
        "open_eq_high_df": pd.DataFrame(),
    }

    scan_time_str = now_ist.strftime("%d %b %Y, %I:%M %p IST")
    messages = format_telegram_two_scenario_messages(
        res,
        scan_time_ist=scan_time_str,
        include_scenario1=include_scenario1,
        include_scenario2=include_scenario2,
        include_empty_notices=include_empty_notices,
    )
    if include_open_hl:
        messages.extend(
            format_open_high_low_messages(
                ohol_res,
                scan_time_ist=scan_time_str,
                include_empty_notices=include_empty_notices,
            )
        )

    dispatched = False
    if send_alert and messages:
        targets = _resolve_target_chat_ids(cfg, explicit_chat_id=chat_id, bot_token=bot_token)
        for cid in targets:
            try:
                send_telegram_raw_messages(messages, chat_id=cid, bot_token=bot_token)
                dispatched = True
            except Exception as send_exc:
                print(f"[telegram_bot] Send skipped for chat_id={cid}: {send_exc}")

    return {
        "status": "ok",
        "date": str(now_ist.date()),
        "scan_time_ist": scan_time_str,
        "watchlist_count": res["watchlist_count"],
        "universe_count": res["universe_count"],
        "scenario1_count": len(res["scenario1_watchlist_df"]),
        "scenario2_count": len(res["scenario2_intraday_df"]),
        "open_eq_low_count": len(ohol_res["open_eq_low_df"]),
        "open_eq_high_count": len(ohol_res["open_eq_high_df"]),
        "scenario1_watchlist_df": res["scenario1_watchlist_df"],
        "scenario2_intraday_df": res["scenario2_intraday_df"],
        "open_eq_low_df": ohol_res["open_eq_low_df"],
        "open_eq_high_df": ohol_res["open_eq_high_df"],
        "messages": messages,
        "dispatched": dispatched,
    }


# =====================================================================
# 4. INTERACTIVE TELEGRAM BOT MENUS & UPDATE HANDLER
# =====================================================================

def _build_main_menu_keyboard(watch_count: int) -> Dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": f"📋 View Watchlist ({watch_count})", "callback_data": "menu:watchlist"},
                {"text": "➕ Select Stocks", "callback_data": "menu:add_hub"},
            ],
            [
                {"text": "➖ Remove Stocks", "callback_data": "menu:remove:0"},
                {"text": "🧹 Clear All", "callback_data": "menu:clear_confirm"},
            ],
            [
                {"text": "🎯 Scan .70/.75 + Open=H/L", "callback_data": "scan:both"},
            ],
            [
                {"text": "📋 Watchlist .70/.75", "callback_data": "scan:s1"},
                {"text": "⚡ Intraday H/L .70/.75", "callback_data": "scan:s2"},
            ],
            [
                {"text": "📊 Open=High / Open=Low List", "callback_data": "scan:ohol"},
            ],
        ]
    }


def _build_add_hub_keyboard() -> Dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": "🔥 Top 30 Liquid", "callback_data": "pick:top30:0"},
                {"text": "📈 Nifty 50", "callback_data": "pick:nifty50:0"},
            ],
            [
                {"text": "🏦 Bank Nifty", "callback_data": "pick:banknifty:0"},
                {"text": "🏭 Pick by Sector", "callback_data": "menu:sectors"},
            ],
            [
                {"text": "🔤 Browse All F&O (A-Z)", "callback_data": "pick:all:0"},
                {"text": "⌨️ Type Stock Names", "callback_data": "mode:add_text"},
            ],
            [
                {"text": "✅ Load Full Top 30", "callback_data": "preset:top30"},
                {"text": "🔄 Copy Email Watchlist", "callback_data": "preset:email"},
            ],
            [
                {"text": "⬅️ Main Menu", "callback_data": "menu:home"},
            ],
        ]
    }


def _build_sectors_keyboard() -> Dict[str, Any]:
    rows: List[List[Dict[str, str]]] = []
    cur: List[Dict[str, str]] = []
    for sec_key, label in SECTOR_PICKER_LABELS:
        cur.append({"text": label, "callback_data": f"pick:sec_{sec_key}:0"})
        if len(cur) == 2:
            rows.append(cur)
            cur = []
    if cur:
        rows.append(cur)
    rows.append([{"text": "⬅️ Back", "callback_data": "menu:add_hub"}])
    return {"inline_keyboard": rows}


def _symbols_for_bucket(bucket: str) -> Tuple[str, List[str]]:
    if bucket == "top30":
        return "🔥 Top 30 Liquid", list(TOP_30_LIQUID)
    if bucket == "nifty50":
        return "📈 Nifty 50", list(NIFTY_50)
    if bucket == "banknifty":
        return "🏦 Bank Nifty", list(BANK_NIFTY)
    if bucket.startswith("sec_"):
        sec_key = bucket[4:]
        lbl = dict(SECTOR_PICKER_LABELS).get(sec_key, sec_key)
        syms = sorted([s for s, sec in STOCK_SECTOR_MAP.items() if sec == sec_key])
        return lbl, syms
    return "🔤 All NSE F&O Stocks", get_fo_universe()


def _build_stock_picker_keyboard(
    bucket: str,
    page: int,
    watchlist: List[str],
    page_size: int = 15,
) -> Tuple[str, Dict[str, Any]]:
    title, all_syms = _symbols_for_bucket(bucket)
    watch_set = set(watchlist)
    total_pages = max(1, (len(all_syms) + page_size - 1) // page_size)
    page = max(0, min(page, total_pages - 1))
    start = page * page_size
    chunk = all_syms[start : start + page_size]

    rows: List[List[Dict[str, str]]] = []
    cur_row: List[Dict[str, str]] = []
    for sym in chunk:
        mark = "✅" if sym in watch_set else "⬜"
        cur_row.append({
            "text": f"{mark} {sym}",
            "callback_data": f"tog:{bucket}:{page}:{sym}",
        })
        if len(cur_row) == 3:
            rows.append(cur_row)
            cur_row = []
    if cur_row:
        rows.append(cur_row)

    nav_row: List[Dict[str, str]] = []
    if page > 0:
        nav_row.append({"text": "◀️ Prev", "callback_data": f"pick:{bucket}:{page - 1}"})
    nav_row.append({"text": f"Page {page + 1}/{total_pages}", "callback_data": "noop"})
    if page < total_pages - 1:
        nav_row.append({"text": "Next ▶️", "callback_data": f"pick:{bucket}:{page + 1}"})
    if nav_row:
        rows.append(nav_row)

    rows.append([
        {"text": f"📋 Watchlist ({len(watchlist)})", "callback_data": "menu:watchlist"},
        {"text": "⬅️ Categories", "callback_data": "menu:add_hub"},
    ])
    header = (
        f"<b>{html.escape(title)}</b>\n"
        f"Tap any stock to add (✅) or remove (⬜) from your Watchlist ({len(watchlist)} selected):"
    )
    return header, {"inline_keyboard": rows}


def _build_remove_picker_keyboard(watchlist: List[str], page: int = 0, page_size: int = 15) -> Tuple[str, Dict[str, Any]]:
    if not watchlist:
        return (
            "📋 Your Watchlist is currently empty.",
            {
                "inline_keyboard": [
                    [{"text": "➕ Select Stocks", "callback_data": "menu:add_hub"}],
                    [{"text": "⬅️ Main Menu", "callback_data": "menu:home"}],
                ]
            },
        )
    total_pages = max(1, (len(watchlist) + page_size - 1) // page_size)
    page = max(0, min(page, total_pages - 1))
    chunk = watchlist[page * page_size : (page + 1) * page_size]
    rows: List[List[Dict[str, str]]] = []
    cur: List[Dict[str, str]] = []
    for sym in chunk:
        cur.append({"text": f"❌ {sym}", "callback_data": f"rem:{page}:{sym}"})
        if len(cur) == 3:
            rows.append(cur)
            cur = []
    if cur:
        rows.append(cur)

    nav: List[Dict[str, str]] = []
    if page > 0:
        nav.append({"text": "◀️ Prev", "callback_data": f"menu:remove:{page - 1}"})
    if total_pages > 1:
        nav.append({"text": f"Page {page + 1}/{total_pages}", "callback_data": "noop"})
    if page < total_pages - 1:
        nav.append({"text": "Next ▶️", "callback_data": f"menu:remove:{page + 1}"})
    if nav:
        rows.append(nav)

    rows.append([
        {"text": "🧹 Clear All", "callback_data": "menu:clear_now"},
        {"text": "⬅️ Main Menu", "callback_data": "menu:home"},
    ])
    return (
        f"<b>➖ Tap a stock to remove from Watchlist ({len(watchlist)} selected):</b>",
        {"inline_keyboard": rows},
    )


def _watchlist_summary_text(watchlist: List[str]) -> str:
    if not watchlist:
        return (
            "📋 <b>Scenario 1 — Your Telegram Watchlist (0 stocks)</b>\n\n"
            "No stocks selected yet.\n"
            "• Tap <b>➕ Select Stocks</b> below to pick from Top-30 / Sectors / A–Z\n"
            "• Or send <code>/add RELIANCE TCS INFY</code>"
        )
    joined = ", ".join(html.escape(s) for s in watchlist)
    return (
        f"📋 <b>Scenario 1 — Your Telegram Watchlist ({len(watchlist)} stocks)</b>\n\n"
        f"<code>{joined}</code>\n\n"
        f"Quick commands: <code>/add SYMBOL</code> | <code>/remove SYMBOL</code> | <code>/scan</code>"
    )


def _welcome_text(watchlist: List[str]) -> str:
    return (
        "🤖 <b>F&amp;O Breakout, .70/.75 &amp; Open=High/Low Bot</b>\n\n"
        "<b>Scenario 1 — Watchlist (.70/.75 Spot &amp; Future H/L/C):</b>\n"
        f"Monitors your selected stocks (currently <b>{len(watchlist)}</b>).\n\n"
        "<b>Scenario 2 — Intraday Stocks (.70/.75 Spot &amp; Future H/L):</b>\n"
        "Scans all 180+ F&amp;O stocks for intraday Spot/Future High or Low ending in <code>.70</code> / <code>.75</code>.\n\n"
        "<b>Open = High / Open = Low Scanner:</b>\n"
        "Lists F&amp;O stocks with <code>Open = Low</code> (Bullish) and <code>Open = High</code> (Bearish).\n\n"
        "Commands: <code>/add RELIANCE TCS</code> • <code>/remove TCS</code> • <code>/watchlist</code> • <code>/scan</code> • <code>/ohol</code>"
    )


def _format_invalid_suggestions(invalid: List[str]) -> str:
    if not invalid:
        return ""
    universe = get_fo_universe()
    parts: List[str] = []
    for bad in invalid:
        sug = get_close_matches(bad, universe, n=2, cutoff=0.5)
        if sug:
            parts.append(f"<code>{html.escape(bad)}</code> (did you mean {', '.join(sug)}?)")
        else:
            parts.append(f"<code>{html.escape(bad)}</code>")
    return "⚠️ Not in active NSE F&amp;O list: " + ", ".join(parts)


def handle_telegram_update(
    update: Dict[str, Any],
    bot_token: Optional[str] = None,
    config_path: Optional[Path] = None,
    scan_runner: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Handles a single Telegram `message` or `callback_query` update cleanly.
    `scan_runner` can be injected in tests or left default (`run_telegram_two_scenario_scan`).
    """
    tok = (bot_token or _resolve_bot_token()).strip()
    runner = scan_runner or run_telegram_two_scenario_scan

    # 1. Handle Inline Button Callbacks
    if "callback_query" in update:
        cb = update["callback_query"]
        cb_id = cb["id"]
        data = str(cb.get("data", ""))
        msg = cb.get("message") or {}
        chat_id = str(msg.get("chat", {}).get("id", "")).strip()
        message_id = msg.get("message_id")
        if not chat_id:
            return {"handled": False, "reason": "missing_chat_id"}

        cfg = load_telegram_watchlist_config(config_path=config_path)
        if chat_id not in cfg["authorized_chat_ids"]:
            cfg["authorized_chat_ids"].append(chat_id)
            save_telegram_watchlist_config(cfg, config_path=config_path)

        watchlist = get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)

        def _ack(text: str = ""):
            try:
                _tg_api_call("answerCallbackQuery", {"callback_query_id": cb_id, "text": text}, bot_token=tok, timeout=10)
            except Exception as ack_exc:
                print(f"[telegram_bot] answerCallbackQuery skipped ({data}): {ack_exc}")

        def _edit(text: str, markup: Dict[str, Any]):
            try:
                _tg_api_call(
                    "editMessageText",
                    {
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "text": text,
                        "parse_mode": "HTML",
                        "reply_markup": markup,
                    },
                    bot_token=tok,
                )
            except Exception as edit_exc:
                err_s = str(edit_exc).lower()
                if "message is not modified" in err_s:
                    return
                print(f"[telegram_bot] editMessageText fallback ({data}): {edit_exc}")
                send_telegram_raw_messages([text], chat_id=chat_id, bot_token=tok, reply_markup=markup)

        print(f"[telegram_bot] callback data={data} chat_id={chat_id}")

        if data == "noop":
            _ack()
            return {"handled": True, "action": "noop"}

        if data == "menu:home":
            _ack()
            _edit(_welcome_text(watchlist), _build_main_menu_keyboard(len(watchlist)))
            return {"handled": True, "action": "menu:home"}

        if data == "menu:watchlist":
            _ack()
            _edit(
                _watchlist_summary_text(watchlist),
                {
                    "inline_keyboard": [
                        [
                            {"text": "➕ Select More", "callback_data": "menu:add_hub"},
                            {"text": "➖ Remove", "callback_data": "menu:remove:0"},
                        ],
                        [{"text": "🎯 Scan Watchlist + Intraday .70/.75", "callback_data": "scan:both"}],
                        [{"text": "⬅️ Main Menu", "callback_data": "menu:home"}],
                    ]
                },
            )
            return {"handled": True, "action": "menu:watchlist"}

        if data == "menu:add_hub":
            _ack()
            _edit(
                "➕ <b>Select Stocks for Scenario 1 Watchlist</b>\nChoose a list, sector, browse A–Z, or type symbols:",
                _build_add_hub_keyboard(),
            )
            return {"handled": True, "action": "menu:add_hub"}

        if data == "menu:sectors":
            _ack()
            _edit("🏭 <b>Pick an NSE F&amp;O Sector:</b>", _build_sectors_keyboard())
            return {"handled": True, "action": "menu:sectors"}

        if data.startswith("pick:"):
            parts = data.split(":", 2)
            bucket = parts[1]
            page = int(parts[2]) if len(parts) > 2 else 0
            _ack()
            hdr, kb = _build_stock_picker_keyboard(bucket, page, watchlist)
            _edit(hdr, kb)
            return {"handled": True, "action": "pick", "bucket": bucket, "page": page}

        if data.startswith("tog:"):
            _, bucket, page_s, sym = data.split(":", 3)
            page = int(page_s)
            is_in, updated_wl = toggle_watchlist_symbol(sym, chat_id=chat_id, config_path=config_path)
            _ack(f"{'Added' if is_in else 'Removed'} {sym} ({len(updated_wl)} total)")
            hdr, kb = _build_stock_picker_keyboard(bucket, page, updated_wl)
            _edit(hdr, kb)
            return {"handled": True, "action": "toggle", "symbol": sym, "added": is_in}

        if data.startswith("menu:remove:"):
            page = int(data.split(":")[2])
            _ack()
            hdr, kb = _build_remove_picker_keyboard(watchlist, page=page)
            _edit(hdr, kb)
            return {"handled": True, "action": "menu:remove"}

        if data.startswith("rem:"):
            _, page_s, sym = data.split(":", 2)
            page = int(page_s)
            rem_res = remove_watchlist_symbols([sym], chat_id=chat_id, config_path=config_path)
            _ack(f"Removed {sym}")
            hdr, kb = _build_remove_picker_keyboard(rem_res["watchlist"], page=page)
            _edit(hdr, kb)
            return {"handled": True, "action": "remove", "symbol": sym}

        if data == "menu:clear_confirm":
            _ack()
            _edit(
                f"🧹 Clear all <b>{len(watchlist)}</b> stocks from your Telegram Watchlist?",
                {
                    "inline_keyboard": [
                        [
                            {"text": "✅ Yes, Clear Watchlist", "callback_data": "menu:clear_now"},
                            {"text": "❌ Cancel", "callback_data": "menu:home"},
                        ]
                    ]
                },
            )
            return {"handled": True, "action": "clear_confirm"}

        if data == "menu:clear_now":
            _set_watchlist_for_chat([], chat_id=chat_id, config_path=config_path)
            _ack("Watchlist cleared")
            _edit(_welcome_text([]), _build_main_menu_keyboard(0))
            return {"handled": True, "action": "clear_now"}

        if data == "preset:top30":
            add_res = add_watchlist_symbols(TOP_30_LIQUID, chat_id=chat_id, config_path=config_path)
            wl = add_res["watchlist"]
            _ack(f"Loaded Top 30 Liquid ({len(wl)} in watchlist)")
            _edit(_watchlist_summary_text(wl), _build_main_menu_keyboard(len(wl)))
            return {"handled": True, "action": "preset:top30"}

        if data == "preset:email":
            wl = load_email_watchlist_into_telegram(chat_id=chat_id, config_path=config_path)
            _ack(f"Synced {len(wl)} stocks from Email Watchlist")
            _edit(_watchlist_summary_text(wl), _build_main_menu_keyboard(len(wl)))
            return {"handled": True, "action": "preset:email"}

        if data == "mode:add_text":
            cfg = load_telegram_watchlist_config(config_path=config_path)
            cfg["pending_input_mode"][chat_id] = "ADD"
            save_telegram_watchlist_config(cfg, config_path=config_path)
            _ack()
            send_telegram_raw_messages(
                ["⌨️ Send stock symbol(s) separated by space or comma (e.g. <code>RELIANCE, SBIN, TRENT</code>):"],
                chat_id=chat_id,
                bot_token=tok,
            )
            return {"handled": True, "action": "mode:add_text"}

        if data.startswith("scan:"):
            kind = data.split(":", 1)[1]
            inc_s1 = kind in ("both", "s1")
            inc_s2 = kind in ("both", "s2")
            inc_oh = kind in ("both", "ohol")
            _ack("Running live NSE F&O scan...")
            send_telegram_raw_messages(
                ["⏳ Scanning live NSE F&amp;O Spot/Future &amp; Open=High/Low data, please wait ~15–25s..."],
                chat_id=chat_id,
                bot_token=tok,
            )

            def _do_cb_scan():
                try:
                    runner(
                        chat_id=chat_id,
                        send_alert=True,
                        skip_holiday_check=True,
                        include_scenario1=inc_s1,
                        include_scenario2=inc_s2,
                        include_open_hl=inc_oh,
                        include_empty_notices=True,
                        config_path=config_path,
                        bot_token=tok,
                    )
                except Exception as cb_scan_exc:
                    print(f"[telegram_bot] scan callback error: {cb_scan_exc}")
                    try:
                        send_telegram_raw_messages([f"⚠️ Scan error: {html.escape(str(cb_scan_exc))}"], chat_id=chat_id, bot_token=tok)
                    except Exception:
                        pass

            if scan_runner is None:
                threading.Thread(target=_do_cb_scan, daemon=True).start()
            else:
                _do_cb_scan()
            return {"handled": True, "action": f"scan:{kind}"}

        _ack()
        return {"handled": True, "action": "unknown_callback"}

    # 2. Handle Regular Text / Command Messages
    msg = update.get("message")
    if not msg or "text" not in msg:
        return {"handled": False, "reason": "no_text_message"}

    chat_id = str(msg.get("chat", {}).get("id", "")).strip()
    text = str(msg.get("text", "")).strip()
    if not chat_id or not text:
        return {"handled": False, "reason": "empty_text_or_chat"}

    cfg = load_telegram_watchlist_config(config_path=config_path)
    if chat_id not in cfg["authorized_chat_ids"]:
        cfg["authorized_chat_ids"].append(chat_id)
        save_telegram_watchlist_config(cfg, config_path=config_path)
        print(f"[option_a_worker] Registered user chat_id={chat_id}")

    watchlist = get_watchlist_for_chat(chat_id=chat_id, config_path=config_path)
    low = text.lower().strip()
    pending_mode = cfg.get("pending_input_mode", {}).get(chat_id)

    # Clear pending mode if user sends an explicit slash command
    if text.startswith("/") and pending_mode:
        cfg["pending_input_mode"].pop(chat_id, None)
        save_telegram_watchlist_config(cfg, config_path=config_path)
        pending_mode = None

    if low == "/id":
        send_telegram_raw_messages(
            [f"🆔 Your Telegram Chat ID is: <code>{html.escape(chat_id)}</code>\nUse this as <code>TELEGRAM_CHAT_ID</code>."],
            chat_id=chat_id,
            bot_token=tok,
        )
        return {"handled": True, "action": "id", "chat_id": chat_id}

    if low in ("/start", "/menu", "/help", "hi", "hello", "hey"):
        send_telegram_raw_messages(
            [_welcome_text(watchlist)],
            chat_id=chat_id,
            bot_token=tok,
            reply_markup=_build_main_menu_keyboard(len(watchlist)),
        )
        return {"handled": True, "action": "start"}

    if low in ("/watchlist", "/list"):
        send_telegram_raw_messages(
            [_watchlist_summary_text(watchlist)],
            chat_id=chat_id,
            bot_token=tok,
            reply_markup=_build_main_menu_keyboard(len(watchlist)),
        )
        return {"handled": True, "action": "watchlist"}

    if low == "/clear":
        _set_watchlist_for_chat([], chat_id=chat_id, config_path=config_path)
        send_telegram_raw_messages(
            ["🧹 Watchlist cleared (0 stocks)."],
            chat_id=chat_id,
            bot_token=tok,
            reply_markup=_build_main_menu_keyboard(0),
        )
        return {"handled": True, "action": "clear"}

    if low.startswith("/add") or pending_mode == "ADD":
        raw_arg = text[4:].strip() if low.startswith("/add") else text
        if low.startswith("/add") and "@" in raw_arg.split()[0] if raw_arg.split() else False:
            raw_arg = " ".join(raw_arg.split()[1:])
        if not raw_arg:
            cfg = load_telegram_watchlist_config(config_path=config_path)
            cfg["pending_input_mode"][chat_id] = "ADD"
            save_telegram_watchlist_config(cfg, config_path=config_path)
            send_telegram_raw_messages(
                ["Send stock names to add (e.g. <code>RELIANCE, TCS, SBIN</code>), or tap <b>➕ Select Stocks</b> below."],
                chat_id=chat_id,
                bot_token=tok,
                reply_markup=_build_add_hub_keyboard(),
            )
            return {"handled": True, "action": "add_prompt"}

        valid, invalid = parse_stock_symbols_input(raw_arg, allow_dynamic_nse=True)
        cfg = load_telegram_watchlist_config(config_path=config_path)
        cfg["pending_input_mode"].pop(chat_id, None)
        save_telegram_watchlist_config(cfg, config_path=config_path)

        res = add_watchlist_symbols(valid, chat_id=chat_id, config_path=config_path)
        parts = []
        if res["added"]:
            parts.append(f"✅ Added to Watchlist: <b>{', '.join(res['added'])}</b>")
        if res["already_present"]:
            parts.append(f"ℹ️ Already in Watchlist: {', '.join(res['already_present'])}")
        if invalid:
            parts.append(_format_invalid_suggestions(invalid))
        parts.append(f"\n📋 Total Watchlist: <b>{len(res['watchlist'])}</b> stock(s)")
        send_telegram_raw_messages(
            ["\n".join(parts)],
            chat_id=chat_id,
            bot_token=tok,
            reply_markup=_build_main_menu_keyboard(len(res["watchlist"])),
        )
        return {"handled": True, "action": "add", "added": res["added"], "invalid": invalid}

    if low.startswith("/remove") or low.startswith("/del"):
        arg = text.split(None, 1)[1] if len(text.split(None, 1)) > 1 else ""
        if not arg.strip():
            hdr, kb = _build_remove_picker_keyboard(watchlist, page=0)
            send_telegram_raw_messages([hdr], chat_id=chat_id, bot_token=tok, reply_markup=kb)
            return {"handled": True, "action": "remove_menu"}
        tokens = [t.strip().upper().replace(".NS", "") for t in re.split(r"[\s,;]+", arg) if t.strip()]
        res = remove_watchlist_symbols(tokens, chat_id=chat_id, config_path=config_path)
        parts = []
        if res["removed"]:
            parts.append(f"❌ Removed: <b>{', '.join(res['removed'])}</b>")
        if res["not_found"]:
            parts.append(f"ℹ️ Not in watchlist: {', '.join(res['not_found'])}")
        parts.append(f"\n📋 Remaining Watchlist: <b>{len(res['watchlist'])}</b> stock(s)")
        send_telegram_raw_messages(
            ["\n".join(parts)],
            chat_id=chat_id,
            bot_token=tok,
            reply_markup=_build_main_menu_keyboard(len(res["watchlist"])),
        )
        return {"handled": True, "action": "remove", "removed": res["removed"]}

    if low in ("/scan", "/both", "/7075", "/intraday", "/watchscan", "/watchlist_scan", "/ohol", "/openhl", "/open_hl", "/openhighlow"):
        is_ohol_only = low in ("/ohol", "/openhl", "/open_hl", "/openhighlow")
        inc_s1 = (not is_ohol_only) and (low != "/intraday")
        inc_s2 = (not is_ohol_only) and (low not in ("/watchscan", "/watchlist_scan"))
        inc_oh = is_ohol_only or (low in ("/scan", "/both", "/7075"))
        send_telegram_raw_messages(
            ["⏳ Scanning live NSE F&amp;O Spot/Future &amp; Open=High/Low data, please wait ~15–25s..."],
            chat_id=chat_id,
            bot_token=tok,
        )

        def _do_cmd_scan():
            try:
                runner(
                    chat_id=chat_id,
                    send_alert=True,
                    skip_holiday_check=True,
                    include_scenario1=inc_s1,
                    include_scenario2=inc_s2,
                    include_open_hl=inc_oh,
                    include_empty_notices=True,
                    config_path=config_path,
                    bot_token=tok,
                )
            except Exception as cmd_scan_exc:
                print(f"[telegram_bot] command scan error: {cmd_scan_exc}")
                try:
                    send_telegram_raw_messages([f"⚠️ Scan error: {html.escape(str(cmd_scan_exc))}"], chat_id=chat_id, bot_token=tok)
                except Exception:
                    pass

        if scan_runner is None:
            threading.Thread(target=_do_cmd_scan, daemon=True).start()
        else:
            _do_cmd_scan()
        return {"handled": True, "action": f"cmd:{low}"}

    # Convenience: if user sends raw ticker symbol(s) directly (e.g. "RELIANCE SBIN CDSL")
    valid_raw, invalid_raw = parse_stock_symbols_input(text, allow_dynamic_nse=True)
    if valid_raw and not invalid_raw:
        res = add_watchlist_symbols(valid_raw, chat_id=chat_id, config_path=config_path)
        msg_txt = (
            f"✅ Added to Watchlist: <b>{', '.join(valid_raw)}</b>\n"
            f"📋 Total Watchlist: <b>{len(res['watchlist'])}</b> stock(s)"
        )
        send_telegram_raw_messages(
            [msg_txt],
            chat_id=chat_id,
            bot_token=tok,
            reply_markup=_build_main_menu_keyboard(len(res["watchlist"])),
        )
        return {"handled": True, "action": "quick_add", "added": valid_raw}

    send_telegram_raw_messages(
        [
            "Use <code>/start</code> for the interactive menu, <code>/add RELIANCE TCS</code> to add stocks, "
            "or <code>/scan</code> for live Scenario 1 + Scenario 2 <code>.70 / .75</code> alerts."
        ],
        chat_id=chat_id,
        bot_token=tok,
        reply_markup=_build_main_menu_keyboard(len(watchlist)),
    )
    return {"handled": True, "action": "fallback_help"}


def process_pending_telegram_updates(
    bot_token: Optional[str] = None,
    config_path: Optional[Path] = None,
    timeout: int = 0,
    scan_runner: Optional[Callable[..., Dict[str, Any]]] = None,
) -> int:
    """
    Polls Telegram `getUpdates` once from `last_update_id + 1`, processes any pending
    messages/button clicks, and saves the new `last_update_id`. Returns count processed.
    """
    tok = (bot_token or _resolve_bot_token()).strip()
    cfg = load_telegram_watchlist_config(config_path=config_path)
    offset = int(cfg.get("last_update_id", 0) or 0) + 1
    res = _tg_api_call(
        "getUpdates",
        payload={"offset": offset, "timeout": timeout, "allowed_updates": ["message", "callback_query"]},
        bot_token=tok,
        timeout=timeout + 10,
    )
    updates = res.get("result", []) if isinstance(res, dict) else []
    processed = 0
    max_uid = int(cfg.get("last_update_id", 0) or 0)

    for upd in updates:
        uid = int(upd.get("update_id", 0) or 0)
        try:
            handle_telegram_update(
                upd,
                bot_token=tok,
                config_path=config_path,
                scan_runner=scan_runner,
            )
        except Exception as exc:
            print(f"[telegram_bot] Error handling update {uid}: {exc}")
        if uid > max_uid:
            max_uid = uid
        processed += 1

    if updates:
        latest_cfg = load_telegram_watchlist_config(config_path=config_path)
        latest_cfg["last_update_id"] = max(int(latest_cfg.get("last_update_id", 0) or 0), max_uid)
        save_telegram_watchlist_config(latest_cfg, config_path=config_path)

    return processed


def _is_nse_market_hours_ist(now_ist: datetime.datetime) -> bool:
    """Returns True during NSE intraday alert window (09:15 - 15:36 IST)."""
    mins = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 36)


def _match_exact_slot_window(now_ist: datetime.datetime, target_hm: str, grace_minutes: int = 2) -> bool:
    """Matches exact HH:MM (or within `grace_minutes` after, to survive loop latency without missing)."""
    th, tm = [int(x) for x in target_hm.split(":")]
    target_mins = th * 60 + tm
    cur_mins = now_ist.hour * 60 + now_ist.minute
    return target_mins <= cur_mins <= (target_mins + grace_minutes)


def start_render_health_server(
    port: Optional[int] = None,
    config_path: Optional[Path] = None,
) -> ThreadingHTTPServer:
    """
    Starts a lightweight HTTP `/health` server bound to `0.0.0.0:$PORT` so Render Free
    Web Services pass port health checks and stay awake via `cron-job.org` pings.
    """
    bind_port = int(port if port is not None else os.environ.get("PORT", "10000"))

    class _HealthHandler(BaseHTTPRequestHandler):
        def _write_health(self, include_body: bool = True):
            cfg = load_telegram_watchlist_config(config_path=config_path)
            now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")
            payload = {
                "status": "ok",
                "service": "nse-fo-telegram-bot",
                "time_ist": now_ist,
                "watchlist_count": len(cfg.get("watchlist_symbols", [])),
                "authorized_chats": len(cfg.get("authorized_chat_ids", [])),
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if include_body:
                self.wfile.write(raw)

        def do_GET(self):
            self._write_health(include_body=True)

        def do_HEAD(self):
            self._write_health(include_body=False)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("0.0.0.0", bind_port), _HealthHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"[render_health] HTTP health endpoint listening on 0.0.0.0:{bind_port} (/health)")
    return server


def run_telegram_polling_loop(
    auto_schedule: bool = False,
    continuous_70_75: bool = False,
    monitor_interval_seconds: int = 180,
    with_email: bool = False,
    enable_health_server: bool = False,
    web_port: Optional[int] = None,
    schedule_times_ist: Tuple[str, ...] = ("10:16", "12:30", "14:00", "15:35"),
    poll_timeout: int = 5,
    config_path: Optional[Path] = None,
) -> None:
    """
    Option A Always-On Worker (supports Render Free Web Service + GitHub Gist persistence):
      1. Optional HTTP `/health` endpoint (`enable_health_server=True`) bound to `0.0.0.0:$PORT`.
      2. Restores watchlist & dedupe state from GitHub Gist (`TG_STATE_GIST_ID` + `GH_GIST_TOKEN`) on boot.
      3. Interactive Telegram bot (`getUpdates` short-poll): instant replies to `/start`,
         stock button toggles, `/add`, `/remove`, `/scan`, `/ohol`.
      4. Continuous `.70/.75` & `Open=High/Low` Monitor (`continuous_70_75=True`): scans every
         `monitor_interval_seconds` during NSE market hours (09:15-15:36 IST) and fires ONCE per match.
      5. Exact-Time Warm Breakout Alerts (`auto_schedule=True`): fires `10:16 AM IST` (Intraday IH & R1)
         and `03:35 PM IST` (EOD Swing) directly from the warm worker with zero GitHub VM boot delay.
         When `with_email=True`, also runs Spot/Future .70/.75 email scans at 10:16, 12:30, 14:00, 15:35 IST.
    """
    import live_automation_workflow as law
    import spot_fut_email_alerts as sfea

    tok = _resolve_bot_token()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    try:
        _tg_api_call("deleteWebhook", {"drop_pending_updates": False}, bot_token=tok, timeout=10)
    except Exception:
        pass
    if config_path is None:
        pull_config_from_gist(config_path=config_path)
    if enable_health_server:
        start_render_health_server(port=web_port, config_path=config_path)
    print(
        f"[option_a_worker] Started (auto_schedule={auto_schedule}, continuous_70_75={continuous_70_75}, "
        f"monitor_interval={monitor_interval_seconds}s, with_email={with_email}, "
        f"health_server={enable_health_server})..."
    )

    def _run_background_scans(now_dt: datetime.datetime):
        if not _SCAN_LOCK.acquire(blocking=False):
            return
        try:
            today_str = str(now_dt.date())
            cfg = load_telegram_watchlist_config(config_path=config_path)
            fired_slots = set(cfg.get("fired_exact_slots", []))

            def _mark_slot_fired(slot_id: str):
                latest = load_telegram_watchlist_config(config_path=config_path)
                lst = latest.setdefault("fired_exact_slots", [])
                if slot_id not in lst:
                    lst.append(slot_id)
                    save_telegram_watchlist_config(latest, config_path=config_path)

            # 1. Exact 10:16 AM IST — Intraday IH & R1 Top X Setups
            ih_slot = f"{today_str}_10:16_IH"
            if auto_schedule and _match_exact_slot_window(now_dt, "10:16") and ih_slot not in fired_slots:
                _mark_slot_fired(ih_slot)
                print(f"[option_a_worker] Triggering exact 10:16 AM IST Intraday IH scan ({now_dt.strftime('%H:%M:%S')})...")
                try:
                    ih_res = law.run_intraday_ih_scan(send_alert=True, skip_holiday_check=True)
                    print(f"[option_a_worker] 10:16 IH done: setups={ih_res.get('count')} dispatched={ih_res.get('dispatched')}")
                except Exception as ih_exc:
                    print(f"[option_a_worker] 10:16 IH error: {ih_exc}")

            # 1B. Exact Friday 03:15 PM IST — Weekly Lock Summary (re-evaluates mid-week UNCONFIRMED tickers)
            wlock_slot = f"{today_str}_15:15_WEEKLY_LOCK"
            if auto_schedule and now_dt.weekday() == 4 and _match_exact_slot_window(now_dt, "15:15") and wlock_slot not in fired_slots:
                _mark_slot_fired(wlock_slot)
                print(f"[option_a_worker] Triggering Friday 15:15 IST Weekly Lock summary ({now_dt.strftime('%H:%M:%S')})...")
                try:
                    wl_res = law.run_friday_weekly_lock_scan(send_alert=True, skip_holiday_check=True, config_path=config_path)
                    print(f"[option_a_worker] 15:15 Weekly Lock done: confirmed={wl_res.get('confirmed_count')} failed={wl_res.get('failed_count')} dispatched={wl_res.get('dispatched')}")
                except Exception as wl_exc:
                    print(f"[option_a_worker] 15:15 Weekly Lock error: {wl_exc}")

            # 2. Exact 03:35 PM IST — EOD Swing Top X Setups
            eod_slot = f"{today_str}_15:35_EOD"
            if auto_schedule and _match_exact_slot_window(now_dt, "15:35") and eod_slot not in fired_slots:
                _mark_slot_fired(eod_slot)
                print(f"[option_a_worker] Triggering exact 03:35 PM IST EOD Swing scan ({now_dt.strftime('%H:%M:%S')})...")
                try:
                    eod_res = law.run_eod_swing_scan(send_alert=True, skip_holiday_check=True)
                    print(f"[option_a_worker] 15:35 EOD done: setups={eod_res.get('count')} dispatched={eod_res.get('dispatched')}")
                except Exception as eod_exc:
                    print(f"[option_a_worker] 15:35 EOD error: {eod_exc}")

            # 3. Optional scheduled Spot/Future .70/.75 Email alerts (10:16, 12:30, 14:00, 15:35)
            if with_email:
                for em_hm in schedule_times_ist:
                    em_slot = f"{today_str}_{em_hm}_EMAIL"
                    if _match_exact_slot_window(now_dt, em_hm) and em_slot not in fired_slots:
                        _mark_slot_fired(em_slot)
                        sess_lbl = "Closing Summary" if em_hm == "15:35" else "Intraday Check"
                        try:
                            em_res = sfea.run_spot_fut_70_75_email_scan(
                                session_label=sess_lbl, send_email=True, skip_holiday_check=True
                            )
                            print(f"[option_a_worker] {em_hm} Email: matched={em_res.get('matched_count')} dispatched={em_res.get('dispatched')}")
                        except Exception as em_exc:
                            print(f"[option_a_worker] {em_hm} Email error: {em_exc}")

            # 4. Continuous Both-Scenario .70/.75 & Open=H/L Monitor
            if continuous_70_75 and _is_nse_market_hours_ist(now_dt):
                try:
                    tick_res = run_continuous_two_scenario_tick(
                        send_alert=True,
                        skip_holiday_check=True,
                        include_open_hl=(now_dt.hour > 9 or (now_dt.hour == 9 and now_dt.minute >= 30)),
                        config_path=config_path,
                        bot_token=tok,
                    )
                    if tick_res.get("new_s1_count") or tick_res.get("new_s2_count") or tick_res.get("new_ohol_count"):
                        print(
                            f"[option_a_worker] Match Hit @ {tick_res.get('scan_time_ist')}: "
                            f"S1_new={tick_res.get('new_s1_count')} S2_new={tick_res.get('new_s2_count')} "
                            f"OHOL_new={tick_res.get('new_ohol_count')} dispatched={tick_res.get('dispatched')}"
                        )
                except Exception as mon_exc:
                    print(f"[option_a_worker] .70/.75 Monitor warning: {mon_exc}")
        finally:
            _SCAN_LOCK.release()

    last_monitor_ts = 0.0
    while True:
        try:
            process_pending_telegram_updates(bot_token=tok, timeout=poll_timeout, config_path=config_path)
        except KeyboardInterrupt:
            print("\n[option_a_worker] Stopped by user.")
            break
        except Exception as exc:
            print(f"[option_a_worker] Poll warning: {exc}")
            time.sleep(3)

        now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
        if not is_nse_trading_day(now_ist.date()):
            continue

        cfg = load_telegram_watchlist_config(config_path=config_path)
        fired_slots = set(cfg.get("fired_exact_slots", []))
        today_str = str(now_ist.date())
        exact_due = (
            (auto_schedule and _match_exact_slot_window(now_ist, "10:16") and f"{today_str}_10:16_IH" not in fired_slots)
            or (auto_schedule and now_ist.weekday() == 4 and _match_exact_slot_window(now_ist, "15:15") and f"{today_str}_15:15_WEEKLY_LOCK" not in fired_slots)
            or (auto_schedule and _match_exact_slot_window(now_ist, "15:35") and f"{today_str}_15:35_EOD" not in fired_slots)
            or (with_email and any(_match_exact_slot_window(now_ist, h) and f"{today_str}_{h}_EMAIL" not in fired_slots for h in schedule_times_ist))
        )
        now_mono = time.monotonic()
        mon_due = (
            continuous_70_75
            and _is_nse_market_hours_ist(now_ist)
            and (now_mono - last_monitor_ts) >= max(30, int(monitor_interval_seconds))
        )
        if (exact_due or mon_due) and not _SCAN_LOCK.locked():
            if mon_due:
                last_monitor_ts = now_mono
            threading.Thread(target=_run_background_scans, args=(now_ist,), daemon=True).start()


def main():
    parser = argparse.ArgumentParser(description="Telegram Watchlist Selector & Option A Two-Scenario .70/.75 Bot")
    parser.add_argument("--poll", action="store_true", help="Run interactive Telegram long-polling loop.")
    parser.add_argument("--option-a", action="store_true", help="Run full Option A worker (interactive + continuous .70/.75 + exact 10:16/15:35 IH/EOD).")
    parser.add_argument("--render-web", action="store_true", help="Run Option A worker with HTTP /health server bound to $PORT for Render Free Web Service.")
    parser.add_argument("--auto-schedule", action="store_true", help="With --poll, trigger exact 10:16 IH & 15:35 EOD scans.")
    parser.add_argument("--continuous-70-75", action="store_true", help="With --poll, monitor both .70/.75 scenarios continuously during market hours.")
    parser.add_argument("--monitor-interval", type=int, default=180, help="Seconds between .70/.75 checks (default: 180s = 3 mins).")
    parser.add_argument("--with-email", action="store_true", help="Also run .70/.75 Gmail alerts at 10:16, 12:30, 14:00, 15:35 IST.")
    parser.add_argument("--scan", action="store_true", help="Run one-shot Scenario 1 + Scenario 2 .70/.75 scan.")
    parser.add_argument("--dry-run", action="store_true", help="With --scan, print output without sending Telegram messages.")
    parser.add_argument("--top30", action="store_true", help="With --scan, scan TOP_30_LIQUID instead of full F&O universe.")
    args = parser.parse_args()

    if args.render_web or args.option_a or args.poll:
        run_telegram_polling_loop(
            auto_schedule=args.render_web or args.option_a or args.auto_schedule,
            continuous_70_75=args.render_web or args.option_a or args.continuous_70_75,
            monitor_interval_seconds=args.monitor_interval,
            with_email=args.with_email,
            enable_health_server=args.render_web or bool(os.environ.get("PORT")),
        )
        return

    if args.scan:
        syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
        res = run_telegram_two_scenario_scan(
            universe_symbols=syms,
            send_alert=not args.dry_run,
            skip_holiday_check=args.dry_run,
        )
        print(
            f"[telegram_two_scenario] status={res.get('status')} "
            f"watchlist={res.get('watchlist_count', 0)} s1_matches={res.get('scenario1_count', 0)} "
            f"s2_matches={res.get('scenario2_count', 0)} dispatched={res.get('dispatched', False)}"
        )
        for idx, m in enumerate(res.get("messages", []), start=1):
            print(f"\n--- Telegram Message {idx} ({len(m)} chars) ---\n{m}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
