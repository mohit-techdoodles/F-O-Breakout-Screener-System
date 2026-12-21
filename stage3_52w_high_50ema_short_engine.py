"""Stage 3 Distribution: 52-Week High to 50 EMA Breakdown Short & Backtest Engine.

Implements the complete specification for:
  1. Setup Identification & Bear-Trap Filters (52W High Recency 15-45d,
     >=15/20 prior closes above 50 EMA, weak bottom-30% breakdown close,
     >=1.5x SMA20 volume, 50 EMA slope <=2.5%, single-day drop >= -5.0%).
  2. Mode A (Immediate Breakdown) & Mode B (Retest "Kiss of Death" within 1-5 bars
     after structural 50 EMA breakdown — catching setups even when Mode A was skipped
     by bear-trap guardrails per Option 1).
  3. Zero Look-Ahead 5-Year Comparative Backtester (t+1 Open * 0.999 short slippage,
     Mode A/B tight SL rules, T1 EMA_100/2R, T2 EMA_200, 20-day time stop, and
     conservative intrabar check order: High >= SL evaluated before Low <= Target).
  4. 5-Year Daily OHLCV loader (`data/1d/{TICKER}.parquet` with yfinance fallback)
     and Section 6 Screener V2 Sector Rotation / Darvas / BBKC / F&O Risk integration.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

import fno_derivatives_risk_layer
import dual_30w_sma_gatekeeper_engine
from fo_stocks import get_yf_symbol, sanitize_symbol

DEFAULT_PARQUET_DIR = Path(os.path.dirname(os.path.abspath(__file__))) / "data" / "1d"

DEFAULT_RECENCY_MIN = 15
DEFAULT_RECENCY_MAX = 45
DEFAULT_MIN_ABOVE_50_DAYS = 15
DEFAULT_MAX_CLOSE_POS = 0.30
DEFAULT_VOL_MULT = 1.5
DEFAULT_MAX_EMA50_SLOPE_PCT = 0.025
DEFAULT_MAX_DROP_PCT = 0.05
DEFAULT_RETEST_WINDOW = 5
DEFAULT_RETEST_EMA_TOL = 0.995
DEFAULT_MAX_HOLD_DAYS = 20
DEFAULT_SLIPPAGE_PCT = 0.001
DEFAULT_SL_BUFFER_PCT = 0.002
DEFAULT_ROLLOVER_DAYS = 8
DEFAULT_SECTOR_MAX_BREADTH = 40.0


def _ensure_ohlcv(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    work = df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        ohlcv_keys = {"open", "high", "low", "close", "volume", "adj close"}
        resolved = []
        for c in work.columns:
            picked = next((str(lvl).strip().title() for lvl in c if str(lvl).strip().lower() in ohlcv_keys), str(c[-1]))
            resolved.append("Close" if picked == "Adj Close" else picked)
        work.columns = resolved
    work = work.loc[:, ~work.columns.duplicated()].copy()
    req = ("Open", "High", "Low", "Close")
    if any(c not in work.columns for c in req):
        return pd.DataFrame()
    if "Volume" not in work.columns:
        work["Volume"] = 0.0
    work = work.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(float)
    return work.dropna(subset=["Open", "High", "Low", "Close"])


def _resolve_short_targets(
    entry_px: float,
    sl_px: float,
    ema_100: float,
    ema_200: float,
    t1_mode: str = "auto",
) -> Tuple[float, float]:
    """Resolve trader-optimal T1 & T2 short targets below entry_px.

    Modes:
      - 'auto': Use EMA_100 when it offers >= 1.5R below entry; else Entry - 2.0R.
      - 'ema100': Use EMA_100 when strictly < Entry; else Entry - 2.0R.
      - '2r': Fixed Entry - 2.0R.
    T2 defaults to EMA_200 when strictly below T1, else T1 - 1.0R.
    """
    risk = max(0.05, float(sl_px) - float(entry_px))
    target_2r = float(entry_px) - 2.0 * risk
    has_100 = pd.notna(ema_100) and np.isfinite(ema_100) and float(ema_100) < float(entry_px)
    has_200 = pd.notna(ema_200) and np.isfinite(ema_200)

    mode = str(t1_mode or "auto").strip().lower()
    if mode == "2r":
        t1 = target_2r
    elif mode == "ema100":
        t1 = float(ema_100) if has_100 else target_2r
    else:
        min_15r = float(entry_px) - 1.5 * risk
        t1 = float(ema_100) if (has_100 and float(ema_100) <= min_15r) else target_2r

    if has_200 and float(ema_200) < t1:
        t2 = float(ema_200)
    else:
        t2 = t1 - risk

    return round(float(t1), 2), round(float(t2), 2)


def scan_52w_high_50ema_short(
    df: Optional[pd.DataFrame],
    recency_min: int = DEFAULT_RECENCY_MIN,
    recency_max: int = DEFAULT_RECENCY_MAX,
    min_above_50_days: int = DEFAULT_MIN_ABOVE_50_DAYS,
    max_close_pos: float = DEFAULT_MAX_CLOSE_POS,
    vol_mult: float = DEFAULT_VOL_MULT,
    max_ema50_slope_pct: float = DEFAULT_MAX_EMA50_SLOPE_PCT,
    max_drop_pct: float = DEFAULT_MAX_DROP_PCT,
    retest_window: int = DEFAULT_RETEST_WINDOW,
    retest_ema_tol: float = DEFAULT_RETEST_EMA_TOL,
    retest_after_fresh_only: bool = False,
    use_30w_backtest_gate: bool = False,
    bypass_30w_early_dist: bool = True,
    require_30w_slope: bool = False,
) -> pd.DataFrame:
    """Flag Mode A (Immediate Breakdown) and Mode B (Retest "Kiss of Death") on Daily OHLCV."""
    out = _ensure_ohlcv(df)
    if out.empty:
        return out

    out["ema_20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["ema_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema_100"] = out["Close"].ewm(span=100, adjust=False).mean()
    out["ema_200"] = out["Close"].ewm(span=200, adjust=False).mean()
    out["vol_sma_20"] = out["Volume"].rolling(20, min_periods=5).mean()

    # 1. 52-Week High Recency (min_periods=120 handles partial 1Y/2Y histories safely)
    min_p_52w = min(120, max(30, len(out) // 2)) if len(out) < 120 else 120
    out["high_52w"] = out["High"].rolling(252, min_periods=min_p_52w).max()
    idx = np.arange(len(out), dtype=float)
    last_hi = pd.Series(
        np.where(out["High"] >= out["high_52w"], idx, np.nan),
        index=out.index,
    ).ffill()
    out["days_since_52w_high"] = idx - last_hi

    # 2. Prior Uptrend, Close Quality & Bear-Trap Guardrails
    above_50 = (out["Close"] > out["ema_50"]).astype(float)
    out["above_50_count"] = above_50.shift(1).rolling(20, min_periods=20).sum()

    bar_range = (out["High"] - out["Low"]).replace(0.0, np.nan)
    out["close_pos"] = (out["Close"] - out["Low"]) / bar_range

    ema50_prev10 = out["ema_50"].shift(10).replace(0.0, np.nan)
    out["ema50_slope_10d"] = (out["ema_50"] / ema50_prev10) - 1.0

    prev_close = out["Close"].shift(1).replace(0.0, np.nan)
    out["day_drop_pct"] = (out["Close"] / prev_close) - 1.0

    # Structural breakdown anchor (Filters 1-3: recency, prior uptrend, weak close + vol cross below EMA_50)
    vol_cond = out["Volume"] >= (out["vol_sma_20"] * float(vol_mult))
    out["raw_50ema_breakdown"] = (
        out["days_since_52w_high"].between(int(recency_min), int(recency_max))
        & (out["above_50_count"] >= int(min_above_50_days))
        & (out["Close"] < out["ema_50"])
        & (out["Close"].shift(1) >= out["ema_50"].shift(1))
        & (out["close_pos"] <= float(max_close_pos))
        & vol_cond
    ).fillna(False).astype(bool)

    slope_ok = (out["ema50_slope_10d"] <= float(max_ema50_slope_pct)).fillna(False).astype(bool)
    drop_ok = (out["day_drop_pct"] >= -abs(float(max_drop_pct))).fillna(False).astype(bool)

    # 3. Mode A: Fresh Breakdown Below 50 EMA (passes all Bear-Trap Guardrails)
    fresh_mask = (out["raw_50ema_breakdown"] & slope_ok & drop_ok).astype(bool)

    if use_30w_backtest_gate:
        w30_df = dual_30w_sma_gatekeeper_engine.compute_30w_regime_series_for_backtest(
            out, require_slope=require_30w_slope
        )
        if not w30_df.empty and "sma_30w_lagged" in w30_df.columns:
            out["sma_30w_lagged"] = w30_df["sma_30w_lagged"]
            out["regime_30w_lagged"] = w30_df["regime_30w_lagged"]
            if not bypass_30w_early_dist:
                bear_30w = (w30_df["regime_30w_lagged"] == "BEAR").fillna(False).astype(bool)
                out["raw_50ema_breakdown"] = (out["raw_50ema_breakdown"] & bear_30w).astype(bool)
                fresh_mask = (fresh_mask & bear_30w).astype(bool)

    out["fresh_50ema_breakdown"] = fresh_mask

    # Skip reason when structural breakdown occurred but Mode A waited for retest
    raw_only = out["raw_50ema_breakdown"] & (~out["fresh_50ema_breakdown"])
    out["mode_a_wait_retest"] = raw_only
    out["guardrail_skip_reason"] = np.where(
        raw_only & (~slope_ok),
        "Steep 50 EMA Slope (>2.5%)",
        np.where(raw_only & (~drop_ok), "Overextended Single-Day Drop (>5%)", "NONE"),
    )

    # 4. Mode B: "Kiss of Death" Retest (1..retest_window bars after breakdown)
    anchor_series = out["fresh_50ema_breakdown"] if retest_after_fresh_only else out["raw_50ema_breakdown"]
    recent_break = (
        anchor_series.astype(bool)
        .shift(1, fill_value=False)
        .rolling(int(retest_window), min_periods=1)
        .max()
        == 1
    )
    out["retest_50ema_short"] = (
        recent_break
        & (out["High"] >= out["ema_50"] * float(retest_ema_tol))
        & (out["Close"] < out["ema_50"])
        & (out["Close"] < out["Open"])
    ).fillna(False).astype(bool)

    # Structural Stop-Loss per mode (Mode A: min(High * 1.002, EMA_20) if EMA_20 > Close; Mode B: High * 1.002)
    raw_sl_high = out["High"] * (1.0 + DEFAULT_SL_BUFFER_PCT)
    ema20_valid_sl = np.where(out["ema_20"] > out["Close"], np.minimum(raw_sl_high, out["ema_20"]), raw_sl_high)
    out["mode_a_sl"] = np.where(out["fresh_50ema_breakdown"], np.round(ema20_valid_sl, 2), np.nan)
    out["mode_b_sl"] = np.where(out["retest_50ema_short"], np.round(raw_sl_high, 2), np.nan)

    return out


def _simulate_short_mode_trades(
    scanned: pd.DataFrame,
    signal_col: str,
    mode_label: str,
    symbol: str = "SYM",
    max_hold_days: int = DEFAULT_MAX_HOLD_DAYS,
    slippage_pct: float = DEFAULT_SLIPPAGE_PCT,
    sl_buffer_pct: float = DEFAULT_SL_BUFFER_PCT,
    t1_mode: str = "auto",
) -> pd.DataFrame:
    """Zero look-ahead short trade simulator for Mode A or Mode B on Daily OHLCV."""
    columns = [
        "Symbol", "Mode", "Signal_Date", "Entry_Date", "Exit_Date",
        "Entry_Price", "Stop_Loss", "Target_T1", "Target_T2", "Exit_Price",
        "Return_%", "R_Multiple", "MAE_%", "MFE_%", "Hold_Days", "Exit_Reason",
    ]
    if scanned is None or scanned.empty or signal_col not in scanned.columns:
        return pd.DataFrame(columns=columns)

    n = len(scanned)
    trades: List[Dict[str, Any]] = []
    busy_until = -1

    opens = scanned["Open"].to_numpy(dtype=float)
    highs = scanned["High"].to_numpy(dtype=float)
    lows = scanned["Low"].to_numpy(dtype=float)
    closes = scanned["Close"].to_numpy(dtype=float)
    ema20_arr = scanned["ema_20"].to_numpy(dtype=float)
    ema100_arr = scanned["ema_100"].to_numpy(dtype=float)
    ema200_arr = scanned["ema_200"].to_numpy(dtype=float)
    signals = scanned[signal_col].to_numpy(dtype=bool)
    idx_vals = scanned.index

    for t in range(0, n - 1):
        if t <= busy_until or not signals[t]:
            continue

        entry_idx = t + 1
        raw_open = float(opens[entry_idx])
        if not np.isfinite(raw_open) or raw_open <= 0:
            continue
        entry_px = round(raw_open * (1.0 - float(slippage_pct)), 2)

        sl_cand = float(highs[t]) * (1.0 + float(sl_buffer_pct))
        if mode_label == "Mode A" and np.isfinite(ema20_arr[t]) and float(ema20_arr[t]) > entry_px:
            sl_cand = min(sl_cand, float(ema20_arr[t]))
        sl_px = round(sl_cand, 2)
        if sl_px <= entry_px:
            continue

        t1_px, t2_px = _resolve_short_targets(
            entry_px=entry_px,
            sl_px=sl_px,
            ema_100=float(ema100_arr[t]),
            ema_200=float(ema200_arr[t]),
            t1_mode=t1_mode,
        )

        exit_idx = min(n - 1, entry_idx + int(max_hold_days) - 1)
        exit_px = float(closes[exit_idx])
        exit_reason = "TIME"
        max_hi = float(highs[entry_idx])
        min_lo = float(lows[entry_idx])

        for j in range(entry_idx, exit_idx + 1):
            bar_hi = float(highs[j])
            bar_lo = float(lows[j])
            max_hi = max(max_hi, bar_hi)
            min_lo = min(min_lo, bar_lo)

            # Conservative intrabar ordering: evaluate High >= SL BEFORE Low <= Target
            if bar_hi >= sl_px:
                exit_idx = j
                exit_px = sl_px
                exit_reason = "SL"
                break
            if bar_lo <= t1_px:
                exit_idx = j
                exit_px = t1_px
                exit_reason = "TARGET"
                break

        hold_days = int(exit_idx - entry_idx + 1)
        ret_pct = ((entry_px - exit_px) / entry_px) * 100.0
        risk = sl_px - entry_px
        r_mult = (entry_px - exit_px) / risk if risk > 0 else 0.0
        mae_pct = max(0.0, ((max_hi - entry_px) / entry_px) * 100.0)
        mfe_pct = max(0.0, ((entry_px - min_lo) / entry_px) * 100.0)

        trades.append({
            "Symbol": symbol,
            "Mode": mode_label,
            "Signal_Date": str(idx_vals[t])[:10],
            "Entry_Date": str(idx_vals[entry_idx])[:10],
            "Exit_Date": str(idx_vals[exit_idx])[:10],
            "Entry_Price": round(entry_px, 2),
            "Stop_Loss": round(sl_px, 2),
            "Target_T1": round(t1_px, 2),
            "Target_T2": round(t2_px, 2),
            "Exit_Price": round(exit_px, 2),
            "Return_%": round(ret_pct, 2),
            "R_Multiple": round(r_mult, 2),
            "MAE_%": round(mae_pct, 2),
            "MFE_%": round(mfe_pct, 2),
            "Hold_Days": hold_days,
            "Exit_Reason": exit_reason,
        })
        busy_until = exit_idx

    return pd.DataFrame(trades, columns=columns)


def summarize_mode_trades(trades_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute Section 5 Performance Metrics for one mode's trade log."""
    if trades_df is None or trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "avg_r_multiple": 0.0,
            "avg_mae_pct": 0.0,
            "avg_hold_days": 0.0,
            "target_exits": 0,
            "sl_exits": 0,
            "time_exits": 0,
            "exit_split": "0T / 0SL / 0Time",
        }

    rets = pd.to_numeric(trades_df["Return_%"], errors="coerce").dropna()
    r_mults = pd.to_numeric(trades_df["R_Multiple"], errors="coerce").dropna()
    maes = pd.to_numeric(trades_df["MAE_%"], errors="coerce").dropna()
    holds = pd.to_numeric(trades_df["Hold_Days"], errors="coerce").dropna()

    total = len(trades_df)
    win_rate = float((rets > 0).mean() * 100.0) if not rets.empty else 0.0
    gross_profit = float(rets[rets > 0].sum())
    gross_loss = abs(float(rets[rets < 0].sum()))
    if gross_loss > 0:
        pf = round(gross_profit / gross_loss, 2)
    else:
        pf = float("inf") if gross_profit > 0 else 0.0

    counts = trades_df["Exit_Reason"].astype(str).value_counts().to_dict()
    tgt_n = int(counts.get("TARGET", 0))
    sl_n = int(counts.get("SL", 0))
    time_n = int(counts.get("TIME", 0))

    return {
        "total_trades": total,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": pf,
        "avg_r_multiple": round(float(r_mults.mean()), 2) if not r_mults.empty else 0.0,
        "avg_mae_pct": round(float(maes.mean()), 2) if not maes.empty else 0.0,
        "avg_hold_days": round(float(holds.mean()), 1) if not holds.empty else 0.0,
        "target_exits": tgt_n,
        "sl_exits": sl_n,
        "time_exits": time_n,
        "exit_split": f"{tgt_n} Target ({tgt_n / total * 100:.0f}%) / {sl_n} SL ({sl_n / total * 100:.0f}%) / {time_n} Time ({time_n / total * 100:.0f}%)",
    }


def build_comparative_backtest_table(
    mode_a_trades: pd.DataFrame,
    mode_b_trades: pd.DataFrame,
) -> pd.DataFrame:
    """Build exact Section 5 Comparative Backtest Results Schema DataFrame."""
    m_a = summarize_mode_trades(mode_a_trades)
    m_b = summarize_mode_trades(mode_b_trades)

    def _fmt_pf(val: float) -> str:
        return "INF" if np.isinf(val) else f"{val:.2f}"

    rows = [
        {"Performance Metric": "Total Trades", "Mode A: Immediate Breakdown": str(m_a["total_trades"]), "Mode B: Retest Entry": str(m_b["total_trades"])},
        {"Performance Metric": "Win Rate (%)", "Mode A: Immediate Breakdown": f"{m_a['win_rate_pct']:.2f}%", "Mode B: Retest Entry": f"{m_b['win_rate_pct']:.2f}%"},
        {"Performance Metric": "Profit Factor", "Mode A: Immediate Breakdown": _fmt_pf(m_a["profit_factor"]), "Mode B: Retest Entry": _fmt_pf(m_b["profit_factor"])},
        {"Performance Metric": "Avg R-Multiple", "Mode A: Immediate Breakdown": f"{m_a['avg_r_multiple']:+.2f}R", "Mode B: Retest Entry": f"{m_b['avg_r_multiple']:+.2f}R"},
        {"Performance Metric": "Avg MAE (%)", "Mode A: Immediate Breakdown": f"{m_a['avg_mae_pct']:.2f}%", "Mode B: Retest Entry": f"{m_b['avg_mae_pct']:.2f}%"},
        {"Performance Metric": "Avg Hold Days", "Mode A: Immediate Breakdown": f"{m_a['avg_hold_days']:.1f}d", "Mode B: Retest Entry": f"{m_b['avg_hold_days']:.1f}d"},
        {"Performance Metric": "Exit Split (Target / SL / Time)", "Mode A: Immediate Breakdown": m_a["exit_split"], "Mode B: Retest Entry": m_b["exit_split"]},
    ]
    return pd.DataFrame(rows)


def backtest_50ema_short_modes(
    symbol_or_df: Any,
    symbol_name: str = "SYM",
    recency_min: int = DEFAULT_RECENCY_MIN,
    recency_max: int = DEFAULT_RECENCY_MAX,
    min_above_50_days: int = DEFAULT_MIN_ABOVE_50_DAYS,
    max_close_pos: float = DEFAULT_MAX_CLOSE_POS,
    vol_mult: float = DEFAULT_VOL_MULT,
    max_ema50_slope_pct: float = DEFAULT_MAX_EMA50_SLOPE_PCT,
    max_drop_pct: float = DEFAULT_MAX_DROP_PCT,
    retest_window: int = DEFAULT_RETEST_WINDOW,
    retest_ema_tol: float = DEFAULT_RETEST_EMA_TOL,
    retest_after_fresh_only: bool = False,
    max_hold_days: int = DEFAULT_MAX_HOLD_DAYS,
    slippage_pct: float = DEFAULT_SLIPPAGE_PCT,
    t1_mode: str = "auto",
    use_30w_backtest_gate: bool = False,
    bypass_30w_early_dist: bool = True,
    require_30w_slope: bool = False,
) -> Dict[str, Any]:
    """Run zero look-ahead Mode A vs Mode B short backtests across 1 DataFrame or dict/list of DataFrames."""
    if isinstance(symbol_or_df, pd.DataFrame):
        data_map = {symbol_name: symbol_or_df}
    elif isinstance(symbol_or_df, dict):
        data_map = symbol_or_df
    else:
        raise TypeError("symbol_or_df must be a pandas DataFrame or Dict[symbol, DataFrame]")

    mode_a_logs: List[pd.DataFrame] = []
    mode_b_logs: List[pd.DataFrame] = []

    for sym, raw_df in data_map.items():
        clean_sym = str(sym).replace(".NS", "").strip().upper()
        scanned = scan_52w_high_50ema_short(
            raw_df,
            recency_min=recency_min,
            recency_max=recency_max,
            min_above_50_days=min_above_50_days,
            max_close_pos=max_close_pos,
            vol_mult=vol_mult,
            max_ema50_slope_pct=max_ema50_slope_pct,
            max_drop_pct=max_drop_pct,
            retest_window=retest_window,
            retest_ema_tol=retest_ema_tol,
            retest_after_fresh_only=retest_after_fresh_only,
            use_30w_backtest_gate=use_30w_backtest_gate,
            bypass_30w_early_dist=bypass_30w_early_dist,
            require_30w_slope=require_30w_slope,
        )
        if scanned.empty:
            continue
        t_a = _simulate_short_mode_trades(
            scanned,
            signal_col="fresh_50ema_breakdown",
            mode_label="Mode A",
            symbol=clean_sym,
            max_hold_days=max_hold_days,
            slippage_pct=slippage_pct,
            t1_mode=t1_mode,
        )
        t_b = _simulate_short_mode_trades(
            scanned,
            signal_col="retest_50ema_short",
            mode_label="Mode B",
            symbol=clean_sym,
            max_hold_days=max_hold_days,
            slippage_pct=slippage_pct,
            t1_mode=t1_mode,
        )
        if not t_a.empty:
            mode_a_logs.append(t_a)
        if not t_b.empty:
            mode_b_logs.append(t_b)

    mode_a_df = pd.concat(mode_a_logs, ignore_index=True) if mode_a_logs else pd.DataFrame()
    mode_b_df = pd.concat(mode_b_logs, ignore_index=True) if mode_b_logs else pd.DataFrame()
    all_trades = (
        pd.concat([df for df in (mode_a_df, mode_b_df) if not df.empty], ignore_index=True)
        if (not mode_a_df.empty or not mode_b_df.empty)
        else pd.DataFrame()
    )

    return {
        "mode_a_trades": mode_a_df,
        "mode_b_trades": mode_b_df,
        "all_trades": all_trades,
        "mode_a_metrics": summarize_mode_trades(mode_a_df),
        "mode_b_metrics": summarize_mode_trades(mode_b_df),
        "comparison_df": build_comparative_backtest_table(mode_a_df, mode_b_df),
    }


def fetch_or_load_5y_daily_parquet(
    symbols: List[str],
    parquet_dir: Path = DEFAULT_PARQUET_DIR,
    save_parquet: bool = True,
    max_stale_days: int = 2,
) -> Dict[str, pd.DataFrame]:
    """Load 5-year Daily OHLCV from `data/1d/{TICKER}.parquet` or populate from yfinance."""
    clean_syms = [s.strip().upper().replace(".NS", "") for s in symbols if sanitize_symbol(s)]
    if not clean_syms:
        return {}

    data_map: Dict[str, pd.DataFrame] = {}
    missing_or_stale: List[str] = []
    now_date = datetime.date.today()

    if save_parquet:
        parquet_dir.mkdir(parents=True, exist_ok=True)

    for sym in clean_syms:
        pq_path = parquet_dir / f"{sym}.parquet"
        if pq_path.exists():
            try:
                cached = pd.read_parquet(pq_path)
                cached = _ensure_ohlcv(cached)
                if not cached.empty and isinstance(cached.index, pd.DatetimeIndex):
                    last_bar_date = cached.index.max().date()
                    if (now_date - last_bar_date).days <= max_stale_days and len(cached) >= 400:
                        data_map[sym] = cached
                        continue
            except Exception:
                pass
        missing_or_stale.append(sym)

    # Batch-fetch missing symbols sequentially in chunks of 60 to avoid SQLite lock contention
    chunk_size = 60
    for i in range(0, len(missing_or_stale), chunk_size):
        batch = missing_or_stale[i:i + chunk_size]
        yf_tickers = [get_yf_symbol(s) for s in batch]
        try:
            raw = yf.download(yf_tickers, period="5y", interval="1d", group_by="ticker", progress=False, threads=True)
        except Exception:
            try:
                raw = yf.download(yf_tickers, period="5y", interval="1d", group_by="ticker", progress=False, threads=False)
            except Exception:
                raw = pd.DataFrame()

        if raw is None or raw.empty:
            continue

        for sym in batch:
            t = get_yf_symbol(sym)
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if t in raw.columns.levels[0]:
                        sub = raw[t].dropna(how="all")
                    elif "Ticker" in raw.columns.names:
                        sub = raw.xs(t, axis=1, level="Ticker").dropna(how="all")
                    else:
                        sub = raw.dropna(how="all")
                else:
                    sub = raw.dropna(how="all") if len(batch) == 1 else pd.DataFrame()
                sub = _ensure_ohlcv(sub)
                if not sub.empty:
                    data_map[sym] = sub
                    if save_parquet:
                        try:
                            sub.to_parquet(parquet_dir / f"{sym}.parquet")
                        except Exception:
                            pass
            except Exception:
                continue

    return data_map


def evaluate_stage3_snapshot(
    df_daily: Optional[pd.DataFrame],
    recency_min: int = DEFAULT_RECENCY_MIN,
    recency_max: int = DEFAULT_RECENCY_MAX,
    min_above_50_days: int = DEFAULT_MIN_ABOVE_50_DAYS,
    max_close_pos: float = DEFAULT_MAX_CLOSE_POS,
    vol_mult: float = DEFAULT_VOL_MULT,
    max_ema50_slope_pct: float = DEFAULT_MAX_EMA50_SLOPE_PCT,
    max_drop_pct: float = DEFAULT_MAX_DROP_PCT,
    retest_window: int = DEFAULT_RETEST_WINDOW,
    retest_ema_tol: float = DEFAULT_RETEST_EMA_TOL,
    retest_after_fresh_only: bool = False,
    t1_mode: str = "auto",
) -> Dict[str, Any]:
    """Evaluate latest bar for Stage 3 52W High -> 50 EMA Breakdown / Retest short setup."""
    default_res: Dict[str, Any] = {
        "stage3_active": False,
        "stage3_mode_a": False,
        "stage3_mode_b": False,
        "stage3_wait_retest": False,
        "stage3_mode": "NONE",
        "stage3_skip_reason": "NONE",
        "stage3_entry": np.nan,
        "stage3_sl": np.nan,
        "stage3_t1": np.nan,
        "stage3_t2": np.nan,
        "stage3_ema20": np.nan,
        "stage3_ema50": np.nan,
        "stage3_ema100": np.nan,
        "stage3_ema200": np.nan,
        "stage3_days_since_52w": np.nan,
        "stage3_above50_count": 0,
        "stage3_close_pos": np.nan,
        "stage3_vol_ratio": 0.0,
        "stage3_ema50_slope_pct": np.nan,
        "stage3_day_drop_pct": np.nan,
    }
    scanned = scan_52w_high_50ema_short(
        df_daily,
        recency_min=recency_min,
        recency_max=recency_max,
        min_above_50_days=min_above_50_days,
        max_close_pos=max_close_pos,
        vol_mult=vol_mult,
        max_ema50_slope_pct=max_ema50_slope_pct,
        max_drop_pct=max_drop_pct,
        retest_window=retest_window,
        retest_ema_tol=retest_ema_tol,
        retest_after_fresh_only=retest_after_fresh_only,
    )
    if scanned.empty:
        return default_res

    last = scanned.iloc[-1]
    is_a = bool(last["fresh_50ema_breakdown"])
    is_b = bool(last["retest_50ema_short"])
    wait_r = bool(last["mode_a_wait_retest"])
    close_px = float(last["Close"])
    ema20 = float(last["ema_20"])
    ema50 = float(last["ema_50"])
    ema100 = float(last["ema_100"])
    ema200 = float(last["ema_200"])

    mode_str = "MODE_A_IMMEDIATE" if is_a else ("MODE_B_RETEST" if is_b else ("WAIT_RETEST" if wait_r else "NONE"))
    entry_px = round(close_px, 2) if (is_a or is_b) else np.nan
    sl_px = np.nan
    t1_px = np.nan
    t2_px = np.nan

    if is_a or is_b:
        sl_px = float(last["mode_a_sl"]) if is_a else float(last["mode_b_sl"])
        if pd.isna(sl_px) or sl_px <= entry_px:
            sl_px = round(float(last["High"]) * (1.0 + DEFAULT_SL_BUFFER_PCT), 2)
        t1_px, t2_px = _resolve_short_targets(
            entry_px=entry_px,
            sl_px=sl_px,
            ema_100=ema100,
            ema_200=ema200,
            t1_mode=t1_mode,
        )

    vol_sma = float(last["vol_sma_20"]) if pd.notna(last["vol_sma_20"]) else 0.0
    vol_ratio = round(float(last["Volume"]) / vol_sma, 2) if vol_sma > 0 else 0.0

    return {
        "stage3_active": bool(is_a or is_b),
        "stage3_mode_a": is_a,
        "stage3_mode_b": is_b,
        "stage3_wait_retest": wait_r,
        "stage3_mode": mode_str,
        "stage3_skip_reason": str(last.get("guardrail_skip_reason", "NONE")),
        "stage3_entry": entry_px,
        "stage3_sl": sl_px,
        "stage3_t1": t1_px,
        "stage3_t2": t2_px,
        "stage3_ema20": round(ema20, 2) if np.isfinite(ema20) else np.nan,
        "stage3_ema50": round(ema50, 2) if np.isfinite(ema50) else np.nan,
        "stage3_ema100": round(ema100, 2) if np.isfinite(ema100) else np.nan,
        "stage3_ema200": round(ema200, 2) if np.isfinite(ema200) else np.nan,
        "stage3_days_since_52w": int(last["days_since_52w_high"]) if pd.notna(last["days_since_52w_high"]) else np.nan,
        "stage3_above50_count": int(last["above_50_count"]) if pd.notna(last["above_50_count"]) else 0,
        "stage3_close_pos": round(float(last["close_pos"]), 2) if pd.notna(last["close_pos"]) else np.nan,
        "stage3_vol_ratio": vol_ratio,
        "stage3_ema50_slope_pct": round(float(last["ema50_slope_10d"]) * 100.0, 2) if pd.notna(last["ema50_slope_10d"]) else np.nan,
        "stage3_day_drop_pct": round(float(last["day_drop_pct"]) * 100.0, 2) if pd.notna(last["day_drop_pct"]) else np.nan,
    }


def annotate_stage3_confluence_and_risk(
    df_universe: Optional[pd.DataFrame],
    ban_list: Optional[set] = None,
    lot_sizes: Optional[Dict[str, int]] = None,
    trading_days_to_expiry: Optional[int] = None,
    max_risk_inr: float = fno_derivatives_risk_layer.MAX_RISK_INR,
    rollover_days: int = DEFAULT_ROLLOVER_DAYS,
    max_sector_breadth: float = DEFAULT_SECTOR_MAX_BREADTH,
) -> pd.DataFrame:
    """Apply Section 6 Sector Rotation Gate (<40% breadth), Darvas/BBKC confluence bonus, and F&O Risk Layer."""
    if df_universe is None or df_universe.empty:
        return pd.DataFrame() if df_universe is None else df_universe.copy()

    out = df_universe.copy()
    b_set = ban_list if ban_list is not None else fno_derivatives_risk_layer.fetch_nse_ban_list()
    l_map = lot_sizes if lot_sizes is not None else fno_derivatives_risk_layer.fetch_nse_lot_sizes()
    t_days = (
        int(trading_days_to_expiry)
        if trading_days_to_expiry is not None
        else fno_derivatives_risk_layer.compute_trading_days_to_expiry()
    )

    sec_aligned_list: List[bool] = []
    darvas_bear_list: List[bool] = []
    bbkc_bear_list: List[bool] = []
    bonus_pts_list: List[float] = []
    tags_list: List[str] = []
    lots_list: List[int] = []
    contract_list: List[str] = []
    risk_lot_list: List[float] = []
    sizing_list: List[str] = []
    in_ban_list: List[bool] = []

    for _, row in out.iterrows():
        sym = str(row.get("Symbol", "")).replace(".NS", "").strip().upper()
        quad = str(row.get("Sector_Quadrant", "")).strip().lower()
        breadth_val = row.get("Sector_Breadth%", np.nan)
        breadth = float(breadth_val) if pd.notna(breadth_val) else 100.0
        sec_ok = quad in ("weakening", "lagging") and breadth < float(max_sector_breadth)

        darvas_bdn = bool(row.get("Darvas_Any_Breakdown", False)) or str(row.get("Darvas_State_D", "")).upper() in ("BREAKDOWN", "BREAKDOWN_LOW_VOL")
        bbkc_bear = (
            str(row.get("BB_KC_Alert_D", "")).upper() == "BEAR_SQUEEZE_FIRE"
            or (str(row.get("BB_KC_Dot_D", "")).upper() == "GREY" and str(row.get("BB_KC_Mom_Color_D", "")).upper() == "BRIGHT_RED")
        )

        bonus = 0.0
        tags: List[str] = []
        if sec_ok:
            bonus += 15.0
            tags.append(f"Sector:{quad.title()}({breadth:.0f}%)")
        if darvas_bdn:
            bonus += 10.0
            tags.append("Darvas Breakdown")
        if bbkc_bear:
            bonus += 10.0
            tags.append("BB/KC Bear Fire")

        entry_px = row.get("Stage3_Entry", np.nan)
        sl_px = row.get("Stage3_SL", np.nan)
        if pd.notna(entry_px) and pd.notna(sl_px) and float(sl_px) > float(entry_px):
            ep = float(entry_px)
            sp = float(sl_px)
        else:
            ep = 0.0
            sp = 0.0

        lot_sz = int(l_map.get(sym, 250))
        ivp_raw = row.get("IVP", 50.0)
        ivp_val = float(ivp_raw) if pd.notna(ivp_raw) else 50.0
        rk = fno_derivatives_risk_layer.enrich_fno_risk_layer(
            symbol=sym,
            entry_price=ep,
            stop_loss=sp,
            lot_size=lot_sz,
            trading_days_to_expiry=t_days,
            ivp=ivp_val,
            ban_list=b_set,
            max_risk_inr=max_risk_inr,
            rollover_days=int(rollover_days),
        )

        sec_aligned_list.append(sec_ok)
        darvas_bear_list.append(darvas_bdn)
        bbkc_bear_list.append(bbkc_bear)
        bonus_pts_list.append(bonus)
        tags_list.append(" + ".join(tags) if tags else "None")
        lots_list.append(int(rk["recommended_lots"]))
        contract_list.append(str(rk["contract_series"]))
        risk_lot_list.append(float(rk["risk_per_lot_inr"]))
        sizing_list.append(str(rk["sizing_status"]))
        in_ban_list.append(bool(rk["is_in_ban"]))

    out["Stage3_Sector_Aligned"] = sec_aligned_list
    out["Stage3_Conf_Darvas"] = darvas_bear_list
    out["Stage3_Conf_BBKC"] = bbkc_bear_list
    out["Stage3_Confluence_Bonus"] = bonus_pts_list
    out["Stage3_Confluence_Tags"] = tags_list
    out["Stage3_Recommended_Lots"] = lots_list
    out["Stage3_Contract_Series"] = contract_list
    out["Stage3_Risk_Per_Lot_INR"] = risk_lot_list
    out["Stage3_Sizing_Status"] = sizing_list
    out["Stage3_Is_In_Ban"] = in_ban_list
    return out
