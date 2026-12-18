"""
Module: bb_kc_squeeze_momentum_engine.py
Developer Specification: BB/KC Squeeze & Momentum Oscillator Module.

Implements:
  1.1 Bollinger Bands (SMA20 +/- 2.0 * StdDev, ddof=0)
  1.2 Keltner Channels (EMA20 +/- 1.5 * ATR20)
  1.3 Squeeze ON/OFF, Consecutive Squeeze Bar Counter, & Donchian/SMA Linear-Regression Oscillator
  2.0 4 Market States (BULL_WATCH, LONG_FIRE, BEAR_WATCH, SHORT_FIRE), Exit Deceleration
  2.2 Zero-Line Dot Mapping (BLACK #000000, GREY #9ca3af) & 4-Color Histogram
  2.3 Discrete Transition Alert Triggers (BULL_SQUEEZE_FIRE, BEAR_SQUEEZE_FIRE, LONG_FADE_EXIT, SHORT_FADE_EXIT)
  3.0 Head-Fake Protection (require_kc_close, Flat Momentum Rejection) & Screener V2 Confluence Boost
  6.0 Multi-Timeframe (15m / 1H / Daily) Evaluation & Zero Look-Ahead Bar t+1 Backtester
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

# Configurable Parameters (Spec Section 4)
DEFAULT_LENGTH: int = 20
DEFAULT_BB_MULT: float = 2.0
DEFAULT_KC_MULT: float = 1.5
DEFAULT_MIN_SQUEEZE_BARS: int = 3
DEFAULT_REQUIRE_KC_CLOSE: bool = True
DEFAULT_MIN_MOM_PCT: float = 0.0003  # 0.03% of price floor to avoid flat near-zero noise

DOT_HEX_MAP: Dict[str, str] = {
    "BLACK": "#000000",
    "GREY": "#9ca3af",
}

MOM_HEX_MAP: Dict[str, str] = {
    "BRIGHT_GREEN": "#22c55e",
    "DARK_GREEN": "#166534",
    "BRIGHT_RED": "#ef4444",
    "DARK_RED": "#991b1b",
    "NEUTRAL": "#64748b",
}


def _rolling_linreg(series: pd.Series, window: int) -> pd.Series:
    """
    Computes the rolling `window`-period linear regression endpoint value
    matching the Spec Section 5 reference implementation without look-ahead.
    """
    if series is None or len(series) < window or window < 2:
        return pd.Series(np.nan, index=series.index if series is not None else None)

    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    denom = float(((x - x_mean) ** 2).sum())
    if denom <= 0:
        return pd.Series(np.nan, index=series.index)

    def _fit_last(y: np.ndarray) -> float:
        if np.isnan(y).any():
            return np.nan
        y_mean = float(y.mean())
        slope = float(((x - x_mean) * (y - y_mean)).sum() / denom)
        intercept = y_mean - slope * x_mean
        return intercept + slope * (window - 1)

    return series.rolling(window).apply(_fit_last, raw=True)


def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        col_map = {}
        for c in out.columns:
            for lvl in c:
                name = str(lvl).strip().capitalize()
                if name in ("Open", "High", "Low", "Close", "Volume"):
                    col_map[c] = name
                    break
        out.columns = [col_map.get(c, str(c[0])) for c in out.columns]
    out.columns = [
        str(c).capitalize() if str(c).lower() in ("open", "high", "low", "close", "volume") else c
        for c in out.columns
    ]
    return out


def compute_bb_kc_squeeze(
    df: pd.DataFrame,
    length: int = DEFAULT_LENGTH,
    bb_mult: float = DEFAULT_BB_MULT,
    kc_mult: float = DEFAULT_KC_MULT,
    min_squeeze_bars: int = DEFAULT_MIN_SQUEEZE_BARS,
    require_kc_close: bool = DEFAULT_REQUIRE_KC_CLOSE,
    min_mom_threshold: float = 0.0,
    min_mom_pct: float = DEFAULT_MIN_MOM_PCT,
) -> pd.DataFrame:
    """
    Appends Bollinger/Keltner Squeeze states, Zero-Line Momentum Oscillator,
    4-Color Histogram, Zero-Line Dots, Entry Fires, and 2-Bar Exit Warnings.
    """
    out = _standardize_ohlcv(df)
    if out.empty or not all(c in out.columns for c in ("Open", "High", "Low", "Close")):
        return pd.DataFrame()

    for col in ("Open", "High", "Low", "Close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    if out.empty:
        return out

    # 1. Bollinger Bands (ddof=0 per Spec Section 5)
    bb_mid = out["Close"].rolling(length).mean()
    bb_std = out["Close"].rolling(length).std(ddof=0)
    out["BB_Mid"] = bb_mid
    out["BB_Upper"] = bb_mid + (bb_mult * bb_std)
    out["BB_Lower"] = bb_mid - (bb_mult * bb_std)

    # 2. Keltner Channels (EMA midline +/- kc_mult * EMA ATR)
    prev_close = out["Close"].shift(1)
    tr = pd.concat([
        out["High"] - out["Low"],
        (out["High"] - prev_close).abs(),
        (out["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=length, adjust=False).mean()
    out["ATR_20"] = atr
    out["KC_Mid"] = out["Close"].ewm(span=length, adjust=False).mean()
    out["KC_Upper"] = out["KC_Mid"] + (kc_mult * atr)
    out["KC_Lower"] = out["KC_Mid"] - (kc_mult * atr)

    # 3. Squeeze ON / OFF & Consecutive Compressed Bar Count
    sq_on = ((out["BB_Upper"] < out["KC_Upper"]) & (out["BB_Lower"] > out["KC_Lower"])).fillna(False).astype(bool)
    out["squeeze_on"] = sq_on
    grp = (~sq_on).cumsum()
    out["squeeze_bars"] = sq_on.groupby(grp).cumsum().astype(int)
    out["dot_color"] = np.where(sq_on, "BLACK", "GREY")
    out["dot_hex"] = np.where(sq_on, DOT_HEX_MAP["BLACK"], DOT_HEX_MAP["GREY"])

    # 4. Zero-Line Momentum Oscillator: 20-bar linear regression of Delta
    highest_h = out["High"].rolling(length).max()
    lowest_l = out["Low"].rolling(length).min()
    donchian_mid = (highest_h + lowest_l) / 2.0
    delta = out["Close"] - ((donchian_mid + bb_mid) / 2.0)
    mom = _rolling_linreg(delta, length)
    out["mom"] = mom
    mom_prev1 = mom.shift(1)
    mom_prev2 = mom.shift(2)

    # 5. 4-Color Momentum Histogram Mapping
    cond_bg = (mom > 0) & (mom > mom_prev1)
    cond_dg = (mom > 0) & (mom <= mom_prev1)
    cond_br = (mom < 0) & (mom < mom_prev1)
    cond_dr = (mom < 0) & (mom >= mom_prev1)

    out["mom_color"] = np.select(
        [cond_bg, cond_dg, cond_br, cond_dr],
        ["BRIGHT_GREEN", "DARK_GREEN", "BRIGHT_RED", "DARK_RED"],
        default="NEUTRAL",
    )
    out["mom_hex"] = out["mom_color"].map(MOM_HEX_MAP).fillna(MOM_HEX_MAP["NEUTRAL"])

    # 6. Fire Detection (First GREY dot immediately after >= min_squeeze_bars BLACK dots)
    prev_sq_bars = out["squeeze_bars"].shift(1).fillna(0).astype(int)
    fire_bar = (~sq_on) & (prev_sq_bars >= int(min_squeeze_bars))

    # Head-Fake Protection (Section 3)
    kc_bull_ok = (out["Close"] > out["KC_Upper"]) if require_kc_close else pd.Series(True, index=out.index)
    kc_bear_ok = (out["Close"] < out["KC_Lower"]) if require_kc_close else pd.Series(True, index=out.index)

    eff_mom_floor = np.maximum(float(min_mom_threshold), out["Close"] * float(min_mom_pct))
    mom_not_flat = mom.abs() >= eff_mom_floor

    out["long_fire"] = (fire_bar & cond_bg & kc_bull_ok & mom_not_flat).fillna(False)
    out["short_fire"] = (fire_bar & cond_br & kc_bear_ok & mom_not_flat).fillna(False)

    # 7. Exit / Partial Profit Warning (2 consecutive deceleration bars)
    out["long_exit_warn"] = ((mom > 0) & (mom < mom_prev1) & (mom_prev1 < mom_prev2)).fillna(False)
    out["short_exit_warn"] = ((mom < 0) & (mom > mom_prev1) & (mom_prev1 > mom_prev2)).fillna(False)

    # Market States & Discrete Transition Alerts (Section 2 & 2.3)
    out["market_state"] = np.select(
        [
            out["long_fire"],
            out["short_fire"],
            sq_on & cond_bg,
            sq_on & cond_br,
        ],
        ["LONG_FIRE", "SHORT_FIRE", "BULL_WATCH", "BEAR_WATCH"],
        default="NEUTRAL",
    )

    prev_long_warn = out["long_exit_warn"].astype(bool).shift(1, fill_value=False)
    prev_short_warn = out["short_exit_warn"].astype(bool).shift(1, fill_value=False)
    long_fade_transition = (~sq_on) & out["long_exit_warn"].astype(bool) & (~prev_long_warn)
    short_fade_transition = (~sq_on) & out["short_exit_warn"].astype(bool) & (~prev_short_warn)

    out["alert_trigger"] = np.select(
        [
            out["long_fire"],
            out["short_fire"],
            long_fade_transition,
            short_fade_transition,
        ],
        [
            "BULL_SQUEEZE_FIRE",
            "BEAR_SQUEEZE_FIRE",
            "LONG_FADE_EXIT",
            "SHORT_FADE_EXIT",
        ],
        default="NONE",
    )

    # Dynamic Squeeze Window Stop-Loss (KC_Mid or prior squeeze window High/Low)
    roll_win_low = out["Low"].rolling(max(min_squeeze_bars, 3)).min().shift(1)
    roll_win_high = out["High"].rolling(max(min_squeeze_bars, 3)).max().shift(1)
    out["squeeze_sl_long"] = np.where(
        out["KC_Mid"].notna() & roll_win_low.notna(),
        np.minimum(out["KC_Mid"], roll_win_low),
        out["KC_Mid"],
    )
    out["squeeze_sl_short"] = np.where(
        out["KC_Mid"].notna() & roll_win_high.notna(),
        np.maximum(out["KC_Mid"], roll_win_high),
        out["KC_Mid"],
    )

    return out


def extract_latest_snapshot(df_sq: pd.DataFrame) -> Dict[str, Any]:
    """Extracts clean latest-bar summary metrics from a computed BB/KC Squeeze DataFrame."""
    if df_sq is None or df_sq.empty:
        return {
            "squeeze_on": False,
            "dot_color": "GREY",
            "squeeze_bars": 0,
            "mom": np.nan,
            "mom_color": "NEUTRAL",
            "long_fire": False,
            "short_fire": False,
            "long_exit_warn": False,
            "short_exit_warn": False,
            "market_state": "NEUTRAL",
            "alert_trigger": "NONE",
            "kc_mid": np.nan,
            "squeeze_sl": np.nan,
        }

    last = df_sq.iloc[-1]
    is_short_bias = bool(last.get("short_fire", False)) or str(last.get("mom_color", "")) in ("BRIGHT_RED", "DARK_RED")
    sl_px = last.get("squeeze_sl_short" if is_short_bias else "squeeze_sl_long", np.nan)
    return {
        "squeeze_on": bool(last.get("squeeze_on", False)),
        "dot_color": str(last.get("dot_color", "GREY")),
        "squeeze_bars": int(last.get("squeeze_bars", 0)),
        "mom": round(float(last["mom"]), 2) if pd.notna(last.get("mom")) else np.nan,
        "mom_color": str(last.get("mom_color", "NEUTRAL")),
        "long_fire": bool(last.get("long_fire", False)),
        "short_fire": bool(last.get("short_fire", False)),
        "long_exit_warn": bool(last.get("long_exit_warn", False)),
        "short_exit_warn": bool(last.get("short_exit_warn", False)),
        "market_state": str(last.get("market_state", "NEUTRAL")),
        "alert_trigger": str(last.get("alert_trigger", "NONE")),
        "kc_mid": round(float(last["KC_Mid"]), 2) if pd.notna(last.get("KC_Mid")) else np.nan,
        "squeeze_sl": round(float(sl_px), 2) if pd.notna(sl_px) else np.nan,
    }


def _resample_to_1h(df_intra: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df_intra is None or df_intra.empty:
        return pd.DataFrame()
    clean = _standardize_ohlcv(df_intra)
    if clean.empty or not isinstance(clean.index, pd.DatetimeIndex):
        return pd.DataFrame()
    agg_map = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in clean.columns:
        agg_map["Volume"] = "sum"
    return clean.resample("60min").agg(agg_map).dropna(subset=["Close"])


def evaluate_bb_kc_multi_timeframe(
    df_intra: Optional[pd.DataFrame],
    df_daily: Optional[pd.DataFrame],
    ltp: Optional[float] = None,
    fib_0618: Optional[float] = None,
    weekly_cpr_top: Optional[float] = None,
    weekly_cpr_bottom: Optional[float] = None,
    pd_val: Optional[float] = None,
    pd_vah: Optional[float] = None,
    pd_poc: Optional[float] = None,
    confluence_tol_pct: float = 0.0075,
    length: int = DEFAULT_LENGTH,
    bb_mult: float = DEFAULT_BB_MULT,
    kc_mult: float = DEFAULT_KC_MULT,
    min_squeeze_bars: int = DEFAULT_MIN_SQUEEZE_BARS,
    require_kc_close: bool = DEFAULT_REQUIRE_KC_CLOSE,
) -> Dict[str, Any]:
    """
    Runs BB/KC Squeeze & Momentum evaluation across 15m (intraday), 1H (hourly),
    and Daily timeframes, checking Screener V2 level confluence (Spec Section 3).
    """
    sq_intra = compute_bb_kc_squeeze(df_intra, length, bb_mult, kc_mult, min_squeeze_bars, require_kc_close)
    df_1h = _resample_to_1h(df_intra)
    sq_1h = compute_bb_kc_squeeze(df_1h, length, bb_mult, kc_mult, min_squeeze_bars, require_kc_close)
    sq_daily = compute_bb_kc_squeeze(df_daily, length, bb_mult, kc_mult, min_squeeze_bars, require_kc_close)

    snap_i = extract_latest_snapshot(sq_intra)
    snap_h = extract_latest_snapshot(sq_1h)
    snap_d = extract_latest_snapshot(sq_daily)

    px = ltp
    if (px is None or np.isnan(px)) and df_daily is not None and not df_daily.empty:
        px = float(df_daily["Close"].iloc[-1])

    any_squeeze_on = bool(snap_i["squeeze_on"] or snap_h["squeeze_on"] or snap_d["squeeze_on"])
    any_fire = bool(
        snap_i["long_fire"] or snap_i["short_fire"]
        or snap_h["long_fire"] or snap_h["short_fire"]
        or snap_d["long_fire"] or snap_d["short_fire"]
    )

    # Spec Section 3 Screener V2 Confluence: Squeeze_ON/Fire near Fib 0.618, Weekly CPR, or Value Area
    conf_anchors: List[str] = []
    if px is not None and not np.isnan(px) and px > 0 and (any_squeeze_on or any_fire):
        anchor_candidates = [
            ("Fib 0.618", fib_0618),
            ("Weekly CPR Top", weekly_cpr_top),
            ("Weekly CPR Bottom", weekly_cpr_bottom),
            ("PD VAH", pd_vah),
            ("PD VAL", pd_val),
            ("PD POC", pd_poc),
        ]
        for lbl, val in anchor_candidates:
            if val is not None and pd.notna(val) and float(val) > 0:
                if abs(px - float(val)) / float(val) <= confluence_tol_pct:
                    conf_anchors.append(lbl)

    confluence_boost = len(conf_anchors) > 0
    conf_str = " + ".join(conf_anchors) if conf_anchors else "None"

    summary_parts: List[str] = []
    for tf_lbl, sn in (("Daily", snap_d), ("1H", snap_h), ("15m", snap_i)):
        if sn["alert_trigger"] != "NONE":
            summary_parts.append(f"{tf_lbl}:{sn['alert_trigger']}")
        elif sn["squeeze_on"]:
            summary_parts.append(f"{tf_lbl}:SQ_ON({sn['squeeze_bars']})")
    state_summary = " | ".join(summary_parts) if summary_parts else snap_d["market_state"]

    return {
        "bb_kc_state_d": snap_d["market_state"],
        "bb_kc_dot_d": snap_d["dot_color"],
        "bb_kc_squeeze_bars_d": snap_d["squeeze_bars"],
        "bb_kc_mom_d": snap_d["mom"],
        "bb_kc_mom_color_d": snap_d["mom_color"],
        "bb_kc_long_fire_d": snap_d["long_fire"],
        "bb_kc_short_fire_d": snap_d["short_fire"],
        "bb_kc_exit_warn_d": bool(snap_d["long_exit_warn"] or snap_d["short_exit_warn"]),
        "bb_kc_alert_d": snap_d["alert_trigger"],
        "bb_kc_sl_d": snap_d["squeeze_sl"],
        "bb_kc_state_1h": snap_h["market_state"],
        "bb_kc_alert_1h": snap_h["alert_trigger"],
        "bb_kc_state_15m": snap_i["market_state"],
        "bb_kc_alert_15m": snap_i["alert_trigger"],
        "bb_kc_squeeze_on_any": any_squeeze_on,
        "bb_kc_fire_any": any_fire,
        "bb_kc_confluence_boost": confluence_boost,
        "bb_kc_confluence_anchors": conf_str,
        "bb_kc_state_summary": state_summary,
    }


def backtest_bb_kc_squeeze_zero_lookahead(
    df: pd.DataFrame,
    horizon_bars: int = 15,
    length: int = DEFAULT_LENGTH,
    bb_mult: float = DEFAULT_BB_MULT,
    kc_mult: float = DEFAULT_KC_MULT,
    min_squeeze_bars: int = DEFAULT_MIN_SQUEEZE_BARS,
    require_kc_close: bool = DEFAULT_REQUIRE_KC_CLOSE,
) -> Dict[str, Any]:
    """
    Spec Page 6 Zero Look-Ahead Backtest:
    Confirms `long_fire` / `short_fire` at bar `t` Close, enters strictly on bar `t+1` Open,
    and tracks exit at stop-loss (`KC_Mid`), momentum fade warning (`exit_warn`), or `horizon_bars`.
    """
    sq = compute_bb_kc_squeeze(df, length, bb_mult, kc_mult, min_squeeze_bars, require_kc_close)
    if sq.empty or len(sq) < length + min_squeeze_bars + 5:
        empty_metrics = {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "avg_return_pct": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
        }
        return {**empty_metrics, "metrics": empty_metrics, "trades_df": pd.DataFrame()}

    opens = sq["Open"].values.astype(float)
    closes = sq["Close"].values.astype(float)
    highs = sq["High"].values.astype(float)
    lows = sq["Low"].values.astype(float)
    kc_mids = sq["KC_Mid"].values.astype(float)
    long_fires = sq["long_fire"].values.astype(bool)
    short_fires = sq["short_fire"].values.astype(bool)
    long_warns = sq["long_exit_warn"].values.astype(bool)
    short_warns = sq["short_exit_warn"].values.astype(bool)
    dates = sq.index

    trades: List[float] = []
    trade_rows: List[Dict[str, Any]] = []
    n = len(sq)
    next_allowed = 0

    for t in range(length + min_squeeze_bars, n - 2):
        if t < next_allowed:
            continue
        direction = 1 if long_fires[t] else (-1 if short_fires[t] else 0)
        if direction == 0:
            continue

        entry_idx = t + 1
        entry_px = opens[entry_idx]
        if entry_px <= 0:
            continue

        exit_idx = min(entry_idx + horizon_bars, n - 1)
        exit_px = closes[exit_idx]
        exit_reason = "Horizon"

        for f in range(entry_idx, min(entry_idx + horizon_bars, n)):
            stop_px = kc_mids[f - 1] if not np.isnan(kc_mids[f - 1]) else entry_px
            if direction == 1:
                if lows[f] <= stop_px:
                    exit_px = stop_px
                    exit_idx = f
                    exit_reason = "KC_Mid SL"
                    break
                if long_warns[f]:
                    exit_px = closes[f]
                    exit_idx = f
                    exit_reason = "Mom Decel"
                    break
            else:
                if highs[f] >= stop_px:
                    exit_px = stop_px
                    exit_idx = f
                    exit_reason = "KC_Mid SL"
                    break
                if short_warns[f]:
                    exit_px = closes[f]
                    exit_idx = f
                    exit_reason = "Mom Decel"
                    break

        ret_pct = ((exit_px - entry_px) / entry_px * 100.0) * direction
        trades.append(float(ret_pct))
        trade_rows.append({
            "Signal_Bar": str(dates[t])[:19],
            "Entry_Bar": str(dates[entry_idx])[:19],
            "Exit_Bar": str(dates[exit_idx])[:19],
            "Side": "LONG" if direction == 1 else "SHORT",
            "Entry_Open": round(float(entry_px), 2),
            "Exit_Price": round(float(exit_px), 2),
            "Exit_Reason": exit_reason,
            "Return_%": round(float(ret_pct), 2),
        })
        next_allowed = exit_idx + 1

    if not trades:
        empty_metrics = {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "avg_return_pct": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
        }
        return {**empty_metrics, "metrics": empty_metrics, "trades_df": pd.DataFrame()}

    arr = np.array(trades, dtype=float)
    equity = np.cumprod(1.0 + arr / 100.0)
    peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    dd = (equity - peak) / peak * 100.0
    metrics = {
        "total_trades": int(len(arr)),
        "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
        "avg_return_pct": round(float(np.mean(arr)), 2),
        "total_return_pct": round(float((equity[-1] - 1.0) * 100.0), 2),
        "max_drawdown_pct": round(float(np.min(dd)), 2) if len(dd) > 0 else 0.0,
    }
    return {
        **metrics,
        "metrics": metrics,
        "trades_df": pd.DataFrame(trade_rows),
    }
