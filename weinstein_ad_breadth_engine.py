"""
Module: weinstein_ad_breadth_engine.py
Developer Specification: Stan Weinstein Advance-Decline (A/D) & Market Breadth Engine

Stage 0 Weight-of-Evidence Layer:
  1. Cumulative A/D Line: AD_Line[t] = AD_Line[t-1] + (Adv[t] - Dec[t])
  2. Weinstein Momentum Index: SMA_200(Net_AD, min_periods=50) + Zero Crosses (BULL_CROSS / BEAR_CROSS)
  3. Short-Term A/D Thrust Oscillator: EMA_10(Net_AD) - EMA_30(Net_AD)
  4. Bearish Divergence Flag vs Nifty 50: Nifty >= 99.5% of 20D High AND AD_Line < 98% of 20D High
  5. Stage 0 Market Breadth Throttle Upgrade (Healthy Bull / Narrowing & Divergence / Bearish Regime)
  6. Atomic `market_breadth_ad.parquet` persistence via `os.replace()` & 3-Row Market Pulse Plotly chart
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import dual_30w_sma_gatekeeper_engine
import fo_stocks
import parquet_store_engine


_DEFAULT_DATA_DIR: Path = getattr(
    parquet_store_engine,
    "DATA_DIR",
    Path(__file__).resolve().parent / "data",
)
MARKET_BREADTH_AD_PARQUET: Path = getattr(
    parquet_store_engine,
    "MARKET_BREADTH_AD_PARQUET",
    _DEFAULT_DATA_DIR / "market_breadth_ad.parquet",
)


def _normalize_stocks_long_df(all_stocks_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalize input stock daily closes to canonical ['date', 'ticker', 'close']."""
    if all_stocks_df is None or not isinstance(all_stocks_df, pd.DataFrame) or all_stocks_df.empty:
        return pd.DataFrame(columns=["date", "ticker", "close"])

    col_map: Dict[str, str] = {}
    for c in all_stocks_df.columns:
        cl = str(c).strip().lower()
        if cl == "date" and "date" not in col_map.values():
            col_map[c] = "date"
        elif cl in ("ticker", "symbol") and "ticker" not in col_map.values():
            col_map[c] = "ticker"
        elif cl == "close" and "close" not in col_map.values():
            col_map[c] = "close"

    out = all_stocks_df[list(col_map.keys())].rename(columns=col_map).copy()
    for req in ("date", "ticker", "close"):
        if req not in out.columns:
            return pd.DataFrame(columns=["date", "ticker", "close"])

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_localize(None)
    out["date"] = out["date"].dt.normalize()
    out["ticker"] = out["ticker"].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["date", "ticker", "close"])
    out = out[out["close"] > 0]
    out = out.drop_duplicates(subset=["ticker", "date"], keep="last")
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def _normalize_nifty_df(nifty_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalize Nifty 50 daily OHLC DataFrame to include ['date', 'close'] (+ Open/High/Low if present)."""
    if nifty_df is None or not isinstance(nifty_df, pd.DataFrame) or nifty_df.empty:
        return pd.DataFrame(columns=["date", "close"])

    work = nifty_df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        ohlcv_l = {"open", "high", "low", "close", "volume", "adj close"}
        work.columns = [
            next((str(lvl).strip().title() for lvl in c if str(lvl).strip().lower() in ohlcv_l), str(c[0]))
            for c in work.columns
        ]

    if "date" not in {str(c).strip().lower() for c in work.columns}:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": "date"})
        else:
            work = work.reset_index().rename(columns={work.columns[0]: "date"})

    rename_cols: Dict[str, str] = {}
    for c in work.columns:
        cl = str(c).strip().lower()
        if cl in ("date", "datetime", "index") and "date" not in rename_cols.values():
            rename_cols[c] = "date"
        elif cl == "close" and "close" not in rename_cols.values():
            rename_cols[c] = "close"
        elif cl == "open" and "open" not in rename_cols.values():
            rename_cols[c] = "open"
        elif cl == "high" and "high" not in rename_cols.values():
            rename_cols[c] = "high"
        elif cl == "low" and "low" not in rename_cols.values():
            rename_cols[c] = "low"

    out = work[list(rename_cols.keys())].rename(columns=rename_cols).copy()
    if "date" not in out.columns or "close" not in out.columns:
        return pd.DataFrame(columns=["date", "close"])

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_localize(None)
    out["date"] = out["date"].dt.normalize()
    for num_c in ("open", "high", "low", "close"):
        if num_c in out.columns:
            out[num_c] = pd.to_numeric(out[num_c], errors="coerce")
    out = out.dropna(subset=["date", "close"])
    out = out[out["close"] > 0].drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def compute_weinstein_ad_metrics(
    all_stocks_df: pd.DataFrame,
    nifty_df: pd.DataFrame,
    lookback_div_days: int = 20,
) -> pd.DataFrame:
    """
    Computes Cumulative A/D Line, 200-Day Weinstein Momentum Index,
    10/30 A/D Oscillator, and Nifty 50 Bearish Divergence from local F&O closes.
    all_stocks_df columns: ['date', 'ticker', 'close']
    """
    df = _normalize_stocks_long_df(all_stocks_df)
    if df.empty:
        return pd.DataFrame(columns=[
            "date", "advances", "declines", "net_ad", "ad_line",
            "weinstein_mom_idx", "mom_zero_cross", "ad_osc_10_30",
            "nifty_close", "bearish_ad_divergence",
        ])

    df["prev_close"] = df.groupby("ticker")["close"].shift(1)
    # First day of each ticker has NaN prev_close -> neither adv nor dec
    has_prev = df["prev_close"].notna()
    df["is_adv"] = ((df["close"] > df["prev_close"]) & has_prev).astype(int)
    df["is_dec"] = ((df["close"] < df["prev_close"]) & has_prev).astype(int)
    df["has_obs"] = has_prev.astype(int)

    # 52W (250D, min_periods=50) New Highs / New Lows for NH-NL Breadth & Divergence (Spec Sec 7)
    roll_hi = df.groupby("ticker")["close"].transform(lambda s: s.rolling(250, min_periods=50).max().shift(1))
    roll_lo = df.groupby("ticker")["close"].transform(lambda s: s.rolling(250, min_periods=50).min().shift(1))
    df["is_nh"] = ((df["close"] >= roll_hi) & roll_hi.notna()).astype(int)
    df["is_nl"] = ((df["close"] <= roll_lo) & roll_lo.notna()).astype(int)

    daily = df.groupby("date", as_index=False).agg(
        advances=("is_adv", "sum"),
        declines=("is_dec", "sum"),
        new_highs=("is_nh", "sum"),
        new_lows=("is_nl", "sum"),
        obs_count=("has_obs", "sum"),
    ).sort_values("date").reset_index(drop=True)

    # Drop the very first bootstrap date if zero tickers had a previous session
    daily = daily[daily["obs_count"] > 0].drop(columns=["obs_count"]).reset_index(drop=True)
    if daily.empty:
        return pd.DataFrame(columns=[
            "date", "advances", "declines", "net_ad", "ad_line",
            "weinstein_mom_idx", "mom_zero_cross", "ad_osc_10_30",
            "new_highs", "new_lows", "net_nh_nl", "nh_nl_divergence",
            "nifty_close", "bearish_ad_divergence",
        ])

    daily["net_ad"] = daily["advances"] - daily["declines"]
    daily["net_nh_nl"] = daily["new_highs"] - daily["new_lows"]

    # 1. Cumulative A/D Line
    daily["ad_line"] = daily["net_ad"].cumsum()

    # 2. Stan Weinstein Momentum Index (200-Day SMA of Net A/D, min_periods=50)
    daily["weinstein_mom_idx"] = daily["net_ad"].rolling(window=200, min_periods=50).mean()

    sign = np.sign(daily["weinstein_mom_idx"].fillna(0.0))
    daily["mom_zero_cross"] = np.where(
        (sign > 0) & (sign.shift(1) <= 0) & daily["weinstein_mom_idx"].notna(),
        "BULL_CROSS",
        np.where(
            (sign < 0) & (sign.shift(1) >= 0) & daily["weinstein_mom_idx"].notna(),
            "BEAR_CROSS",
            "NONE",
        ),
    )

    # 3. Short-Term A/D Thrust Oscillator (10 EMA - 30 EMA of Net A/D)
    daily["ad_osc_10_30"] = (
        daily["net_ad"].ewm(span=10, adjust=False).mean()
        - daily["net_ad"].ewm(span=30, adjust=False).mean()
    )

    # 4. Bearish Divergence vs Nifty 50: Nifty >= 99.5% of 20D High AND AD_Line < 98% of 20D High
    nifty_norm = _normalize_nifty_df(nifty_df)
    if not nifty_norm.empty:
        nifty_cols = {"close": "nifty_close"}
        for opt_c in ("open", "high", "low"):
            if opt_c in nifty_norm.columns:
                nifty_cols[opt_c] = f"nifty_{opt_c}"
        merged = daily.merge(
            nifty_norm[list(["date"] + list(nifty_cols.keys()))].rename(columns=nifty_cols),
            on="date",
            how="left",
        )
        merged["nifty_close"] = merged["nifty_close"].ffill()
        for opt_c in ("nifty_open", "nifty_high", "nifty_low"):
            if opt_c in merged.columns:
                merged[opt_c] = merged[opt_c].ffill().fillna(merged["nifty_close"])
    else:
        merged = daily.copy()
        merged["nifty_close"] = np.nan

    lb = max(5, int(lookback_div_days))
    nifty_rolling_high = merged["nifty_close"].rolling(lb, min_periods=min(lb, 5)).max()
    # Use rolling peak-adjusted distance for AD line (supports negative cumulative values cleanly via range span or peak)
    ad_rolling_high = merged["ad_line"].rolling(lb, min_periods=min(lb, 5)).max()
    ad_rolling_low = merged["ad_line"].rolling(lb, min_periods=min(lb, 5)).min()
    # Standard multiplicative check when AD high > 0, and range-relative drop when AD line sits <= 0
    ad_range = (ad_rolling_high - ad_rolling_low).clip(lower=1.0)
    ad_below_98_pos = merged["ad_line"] < (0.98 * ad_rolling_high)
    ad_below_98_neg = (ad_rolling_high - merged["ad_line"]) > (0.02 * np.maximum(np.abs(ad_rolling_high), ad_range))
    ad_lagging = np.where(ad_rolling_high > 0, ad_below_98_pos, ad_below_98_neg)

    merged["bearish_ad_divergence"] = (
        nifty_rolling_high.notna()
        & (merged["nifty_close"] >= (0.995 * nifty_rolling_high))
        & ad_lagging
    ).astype(bool)

    nhnl_5d = merged["net_nh_nl"].rolling(5, min_periods=1).mean()
    nhnl_has_activity = (merged["new_highs"] + merged["new_lows"]).rolling(5, min_periods=1).sum() > 0
    merged["nh_nl_divergence"] = (
        nifty_rolling_high.notna()
        & nhnl_has_activity
        & (merged["nifty_close"] >= (0.995 * nifty_rolling_high))
        & ((merged["net_nh_nl"] < 0) | (nhnl_5d < 0))
    ).astype(bool)

    if not nifty_norm.empty:
        n_struct = compute_nifty_structure_matrix(nifty_norm)
        merged["nifty_monthly_vah"] = n_struct.get("nifty_monthly_vah", np.nan)
        merged["nifty_monthly_val"] = n_struct.get("nifty_monthly_val", np.nan)
        merged["nifty_monthly_poc"] = n_struct.get("nifty_monthly_poc", np.nan)
        merged["nifty_structure_state"] = n_struct.get("nifty_structure_state", "NEUTRAL")
        merged["nifty_structure_label"] = n_struct.get("nifty_structure_label", "Neutral Structure")

    return merged.reset_index(drop=True)


def _compute_value_area_bins(df_period: pd.DataFrame, bins: int = 24) -> Tuple[float, float, float]:
    """Compute Money Zone VAH, VAL, POC on daily slice (falls back to equal TPO weight when index volume == 0)."""
    if df_period is None or df_period.empty:
        return np.nan, np.nan, np.nan
    closes = pd.to_numeric(df_period.get("close"), errors="coerce")
    highs = pd.to_numeric(df_period.get("high", closes), errors="coerce").fillna(closes)
    lows = pd.to_numeric(df_period.get("low", closes), errors="coerce").fillna(closes)
    vols = pd.to_numeric(df_period.get("volume", pd.Series(1.0, index=df_period.index)), errors="coerce").fillna(0.0)
    if float(vols.sum()) <= 0.0:
        vols = pd.Series(1.0, index=df_period.index)

    valid = closes.notna() & highs.notna() & lows.notna()
    if not valid.any():
        return np.nan, np.nan, np.nan
    lo_px = float(lows[valid].min())
    hi_px = float(highs[valid].max())
    if hi_px <= lo_px:
        val_px = round(float(closes[valid].iloc[-1]), 2)
        return val_px, val_px, val_px

    typ_px = (highs[valid] + lows[valid] + closes[valid]) / 3.0
    hist, edges = np.histogram(typ_px.values, bins=bins, range=(lo_px, hi_px), weights=vols[valid].values)
    if float(hist.sum()) <= 0.0:
        val_px = round(float(closes[valid].iloc[-1]), 2)
        return val_px, val_px, val_px

    poc_idx = int(np.argmax(hist))
    poc_px = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)
    target_w = 0.70 * float(hist.sum())
    cum_w = float(hist[poc_idx])
    l_i, r_i = poc_idx, poc_idx
    while cum_w < target_w and (l_i > 0 or r_i < len(hist) - 1):
        lw = float(hist[l_i - 1]) if l_i > 0 else -1.0
        rw = float(hist[r_i + 1]) if r_i < len(hist) - 1 else -1.0
        if rw >= lw and r_i < len(hist) - 1:
            r_i += 1
            cum_w += rw
        elif l_i > 0:
            l_i -= 1
            cum_w += lw
        else:
            break
    return round(float(edges[r_i + 1]), 2), round(float(edges[l_i]), 2), round(poc_px, 2)


def compute_nifty_structure_matrix(nifty_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Spec Sec 7 & 7.1: Compute Nifty 50 Monthly VAH/VAL/POC & 0.50-0.618 / 1.272-1.618 Fib state."""
    default: Dict[str, Any] = {
        "nifty_close": np.nan,
        "nifty_monthly_vah": np.nan,
        "nifty_monthly_val": np.nan,
        "nifty_monthly_poc": np.nan,
        "nifty_fib_0500": np.nan,
        "nifty_fib_0618": np.nan,
        "nifty_fib_1272": np.nan,
        "nifty_fib_1618": np.nan,
        "nifty_failed_above_vah": False,
        "nifty_below_monthly_val": False,
        "nifty_below_monthly_poc": False,
        "nifty_at_fib_ext_wall": False,
        "nifty_in_gp_val_zone": False,
        "nifty_structure_state": "NEUTRAL",
        "nifty_structure_label": "Neutral Structure",
    }
    norm = _normalize_nifty_df(nifty_df)
    if norm.empty or len(norm) < 10:
        return default

    work = norm.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    if work.empty:
        return default

    n_close = float(work["close"].iloc[-1])
    periods = work["date"].dt.to_period("M")
    curr_m = periods.iloc[-1]
    prev_ms = sorted({p for p in periods if p < curr_m})
    m_slice = work[periods == prev_ms[-1]] if prev_ms else work.tail(min(21, len(work)))
    mvah, mval, mpoc = _compute_value_area_bins(m_slice)

    lb60 = work.tail(min(60, len(work)))
    hi60 = float(lb60["high"].max()) if "high" in lb60.columns else float(lb60["close"].max())
    lo60 = float(lb60["low"].min()) if "low" in lb60.columns else float(lb60["close"].min())
    rng60 = max(0.0, hi60 - lo60)
    fib_0500 = round(hi60 - 0.500 * rng60, 2) if rng60 > 0 else np.nan
    fib_0618 = round(hi60 - 0.618 * rng60, 2) if rng60 > 0 else np.nan
    fib_1272 = round(lo60 + 1.272 * rng60, 2) if rng60 > 0 else np.nan
    fib_1618 = round(lo60 + 1.618 * rng60, 2) if rng60 > 0 else np.nan

    recent10 = work.tail(min(10, len(work)))
    r_highs = recent10["high"] if "high" in recent10.columns else recent10["close"]
    failed_above_vah = bool(
        pd.notna(mvah)
        and int(((r_highs > float(mvah)) & (recent10["close"] < float(mvah))).sum()) >= 2
    )
    below_val = bool(pd.notna(mval) and n_close < float(mval))
    below_poc = bool(pd.notna(mpoc) and n_close < float(mpoc))
    at_fib_wall = bool(pd.notna(fib_1272) and rng60 > 0 and n_close >= float(fib_1272) * 0.992)
    in_gp_val = bool(
        pd.notna(fib_0618) and pd.notna(fib_0500) and pd.notna(mval)
        and (float(fib_0618) * 0.99 <= n_close <= float(fib_0500) * 1.01)
        and (n_close >= float(mval) * 0.995)
    )
    holding_vah = bool(pd.notna(mvah) and n_close >= float(mvah) and not failed_above_vah and not at_fib_wall)

    if below_val:
        st_code, st_lbl = "BELOW_VAL", "Below Monthly VAL"
    elif failed_above_vah or (at_fib_wall and pd.notna(mvah) and n_close <= float(mvah) * 1.01):
        st_code, st_lbl = "VAH_FIB_REJECT", "Rejected at VAH / 1.618 Fib"
    elif in_gp_val:
        st_code, st_lbl = "GP_VAL_PULLBACK", "0.50-0.618 GP + Monthly VAL Dip"
    elif holding_vah:
        st_code, st_lbl = "HOLDING_VAH", "Holding Monthly VAH (Open Air)"
    elif at_fib_wall:
        st_code, st_lbl = "VAH_FIB_REJECT", "Tagging 1.272/1.618 Fib Wall"
    else:
        st_code, st_lbl = "NEUTRAL", "Inside Monthly Value"

    return {
        "nifty_close": round(n_close, 2),
        "nifty_monthly_vah": mvah,
        "nifty_monthly_val": mval,
        "nifty_monthly_poc": mpoc,
        "nifty_fib_0500": fib_0500,
        "nifty_fib_0618": fib_0618,
        "nifty_fib_1272": fib_1272,
        "nifty_fib_1618": fib_1618,
        "nifty_failed_above_vah": failed_above_vah,
        "nifty_below_monthly_val": below_val,
        "nifty_below_monthly_poc": below_poc,
        "nifty_at_fib_ext_wall": at_fib_wall,
        "nifty_in_gp_val_zone": in_gp_val,
        "nifty_structure_state": st_code,
        "nifty_structure_label": st_lbl,
    }


def compute_weight_of_evidence_scorecard(
    breadth_pct: float,
    ad_summary: Optional[Dict[str, Any]],
    nifty_struct: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Spec Sec 7.1: Pair 0-4 Weight of Evidence score with Nifty 50 Money Zone & Fib state."""
    ad = dict(ad_summary or {})
    ns = dict(nifty_struct or {})
    b_pct = float(breadth_pct) if pd.notna(breadth_pct) else 50.0
    mom_val = pd.to_numeric(ad.get("weinstein_mom_idx", np.nan), errors="coerce")
    has_div = bool(ad.get("bearish_ad_divergence", False) or ad.get("nh_nl_divergence", False))
    n_state = str(ns.get("nifty_structure_state") or ad.get("nifty_structure_state") or "NEUTRAL").upper()
    n_label = str(ns.get("nifty_structure_label") or ad.get("nifty_structure_label") or "Inside Monthly Value")

    c_breadth = bool(b_pct >= 50.0)
    c_ad_mom = bool(pd.notna(mom_val) and float(mom_val) > 0.0)
    c_no_div = not has_div
    c_nifty = n_state not in ("BELOW_VAL", "VAH_FIB_REJECT")

    score = int(c_breadth) + int(c_ad_mom) + int(c_no_div) + int(c_nifty)

    if score >= 3 and n_state != "BELOW_VAL":
        tier = "BULL_CONFIRMED"
        sizing_cap = 1.0
        min_long = 70
        s3_auto = bool(has_div)
        pri_shorts = False
        if n_state == "GP_VAL_PULLBACK":
            action_txt = "Prioritize L2_GOLDEN_VAH_RETEST dip entries in leading sectors"
            preferred_pb = "L2_GOLDEN_VAH_RETEST"
        else:
            action_txt = "Full position sizing on L1, L2, and L3 long playbooks"
            preferred_pb = "L1_L2_L3_FULL"
    elif score == 2 and not (n_state == "BELOW_VAL" and pd.notna(mom_val) and float(mom_val) < 0.0):
        tier = "NEUTRAL_MIXED"
        sizing_cap = 0.50
        min_long = 80 if (pd.notna(mom_val) and float(mom_val) < 0.0) else 75
        s3_auto = bool(has_div or n_state == "VAH_FIB_REJECT")
        pri_shorts = bool(pd.notna(mom_val) and float(mom_val) < 0.0)
        action_txt = "Cap at 50% pilot size; auto-enable S3_CLIMAX_50EMA_BREAK override"
        preferred_pb = "PILOT_50_S3_OVERRIDE"
    else:
        tier = "BEAR_CONFIRMED"
        sizing_cap = 0.50
        min_long = 85
        s3_auto = bool(has_div)
        pri_shorts = True
        action_txt = "Prioritize S1 / S2 shorts; raise Long Min Score to 85+"
        preferred_pb = "S1_S2_SHORTS_PRIMARY"

    return {
        "woe_score": score,
        "woe_tier": tier,
        "woe_label": f"{score}/4 ({tier})",
        "woe_sizing_cap": sizing_cap,
        "woe_long_min_score": min_long,
        "woe_auto_s3_override": s3_auto,
        "woe_prioritize_shorts": pri_shorts,
        "woe_action": action_txt,
        "woe_preferred_playbook": preferred_pb,
        "nifty_structure_state": n_state,
        "nifty_structure_label": n_label,
        "woe_components": {
            "breadth_ge_50": c_breadth,
            "ad_mom_gt_0": c_ad_mom,
            "no_divergence": c_no_div,
            "nifty_structure_ok": c_nifty,
        },
    }


def extract_ad_breadth_summary(ad_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Summarize latest Stan Weinstein A/D state & Spec Section 3/7/7.1 Market Breadth Throttle regime."""
    default: Dict[str, Any] = {
        "ad_available": False,
        "ad_latest_date": "",
        "advances": 0,
        "declines": 0,
        "net_ad": 0,
        "ad_line": 0.0,
        "weinstein_mom_idx": np.nan,
        "mom_zero_cross": "NONE",
        "ad_osc_10_30": np.nan,
        "new_highs": 0,
        "new_lows": 0,
        "net_nh_nl": 0,
        "nh_nl_divergence": False,
        "bearish_ad_divergence": False,
        "ad_regime": "UNAVAILABLE",
        "auto_enable_s3_override": False,
        "raise_long_min_80": False,
        "prioritize_shorts": False,
        "nifty_monthly_vah": np.nan,
        "nifty_monthly_val": np.nan,
        "nifty_monthly_poc": np.nan,
        "nifty_structure_state": "NEUTRAL",
        "nifty_structure_label": "Neutral Structure",
    }
    if ad_df is None or not isinstance(ad_df, pd.DataFrame) or ad_df.empty:
        return default

    work = ad_df.sort_values("date").reset_index(drop=True) if "date" in ad_df.columns else ad_df.reset_index(drop=True)
    last = work.iloc[-1]
    mom_raw = pd.to_numeric(last.get("weinstein_mom_idx", np.nan), errors="coerce")
    mom_val = round(float(mom_raw), 2) if pd.notna(mom_raw) and np.isfinite(float(mom_raw)) else np.nan
    osc_raw = pd.to_numeric(last.get("ad_osc_10_30", np.nan), errors="coerce")
    osc_val = round(float(osc_raw), 2) if pd.notna(osc_raw) and np.isfinite(float(osc_raw)) else np.nan
    div_flag = bool(last.get("bearish_ad_divergence", False))
    nh_nl_div = bool(last.get("nh_nl_divergence", False))

    is_bear = pd.notna(mom_val) and mom_val < 0.0
    if is_bear and div_flag:
        ad_regime = "Bearish Regime + Divergence"
    elif is_bear:
        ad_regime = "Bearish Regime"
    elif div_flag or nh_nl_div:
        ad_regime = "Narrowing / Divergence"
    elif pd.notna(mom_val) and mom_val > 0.0:
        ad_regime = "Healthy Bull"
    else:
        ad_regime = "Neutral"

    dt_val = last.get("date", "")
    dt_str = str(pd.Timestamp(dt_val).date()) if pd.notna(dt_val) and str(dt_val) != "" else ""

    def _safe_f(col_k: str) -> float:
        rv = pd.to_numeric(last.get(col_k, np.nan), errors="coerce")
        return round(float(rv), 2) if pd.notna(rv) and np.isfinite(float(rv)) else np.nan

    return {
        "ad_available": True,
        "ad_latest_date": dt_str,
        "advances": int(last.get("advances", 0) or 0),
        "declines": int(last.get("declines", 0) or 0),
        "net_ad": int(last.get("net_ad", 0) or 0),
        "ad_line": round(float(last.get("ad_line", 0.0) or 0.0), 1),
        "weinstein_mom_idx": mom_val,
        "mom_zero_cross": str(last.get("mom_zero_cross", "NONE") or "NONE"),
        "ad_osc_10_30": osc_val,
        "new_highs": int(last.get("new_highs", 0) or 0),
        "new_lows": int(last.get("new_lows", 0) or 0),
        "net_nh_nl": int(last.get("net_nh_nl", 0) or 0),
        "nh_nl_divergence": nh_nl_div,
        "bearish_ad_divergence": div_flag,
        "ad_regime": ad_regime,
        "auto_enable_s3_override": bool(div_flag),
        "raise_long_min_80": bool(is_bear),
        "prioritize_shorts": bool(is_bear),
        "nifty_monthly_vah": _safe_f("nifty_monthly_vah"),
        "nifty_monthly_val": _safe_f("nifty_monthly_val"),
        "nifty_monthly_poc": _safe_f("nifty_monthly_poc"),
        "nifty_structure_state": str(last.get("nifty_structure_state", "NEUTRAL") or "NEUTRAL"),
        "nifty_structure_label": str(last.get("nifty_structure_label", "Neutral Structure") or "Neutral Structure"),
    }


def merge_ad_breadth_into_market_breadth(
    market_breadth: Optional[Dict[str, Any]],
    ad_summary: Optional[Dict[str, Any]],
    nifty_struct: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Upgrade Stage 0 `market_breadth` dict cleanly with Sec 3 & 7/7.1 Weinstein A/D + WoE rules."""
    merged = dict(market_breadth or {})
    ad_info = dict(ad_summary or {})
    if not ad_info.get("ad_available"):
        return merged

    b_pct = float(merged.get("fno_breadth_pct", 50.0) or 50.0)
    woe = compute_weight_of_evidence_scorecard(b_pct, ad_info, nifty_struct=nifty_struct)

    merged.update({
        "ad_available": True,
        "ad_latest_date": ad_info.get("ad_latest_date", ""),
        "weinstein_mom_idx": ad_info.get("weinstein_mom_idx", np.nan),
        "mom_zero_cross": ad_info.get("mom_zero_cross", "NONE"),
        "ad_osc_10_30": ad_info.get("ad_osc_10_30", np.nan),
        "new_highs": int(ad_info.get("new_highs", 0) or 0),
        "new_lows": int(ad_info.get("new_lows", 0) or 0),
        "net_nh_nl": int(ad_info.get("net_nh_nl", 0) or 0),
        "nh_nl_divergence": bool(ad_info.get("nh_nl_divergence", False)),
        "bearish_ad_divergence": bool(ad_info.get("bearish_ad_divergence", False)),
        "ad_regime": ad_info.get("ad_regime", "Neutral"),
        "auto_enable_s3_override": bool(ad_info.get("auto_enable_s3_override", False) or woe.get("woe_auto_s3_override", False)),
        "prioritize_shorts": bool(ad_info.get("prioritize_shorts", False) or woe.get("woe_prioritize_shorts", False)),
        "nifty_monthly_vah": (nifty_struct or {}).get("nifty_monthly_vah", ad_info.get("nifty_monthly_vah", np.nan)),
        "nifty_monthly_val": (nifty_struct or {}).get("nifty_monthly_val", ad_info.get("nifty_monthly_val", np.nan)),
        "nifty_monthly_poc": (nifty_struct or {}).get("nifty_monthly_poc", ad_info.get("nifty_monthly_poc", np.nan)),
        "nifty_structure_state": woe["nifty_structure_state"],
        "nifty_structure_label": woe["nifty_structure_label"],
        "woe_score": woe["woe_score"],
        "woe_tier": woe["woe_tier"],
        "woe_label": woe["woe_label"],
        "woe_sizing_cap": woe["woe_sizing_cap"],
        "woe_long_min_score": woe["woe_long_min_score"],
        "woe_action": woe["woe_action"],
        "woe_preferred_playbook": woe["woe_preferred_playbook"],
        "woe_components": woe["woe_components"],
    })
    prev_min = float(merged.get("min_long_confluence_score", 0.0) or 0.0)
    if woe["woe_tier"] == "BEAR_CONFIRMED":
        merged["min_long_confluence_score"] = max(prev_min, 85.0)
    elif ad_info.get("raise_long_min_80"):
        merged["min_long_confluence_score"] = max(prev_min, 80.0)
    if ad_info.get("raise_long_min_80") and b_pct >= 35.0:
        merged["breadth_regime"] = "BEARISH_AD_MOMENTUM"
    return merged


def _build_stocks_long_from_sources(
    constituents: Iterable[str],
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    daily_parquet_path: Path | str = parquet_store_engine.DAILY_MULTI_PARQUET,
) -> pd.DataFrame:
    """Collect active NSE F&O daily closes strictly for `constituents` from memory or Parquet."""
    allowed = {
        str(s or "").replace(".NS", "").strip().upper()
        for s in (constituents or fo_stocks.get_fo_universe())
        if str(s or "").strip()
    }
    if not allowed:
        return pd.DataFrame(columns=["date", "ticker", "close"])

    frames: List[pd.DataFrame] = []
    seen_tickers: set[str] = set()
    if isinstance(daily_cache, dict) and daily_cache:
        for raw_sym, df_d in daily_cache.items():
            sym_u = str(raw_sym or "").replace(".NS", "").strip().upper()
            if sym_u not in allowed or not isinstance(df_d, pd.DataFrame) or df_d.empty or "Close" not in df_d.columns:
                continue
            closes = pd.to_numeric(df_d["Close"], errors="coerce").dropna()
            if closes.empty:
                continue
            idx = pd.to_datetime(closes.index, errors="coerce")
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            frames.append(pd.DataFrame({"date": idx.normalize(), "ticker": sym_u, "close": closes.values}))
            seen_tickers.add(sym_u)

    missing_syms = allowed - seen_tickers
    pq_path = Path(daily_parquet_path)
    if missing_syms and pq_path.exists():
        try:
            if parquet_store_engine.HAS_POLARS and parquet_store_engine.pl is not None:
                pdf = (
                    parquet_store_engine.pl.scan_parquet(str(pq_path))
                    .filter(parquet_store_engine.pl.col("ticker").is_in(list(missing_syms)))
                    .select(["date", "ticker", "Close"])
                    .collect()
                    .to_pandas()
                )
            else:
                pdf = pd.read_parquet(pq_path, columns=["date", "ticker", "Close"])
                pdf = pdf[pdf["ticker"].astype(str).str.upper().isin(missing_syms)]
            if not pdf.empty:
                frames.append(pdf.rename(columns={"Close": "close"}))
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "close"])
    return _normalize_stocks_long_df(pd.concat(frames, ignore_index=True))


def fetch_nifty50_daily(period: str = "2y") -> pd.DataFrame:
    """Fetch Nifty 50 (^NSEI) daily OHLC series for A/D Divergence and 30W Ribbon."""
    try:
        import yfinance as yf
        raw = yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, progress=False)
        return _normalize_nifty_df(raw)
    except Exception:
        return pd.DataFrame(columns=["date", "close"])


def build_and_save_market_breadth_ad(
    universe_symbols: Optional[Iterable[str]] = None,
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    nifty_df: Optional[pd.DataFrame] = None,
    daily_parquet_path: Path | str = parquet_store_engine.DAILY_MULTI_PARQUET,
    output_path: Path | str = MARKET_BREADTH_AD_PARQUET,
    lookback_div_days: int = 20,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute F&O-only Weinstein A/D breadth and atomically persist `market_breadth_ad.parquet`."""
    active_fo = list(universe_symbols) if universe_symbols is not None else fo_stocks.get_fo_universe()
    stocks_long = _build_stocks_long_from_sources(
        constituents=active_fo,
        daily_cache=daily_cache,
        daily_parquet_path=daily_parquet_path,
    )
    if stocks_long.empty:
        return pd.DataFrame(), extract_ad_breadth_summary(None)

    n_df = _normalize_nifty_df(nifty_df) if (nifty_df is not None and not nifty_df.empty) else fetch_nifty50_daily(period="2y")
    ad_df = compute_weinstein_ad_metrics(stocks_long, n_df, lookback_div_days=lookback_div_days)
    if not ad_df.empty:
        parquet_store_engine.atomic_write_parquet(ad_df, output_path)
    return ad_df, extract_ad_breadth_summary(ad_df)


def load_market_breadth_ad(parquet_path: Path | str = MARKET_BREADTH_AD_PARQUET) -> pd.DataFrame:
    """Fast read (<10 ms) of precomputed `market_breadth_ad.parquet`."""
    p = Path(parquet_path)
    if not p.exists():
        return pd.DataFrame()
    try:
        if parquet_store_engine.HAS_POLARS and parquet_store_engine.pl is not None:
            df = parquet_store_engine.pl.read_parquet(str(p)).to_pandas()
        else:
            df = pd.read_parquet(p)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def _fetch_fo_universe_closes_fallback(
    constituents: Iterable[str],
    period: str = "18mo",
) -> pd.DataFrame:
    """Download F&O closes directly via yfinance when both local A/D and daily Parquet caches are absent (e.g. cold Cloud boot)."""
    syms = [
        str(s or "").replace(".NS", "").strip().upper()
        for s in (constituents or fo_stocks.get_fo_universe())
        if str(s or "").strip()
    ]
    if not syms:
        return pd.DataFrame(columns=["date", "ticker", "close"])
    try:
        import yfinance as yf
    except Exception:
        return pd.DataFrame(columns=["date", "ticker", "close"])

    frames: List[pd.DataFrame] = []
    chunk_size = 75
    for idx in range(0, len(syms), chunk_size):
        batch = syms[idx : idx + chunk_size]
        yf_batch = [f"{s}.NS" for s in batch]
        try:
            raw = yf.download(
                yf_batch,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                lvl1 = set(raw.columns.get_level_values(1))
                for s in batch:
                    yf_s = f"{s}.NS"
                    sub_close = None
                    if yf_s in lvl0 and "Close" in raw[yf_s]:
                        sub_close = raw[yf_s]["Close"]
                    elif "Close" in lvl0 and yf_s in lvl1:
                        sub_close = raw["Close"][yf_s]
                    if sub_close is not None:
                        c = pd.to_numeric(sub_close, errors="coerce").dropna()
                        if not c.empty:
                            d_idx = pd.to_datetime(c.index, errors="coerce")
                            if getattr(d_idx, "tz", None) is not None:
                                d_idx = d_idx.tz_localize(None)
                            frames.append(pd.DataFrame({"date": d_idx.normalize(), "ticker": s, "close": c.values}))
            elif len(batch) == 1 and "Close" in raw.columns:
                c = pd.to_numeric(raw["Close"], errors="coerce").dropna()
                if not c.empty:
                    d_idx = pd.to_datetime(c.index, errors="coerce")
                    if getattr(d_idx, "tz", None) is not None:
                        d_idx = d_idx.tz_localize(None)
                    frames.append(pd.DataFrame({"date": d_idx.normalize(), "ticker": batch[0], "close": c.values}))
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "close"])
    return _normalize_stocks_long_df(pd.concat(frames, ignore_index=True))


def load_or_compute_market_breadth_ad(
    universe_symbols: Optional[Iterable[str]] = None,
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    nifty_df: Optional[pd.DataFrame] = None,
    parquet_path: Path | str = MARKET_BREADTH_AD_PARQUET,
    daily_parquet_path: Path | str = parquet_store_engine.DAILY_MULTI_PARQUET,
    allow_yfinance_fallback: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Read `market_breadth_ad.parquet` when available/fresh, or build atomically from local F&O Parquet."""
    cached_df = load_market_breadth_ad(parquet_path=parquet_path)
    _req_cols = {"new_highs", "new_lows", "net_nh_nl", "nh_nl_divergence", "nifty_structure_state"}
    if not cached_df.empty and _req_cols.issubset(cached_df.columns):
        last_ad_dt = pd.to_datetime(cached_df["date"].iloc[-1]).date()
        last_dates = parquet_store_engine.get_last_cached_dates(parquet_path=daily_parquet_path)
        max_ohlcv_dt = max((ts.date() for ts in last_dates.values()), default=None) if last_dates else None
        if max_ohlcv_dt is None or last_ad_dt >= max_ohlcv_dt:
            return cached_df, extract_ad_breadth_summary(cached_df)

    ad_df, ad_sum = build_and_save_market_breadth_ad(
        universe_symbols=universe_symbols,
        daily_cache=daily_cache,
        nifty_df=nifty_df,
        daily_parquet_path=daily_parquet_path,
        output_path=parquet_path,
    )
    if not ad_df.empty:
        return ad_df, ad_sum

    if allow_yfinance_fallback:
        active_fo = list(universe_symbols) if universe_symbols is not None else fo_stocks.get_fo_universe()
        remote_long = _fetch_fo_universe_closes_fallback(active_fo, period="18mo")
        if not remote_long.empty:
            n_df = _normalize_nifty_df(nifty_df) if (nifty_df is not None and not nifty_df.empty) else fetch_nifty50_daily(period="2y")
            remote_ad = compute_weinstein_ad_metrics(remote_long, n_df)
            if not remote_ad.empty:
                parquet_store_engine.atomic_write_parquet(remote_ad, parquet_path)
                return remote_ad, extract_ad_breadth_summary(remote_ad)

    return cached_df, extract_ad_breadth_summary(cached_df)


def build_market_pulse_3row_figure(
    ad_df: pd.DataFrame,
    nifty_ohlc: Optional[pd.DataFrame] = None,
    lookback_days: int = 250,
):
    """Spec Sec 4: 250-day 3-Row Synchronized Plotly Market Pulse Subplot with shared x-axis zoom.

    Row 1 (50% height): Nifty 50 candlesticks overlaid with Slope-Colored 30-Week SMA
    Row 2 (25% height): Cumulative F&O A/D Line with subtle shading on Bearish Divergence windows
    Row 3 (25% height): Weinstein 200-Day Momentum Index histogram around bold 0.0 reference line
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.50, 0.25, 0.25],
        subplot_titles=(
            "Nifty 50 (^NSEI) + Slope-Colored 30-Week SMA",
            "Cumulative F&O Advance-Decline Line (Ambers = Bearish Divergence Window)",
            "Weinstein 200-Day Momentum Index Histogram (0.0 Regime Line)",
        ),
    )
    if ad_df is None or ad_df.empty:
        fig.update_layout(template="plotly_dark", height=620)
        return fig

    work = ad_df.sort_values("date").tail(max(30, int(lookback_days))).copy()
    work["date"] = pd.to_datetime(work["date"])
    x_dates = work["date"]

    # Row 1: Nifty 50 Candlesticks + Slope-Colored 30W SMA Ribbon
    n_ohlc_norm = _normalize_nifty_df(nifty_ohlc) if (nifty_ohlc is not None and not nifty_ohlc.empty) else pd.DataFrame()
    if not n_ohlc_norm.empty and {"open", "high", "low", "close"}.issubset(n_ohlc_norm.columns):
        nifty_full = n_ohlc_norm.set_index("date")[["open", "high", "low", "close"]].rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"}
        )
        nifty_slice = nifty_full.reindex(x_dates).ffill().bfill()
    elif {"nifty_open", "nifty_high", "nifty_low", "nifty_close"}.issubset(work.columns):
        nifty_full = work.set_index("date")[["nifty_open", "nifty_high", "nifty_low", "nifty_close"]].rename(
            columns={"nifty_open": "Open", "nifty_high": "High", "nifty_low": "Low", "nifty_close": "Close"}
        )
        nifty_slice = nifty_full
    else:
        n_cl = pd.to_numeric(work.get("nifty_close"), errors="coerce").ffill().bfill()
        nifty_slice = pd.DataFrame({"Open": n_cl, "High": n_cl, "Low": n_cl, "Close": n_cl}, index=x_dates)
        nifty_full = nifty_slice

    if not nifty_slice.dropna(subset=["Close"]).empty:
        fig.add_trace(
            go.Candlestick(
                x=nifty_slice.index,
                open=nifty_slice["Open"],
                high=nifty_slice["High"],
                low=nifty_slice["Low"],
                close=nifty_slice["Close"],
                name="Nifty 50",
                increasing_line_color="#10B981",
                decreasing_line_color="#FB7185",
            ),
            row=1,
            col=1,
        )
        dual_30w_sma_gatekeeper_engine.add_slope_colored_30w_sma_ribbon(
            fig,
            df_daily_full=nifty_full,
            plot_index=nifty_slice.index,
            row=1,
            col=1,
        )

    # Row 2: Cumulative F&O A/D Line + subtle Bearish Divergence shading
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=pd.to_numeric(work["ad_line"], errors="coerce"),
            mode="lines",
            name="Cumulative F&O A/D Line",
            line=dict(color="#38BDF8", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.08)",
        ),
        row=2,
        col=1,
    )

    if "bearish_ad_divergence" in work.columns:
        div_series = work["bearish_ad_divergence"].fillna(False).astype(bool).tolist()
        dt_list = list(x_dates)
        start_dt = None
        for idx_i, is_div in enumerate(div_series):
            if is_div and start_dt is None:
                start_dt = dt_list[idx_i]
            elif (not is_div) and start_dt is not None:
                end_dt = dt_list[idx_i]
                fig.add_vrect(
                    x0=start_dt,
                    x1=end_dt,
                    fillcolor="rgba(245, 158, 11, 0.18)",
                    line_width=0,
                    row=2,
                    col=1,
                )
                start_dt = None
        if start_dt is not None:
            fig.add_vrect(
                x0=start_dt,
                x1=dt_list[-1],
                fillcolor="rgba(245, 158, 11, 0.18)",
                line_width=0,
                row=2,
                col=1,
            )

    # Row 3: Weinstein 200-Day Momentum Index histogram around bold 0.0 line (emerald >= 0, coral < 0)
    mom_vals = pd.to_numeric(work["weinstein_mom_idx"], errors="coerce").fillna(0.0)
    bar_colors = ["#10B981" if float(v) >= 0.0 else "#FB7185" for v in mom_vals]
    fig.add_trace(
        go.Bar(
            x=x_dates,
            y=mom_vals,
            name="Weinstein 200D Momentum Index",
            marker_color=bar_colors,
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=0.0, line_width=2.0, line_color="#F8FAFC", row=3, col=1)

    fig.update_layout(
        title="Stan Weinstein Market Pulse (250-Day Synchronized Breadth & Nifty 50 Divergence)",
        template="plotly_dark",
        height=680,
        margin=dict(l=12, r=12, t=55, b=16),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_yaxes(title_text="Nifty 50", row=1, col=1)
    fig.update_yaxes(title_text="A/D Line", row=2, col=1)
    fig.update_yaxes(title_text="200D Mom", row=3, col=1)
    return fig
