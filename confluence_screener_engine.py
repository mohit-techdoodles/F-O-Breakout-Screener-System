"""
Module: confluence_screener_engine.py
Developer Specification: Confluence Screener & Swing Playbook Engine

Unifies:
  1. Stan Weinstein Stage Analysis Technical Enhancements (Rules 1-7):
     - Clear Air / Overhead Resistance Filter (2Y/5Y swing highs, Yearly VAH, Virgin POCs)
     - Asymmetric Breakout Volume Rule (>= 2.0x 4W avg for Stage 2 Longs)
     - Stage 1 Base Quality (base_weeks, SOLID_BASE >= 12W, SHALLOW_BASE < 6W, SOLID_BASE_COIL)
     - Sub-Stage Tagging (2A, 2B, 2C/CLIMAX_OVERBOUGHT, 4A, 4B, 2C->3, CAPITULATION_OVERSOLD)
     - Two-Part Entry & Pullback Dry-Up (< 0.70x 4W avg within 2% of VAH/pivot + Golden Pocket)
     - Structural Trailing Stop Engine + Round-Number Stop Nudge (+-0.5% off 100/500/1000 levels)
     - Stage 3 "Churning" Detector (STAGE3_CHURN, STAGE3_VAH_REJECTION)
  2. Money Zone & Fibonacci Confluence Matrix
  3. 6 Rule-Based Swing Playbooks (L1-L3 Longs, S1-S3 Shorts via classify_swing_trigger)
  4. 0-100 Confluence Scoring Engine (+25/+25/+20/+15/+15 minus up to -45 Guardrail Penalties)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import dual_30w_sma_gatekeeper_engine


LONG_PLAYBOOKS: Dict[str, str] = {
    "L1_STAGE2A_LAUNCH": "L1: Stage 2A Launch",
    "L2_GOLDEN_VAH_RETEST": "L2: Golden VAH Retest",
    "L3_STAGE2B_SQUEEZE": "L3: Stage 2B Squeeze",
}

SHORT_PLAYBOOKS: Dict[str, str] = {
    "S1_STAGE4A_TRAPDOOR": "S1: Stage 4A Trapdoor",
    "S2_BEAR_RALLY_REJECT": "S2: Bear Rally Reject",
    "S3_CLIMAX_50EMA_BREAK": "S3: Climax 50EMA Break",
}

PLAYBOOK_LABELS: Dict[str, str] = {
    **LONG_PLAYBOOKS,
    **SHORT_PLAYBOOKS,
}

SLOPE_LABELS: Dict[str, str] = {
    "RISING": "Rising (>= +0.25%)",
    "FLAT": "Flat (+/-0.25%)",
    "FALLING": "Falling (<= -0.25%)",
}

classify_30w_slope = dual_30w_sma_gatekeeper_engine.classify_30w_slope


def _round_nse_tick(val: float) -> float:
    if val is None or not np.isfinite(val):
        return np.nan
    return round(round(float(val) * 20.0) / 20.0, 2)


def nudge_round_number_stop(price: float, bias: str = "LONG", step_pct: float = 0.005) -> float:
    """Shift structural stops clustered near round ₹100/₹500/₹1,000 levels away by ±0.5%."""
    if price is None or not np.isfinite(price) or float(price) <= 0:
        return np.nan
    px = float(price)
    bias_u = str(bias or "LONG").strip().upper()

    best_round = None
    best_rel_dist = 999.0
    for unit in (1000.0, 500.0, 100.0):
        if px < unit * 0.5:
            continue
        nearest = round(px / unit) * unit
        if nearest <= 0:
            continue
        rel = abs(px - nearest) / nearest
        if rel <= 0.005 and rel < best_rel_dist:
            best_round = nearest
            best_rel_dist = rel
            break

    if best_round is not None:
        if bias_u in ("SHORT", "BEAR", "BEARISH"):
            nudged = max(px, best_round * (1.0 + float(step_pct)))
        else:
            nudged = min(px, best_round * (1.0 - float(step_pct)))
        return _round_nse_tick(nudged)
    return _round_nse_tick(px)


def _normalize_daily_ohlcv(df_daily: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df_daily is None or not isinstance(df_daily, pd.DataFrame) or df_daily.empty:
        return pd.DataFrame()
    work = df_daily.copy()
    if isinstance(work.columns, pd.MultiIndex):
        lvl0 = [str(c).strip().capitalize() for c in work.columns.get_level_values(0)]
        if any(c in ("Open", "High", "Low", "Close") for c in lvl0):
            work.columns = work.columns.get_level_values(0)
        else:
            work.columns = work.columns.get_level_values(-1)
    col_map = {}
    for col in work.columns:
        cl = str(col).strip().lower()
        if cl in ("open", "high", "low", "close", "volume"):
            col_map[col] = cl.capitalize()
    work = work.rename(columns=col_map)
    work = work.loc[:, ~work.columns.duplicated()].copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        try:
            work.index = pd.to_datetime(work.index)
        except Exception:
            return pd.DataFrame()
    if work.index.tz is not None:
        work.index = work.index.tz_localize(None)
    work = work.sort_index()
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        elif c == "Volume":
            work[c] = 0.0
    return work.dropna(subset=["Open", "High", "Low", "Close"])


def _compute_period_value_area(df_slice: pd.DataFrame) -> Tuple[float, float, float]:
    """Compute volume-weighted Value Area High, Low, and POC (HLC approximation when needed)."""
    if df_slice is None or df_slice.empty:
        return np.nan, np.nan, np.nan
    highs = pd.to_numeric(df_slice["High"], errors="coerce").dropna()
    lows = pd.to_numeric(df_slice["Low"], errors="coerce").dropna()
    closes = pd.to_numeric(df_slice["Close"], errors="coerce").dropna()
    if highs.empty or lows.empty or closes.empty:
        return np.nan, np.nan, np.nan

    vols = pd.to_numeric(df_slice.get("Volume", pd.Series(1.0, index=df_slice.index)), errors="coerce").fillna(1.0)
    vols = vols.where(vols > 0, 1.0)
    tp = (highs + lows + closes) / 3.0

    # Price-bucket TPO/Volume Profile across 24 bins
    lo_min = float(lows.min())
    hi_max = float(highs.max())
    if hi_max <= lo_min:
        val = round(float(closes.iloc[-1]), 2)
        return val, val, val

    bins = np.linspace(lo_min, hi_max, 25)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    hist_vol = np.zeros(len(bin_centers), dtype=float)
    idxs = np.clip(np.digitize(tp.values, bins) - 1, 0, len(bin_centers) - 1)
    for idx_b, v in zip(idxs, vols.values):
        hist_vol[int(idx_b)] += float(v)

    total_v = float(hist_vol.sum())
    if total_v <= 0:
        poc = float(tp.mean())
        sd = float(tp.std()) if len(tp) > 1 else (hi_max - lo_min) * 0.25
        return round(min(hi_max, poc + sd), 2), round(max(lo_min, poc - sd), 2), round(poc, 2)

    poc_idx = int(np.argmax(hist_vol))
    poc_px = float(bin_centers[poc_idx])
    target_v = total_v * 0.70
    acc_v = float(hist_vol[poc_idx])
    lo_i, hi_i = poc_idx, poc_idx
    while acc_v < target_v and (lo_i > 0 or hi_i < len(bin_centers) - 1):
        left_v = hist_vol[lo_i - 1] if lo_i > 0 else -1.0
        right_v = hist_vol[hi_i + 1] if hi_i < len(bin_centers) - 1 else -1.0
        if right_v >= left_v and hi_i < len(bin_centers) - 1:
            hi_i += 1
            acc_v += float(hist_vol[hi_i])
        elif lo_i > 0:
            lo_i -= 1
            acc_v += float(hist_vol[lo_i])
        else:
            break

    vah = round(float(bins[hi_i + 1]), 2)
    val = round(float(bins[lo_i]), 2)
    return vah, val, round(poc_px, 2)


def _compute_money_zone_levels(df_d: pd.DataFrame, curr_px: float) -> Dict[str, Any]:
    """Derive Monthly, Prior-Monthly, Quarterly, Yearly VAH/VAL/POC & Virgin POCs above/below."""
    out: Dict[str, Any] = {
        "monthly_vah": np.nan,
        "monthly_val": np.nan,
        "monthly_poc": np.nan,
        "prev_monthly_vah": np.nan,
        "prev_monthly_val": np.nan,
        "quarterly_vah": np.nan,
        "quarterly_val": np.nan,
        "yearly_vah": np.nan,
        "solid_base_coil": False,
        "virgin_pocs_above": [],
        "virgin_pocs_below": [],
    }
    if df_d.empty or not isinstance(df_d.index, pd.DatetimeIndex):
        return out

    curr_m = df_d.index[-1].to_period("M")
    prev_months = sorted({p for p in df_d.index.to_period("M") if p < curr_m})
    if prev_months:
        m1 = df_d[df_d.index.to_period("M") == prev_months[-1]]
        mvah, mval, mpoc = _compute_period_value_area(m1)
        out["monthly_vah"], out["monthly_val"], out["monthly_poc"] = mvah, mval, mpoc
        if len(prev_months) >= 2:
            m2 = df_d[df_d.index.to_period("M") == prev_months[-2]]
            pm_vah, pm_val, _ = _compute_period_value_area(m2)
            out["prev_monthly_vah"], out["prev_monthly_val"] = pm_vah, pm_val
            if pd.notna(mvah) and pd.notna(mval) and pd.notna(pm_vah) and pd.notna(pm_val):
                out["solid_base_coil"] = bool((mvah - mval) < (pm_vah - pm_val))
    else:
        mvah, mval, mpoc = _compute_period_value_area(df_d.tail(21))
        out["monthly_vah"], out["monthly_val"], out["monthly_poc"] = mvah, mval, mpoc

    curr_y = df_d.index[-1].to_period("Y")
    prev_years = sorted({p for p in df_d.index.to_period("Y") if p < curr_y})
    virgin_above: List[float] = []
    virgin_below: List[float] = []
    if prev_years:
        y_df = df_d[df_d.index.to_period("Y") == prev_years[-1]]
        yvah, _, ypoc = _compute_period_value_area(y_df)
        out["yearly_vah"] = yvah
        after_y = df_d[df_d.index > y_df.index[-1]]
        if pd.notna(ypoc) and not after_y.empty:
            touched = ((after_y["Low"] <= ypoc) & (after_y["High"] >= ypoc)).any()
            if not touched:
                if ypoc > curr_px:
                    virgin_above.append(float(ypoc))
                elif ypoc < curr_px:
                    virgin_below.append(float(ypoc))

    curr_q = df_d.index[-1].to_period("Q")
    prev_qs = sorted({p for p in df_d.index.to_period("Q") if p < curr_q})
    if prev_qs:
        q_last_df = df_d[df_d.index.to_period("Q") == prev_qs[-1]]
        qvah, qval, _ = _compute_period_value_area(q_last_df)
        out["quarterly_vah"], out["quarterly_val"] = qvah, qval
    for qp in prev_qs[-4:]:
        q_df = df_d[df_d.index.to_period("Q") == qp]
        _, _, qpoc = _compute_period_value_area(q_df)
        after_q = df_d[df_d.index > q_df.index[-1]]
        if pd.notna(qpoc) and not after_q.empty:
            touched = ((after_q["Low"] <= qpoc) & (after_q["High"] >= qpoc)).any()
            if not touched:
                if qpoc > curr_px:
                    virgin_above.append(float(qpoc))
                elif qpoc < curr_px:
                    virgin_below.append(float(qpoc))

    out["virgin_pocs_above"] = sorted(set(round(v, 2) for v in virgin_above))
    out["virgin_pocs_below"] = sorted(set(round(v, 2) for v in virgin_below), reverse=True)
    return out


def evaluate_rr_gate_with_mz_fib(
    close: float,
    structural_stop: float,
    fib_1272_target: float,
    nearest_virgin_poc: Optional[float],
    bias: str,
    min_rr: float = 2.0,
) -> Dict[str, Any]:
    """Spec Sec 7.2: Compute true Risk-to-Reward using Virgin POC / Quarterly obstacles before Fib targets."""
    if pd.isna(close) or pd.isna(structural_stop) or pd.isna(fib_1272_target):
        return {"effective_target": fib_1272_target, "rr_ratio": np.nan, "passes_rr_gate": False}
    close_f = float(close)
    stop_f = float(structural_stop)
    t1_f = float(fib_1272_target)
    risk = abs(close_f - stop_f)
    if risk <= 0:
        return {"rr_ratio": 0.0, "passes_rr_gate": False, "effective_target": round(t1_f, 2)}

    vp_val = pd.to_numeric(nearest_virgin_poc, errors="coerce")
    has_vp = pd.notna(vp_val) and np.isfinite(float(vp_val))
    vp_f = float(vp_val) if has_vp else None

    if str(bias or "LONG").upper() == "LONG":
        effective_target = min(t1_f, vp_f) if (vp_f is not None and vp_f > close_f) else t1_f
        reward = effective_target - close_f
    else:
        effective_target = max(t1_f, vp_f) if (vp_f is not None and vp_f < close_f) else t1_f
        reward = close_f - effective_target

    rr_ratio = round(max(0.0, reward) / risk, 2)
    return {
        "effective_target": round(float(effective_target), 2),
        "rr_ratio": rr_ratio,
        "passes_rr_gate": bool(rr_ratio >= float(min_rr)),
    }


def detect_climax_val_trap(row: Dict[str, Any], require_mz_fib_sync: bool = False) -> Optional[str]:
    """Spec Sec 7 & 7.2: Upgrade Stage 4 Selling Climax when panic wick sweeps Monthly/Quarterly VAL at Fib exhaustion."""
    w_hi = pd.to_numeric(row.get("week_high", np.nan), errors="coerce")
    w_lo = pd.to_numeric(row.get("week_low", np.nan), errors="coerce")
    w_cl = pd.to_numeric(row.get("week_close", np.nan), errors="coerce")
    ext_atr = pd.to_numeric(row.get("ext_atr", np.nan), errors="coerce")
    vol_10w = pd.to_numeric(row.get("weekly_vol_ratio_10w", np.nan), errors="coerce")
    if any(pd.isna(v) for v in (w_hi, w_lo, w_cl, ext_atr, vol_10w)):
        return None

    weekly_range = float(w_hi) - float(w_lo)
    close_pos_pct = (float(w_cl) - float(w_lo)) / weekly_range if weekly_range > 0 else 0.0
    is_selling_climax = (
        float(ext_atr) <= -4.0
        and float(vol_10w) >= 2.5
        and close_pos_pct >= 0.60
    )
    if not is_selling_climax:
        return None

    if require_mz_fib_sync:
        mz_sweep_ok = False
        for lvl_k in ("monthly_val", "quarterly_val", "yearly_virgin_poc_below"):
            lvl_v = pd.to_numeric(row.get(lvl_k, np.nan), errors="coerce")
            if pd.notna(lvl_v) and float(w_lo) < float(lvl_v) <= float(w_cl):
                mz_sweep_ok = True
                break
        fib_exhaust_ok = False
        for fk in ("fib_neg_1618", "fib_neg_2618", "fib_786_long"):
            fv = pd.to_numeric(row.get(fk, np.nan), errors="coerce")
            if pd.notna(fv) and float(w_lo) <= float(fv) * 1.015:
                fib_exhaust_ok = True
                break
        if not (mz_sweep_ok or fib_exhaust_ok):
            return None

    return "CLIMAX_VAL_TRAP"


def compute_weinstein_enhancements(
    df_daily: Optional[pd.DataFrame],
    row_dict: Optional[Dict[str, Any]] = None,
    ma_weeks: int = dual_30w_sma_gatekeeper_engine.DEFAULT_MA_WEEKS,
) -> Dict[str, Any]:
    """Compute Stan Weinstein Rules 1-7 + Money Zone & Fib coordinates for one symbol."""
    r = row_dict or {}
    ltp_hint = r.get("LTP", r.get("close", np.nan))
    df_d = _normalize_daily_ohlcv(df_daily)

    # Derive fallback values cleanly if daily history is short/absent
    curr_px = float(ltp_hint) if (pd.notna(ltp_hint) and float(ltp_hint) > 0) else (
        float(df_d["Close"].iloc[-1]) if not df_d.empty else np.nan
    )
    reg_raw = str(r.get("Aligned_Regime", r.get("aligned_regime", "NEUTRAL")) or "NEUTRAL").upper()
    if "STAGE 2" in reg_raw or "BULL" in reg_raw:
        aligned_regime = "BULL"
    elif "STAGE 4" in reg_raw or "BEAR" in reg_raw:
        aligned_regime = "BEAR"
    else:
        aligned_regime = "NEUTRAL"

    defaults: Dict[str, Any] = {
        "aligned_regime": aligned_regime,
        "close": round(curr_px, 2) if pd.notna(curr_px) else np.nan,
        "clear_air_tag": "MODERATE",
        "clear_air": False,
        "overhead_pct": np.nan,
        "weekly_vol_ratio_4w": 1.0,
        "weekly_vol_ratio_10w": 1.0,
        "week_high": np.nan,
        "week_low": np.nan,
        "week_close": np.nan,
        "pullback_vol_ratio_4w": 1.0,
        "bounce_vol_ratio_4w": 1.0,
        "base_weeks": 0,
        "base_quality_tag": "SHALLOW_BASE",
        "base_low": np.nan,
        "solid_base_coil": False,
        "sub_stage": "2B" if aligned_regime == "BULL" else ("4B" if aligned_regime == "BEAR" else "N/A"),
        "extension_tag": "NORMAL",
        "climax_val_trap": False,
        "seed_stage1_watchlist": False,
        "ext_atr": float(r.get("Stock_30W_ATR_Mult", 0.0) or 0.0) if pd.notna(r.get("Stock_30W_ATR_Mult", np.nan)) else 0.0,
        "abs_ext_atr": abs(float(r.get("Stock_30W_ATR_Mult", 0.0) or 0.0)) if pd.notna(r.get("Stock_30W_ATR_Mult", np.nan)) else 0.0,
        "monthly_vah": np.nan,
        "monthly_val": np.nan,
        "monthly_poc": np.nan,
        "quarterly_vah": np.nan,
        "quarterly_val": np.nan,
        "yearly_vah": np.nan,
        "nearest_virgin_poc_above": np.nan,
        "nearest_virgin_poc_below": np.nan,
        "stage3_churn": False,
        "stage3_vah_rejection": False,
        "broke_50ema_down": False,
        "in_golden_pocket_long": False,
        "in_golden_pocket_short": False,
        "near_vah_support": False,
        "near_30w_or_val_resist": False,
        "bullish_reversal_close": False,
        "bearish_reversal_close": False,
        "fib_786_long": np.nan,
        "fib_786_short": np.nan,
        "higher_low_stop": np.nan,
        "stage2_golden_retest": False,
    }
    if df_d.empty or len(df_d) < 30 or pd.isna(curr_px) or curr_px <= 0:
        return defaults

    # Live bar anatomy
    latest_d = df_d.iloc[-1]
    d_high = float(latest_d["High"])
    d_low = float(latest_d["Low"])
    d_close = curr_px
    d_range = max(1e-6, d_high - d_low)
    close_pos = (d_close - d_low) / d_range
    bullish_reversal_close = close_pos >= 0.70
    bearish_reversal_close = close_pos <= 0.30

    # Weekly resampling (W-FRI) for Weinstein Stages, Base Quality & Weekly Volume Ratios
    df_w = df_d.resample("W-FRI").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna(subset=["Close"])

    if len(df_w) >= 6:
        sma_30w = df_w["Close"].rolling(int(ma_weeks), min_periods=min(int(ma_weeks), 20)).mean()
        w_vols = df_w["Volume"].astype(float)
        # Estimate run-rate pace if current week has < 5 bars
        curr_wk_period = df_d.index[-1].to_period("W-FRI")
        days_in_curr_wk = max(1, int((df_d.index.to_period("W-FRI") == curr_wk_period).sum()))
        prior_20d_avg = float(df_d["Volume"].iloc[-21:-1].mean()) if len(df_d) >= 21 else float(df_d["Volume"].iloc[:-1].mean())
        last_d_vol = float(df_d["Volume"].iloc[-1])
        # Guard against an early intraday session bar distorting weekly pace down to ~0.05x-0.20x
        if days_in_curr_wk < 5 and len(df_d) >= 2 and prior_20d_avg > 0 and last_d_vol < 0.45 * prior_20d_avg:
            prev_full_d_vol = float(df_d["Volume"].iloc[-2])
            curr_w_adj = float(w_vols.iloc[-1]) - last_d_vol + max(last_d_vol, prev_full_d_vol)
            curr_w_vol = curr_w_adj * (5.0 / min(5, days_in_curr_wk))
        else:
            curr_w_vol = float(w_vols.iloc[-1]) * (5.0 / min(5, days_in_curr_wk))
        prior_4w_vol = float(w_vols.iloc[-5:-1].mean()) if len(w_vols) >= 5 else float(w_vols.iloc[:-1].mean())
        weekly_vol_ratio_4w = round(curr_w_vol / max(prior_4w_vol, 1.0), 2)
        prior_10w_vol = float(w_vols.iloc[-11:-1].mean()) if len(w_vols) >= 11 else float(w_vols.iloc[:-1].mean())
        weekly_vol_ratio_10w = round(curr_w_vol / max(prior_10w_vol, 1.0), 2)
        week_high = round(float(df_w["High"].iloc[-1]), 2)
        week_low = round(float(df_w["Low"].iloc[-1]), 2)
        week_close = round(float(df_w["Close"].iloc[-1]), 2)

        # Stage 1 Base Quality: count prior weeks consolidating with close within +-12% of 30W SMA & flat slope
        sma_slope_pct = sma_30w.pct_change(4, fill_method=None) * 100.0
        base_weeks = 0
        base_lows: List[float] = []
        # Walk backwards skipping up to 2 most recent breakout/breakdown weeks
        start_idx = max(0, len(df_w) - 2)
        for pos_i in range(start_idx, -1, -1):
            s_val = float(sma_30w.iloc[pos_i]) if pd.notna(sma_30w.iloc[pos_i]) else np.nan
            c_val = float(df_w["Close"].iloc[pos_i])
            slp_val = float(sma_slope_pct.iloc[pos_i]) if pd.notna(sma_slope_pct.iloc[pos_i]) else 0.0
            if pd.notna(s_val) and s_val > 0:
                in_band = abs((c_val - s_val) / s_val) <= 0.12
                flat_slope = abs(slp_val) <= 1.25
                if in_band and flat_slope:
                    base_weeks += 1
                    base_lows.append(float(df_w["Low"].iloc[pos_i]))
                    continue
            if base_weeks > 0:
                break
        base_low = round(min(base_lows), 2) if base_lows else round(float(df_w["Low"].tail(12).min()), 2)
        base_quality_tag = (
            "SOLID_BASE" if base_weeks >= 12 else ("SHALLOW_BASE" if base_weeks < 6 else "MODERATE_BASE")
        )

        # Higher-low trailing stop anchor (latest completed weekly higher-low correction)
        recent_w_lows = df_w["Low"].tail(6)
        higher_low_stop = round(float(recent_w_lows.min()), 2)

        # Rule 7: Stage 3 Churning Detector
        vol_sma_20w = float(w_vols.iloc[-24:-4].mean()) if len(w_vols) >= 24 else float(w_vols.iloc[:-4].mean()) if len(w_vols) > 4 else float(w_vols.mean())
        vol_4w_avg = float(w_vols.iloc[-4:].mean())
        net_4w_chg = abs((float(df_w["Close"].iloc[-1]) / float(df_w["Close"].iloc[-5]) - 1.0) * 100.0) if len(df_w) >= 5 and float(df_w["Close"].iloc[-5]) > 0 else 99.0
        w_rng_pct = ((df_w["High"] - df_w["Low"]) / df_w["Close"].replace(0, np.nan)) * 100.0
        recent_rng = float(w_rng_pct.iloc[-4:].mean())
        prior_rng = float(w_rng_pct.iloc[-12:-4].mean()) if len(w_rng_pct) >= 12 else float(w_rng_pct.mean())
        stage3_churn = bool(
            vol_sma_20w > 0
            and (vol_4w_avg / vol_sma_20w) >= 1.30
            and net_4w_chg <= 3.0
            and recent_rng > prior_rng
        )
    else:
        weekly_vol_ratio_4w = 1.0
        weekly_vol_ratio_10w = 1.0
        week_high = round(d_high, 2)
        week_low = round(d_low, 2)
        week_close = round(d_close, 2)
        base_weeks = 0
        base_low = round(float(df_d["Low"].tail(20).min()), 2)
        base_quality_tag = "SHALLOW_BASE"
        higher_low_stop = base_low
        stage3_churn = False

    # Money Zone Levels (Monthly, Quarterly, Yearly VAH/VAL & Virgin POCs)
    mz = _compute_money_zone_levels(df_d, curr_px)
    m_vah = mz["monthly_vah"]
    m_val = mz["monthly_val"]
    m_poc = mz["monthly_poc"]
    q_vah = mz["quarterly_vah"]
    q_val = mz["quarterly_val"]
    y_vah = mz["yearly_vah"]
    long_obstacles = list(mz["virgin_pocs_above"]) + ([float(q_vah)] if (pd.notna(q_vah) and float(q_vah) > curr_px) else [])
    short_obstacles = list(mz["virgin_pocs_below"]) + ([float(q_val)] if (pd.notna(q_val) and float(q_val) < curr_px) else [])
    nearest_vpoc_above = round(min(long_obstacles), 2) if long_obstacles else np.nan
    nearest_vpoc_below = round(max(short_obstacles), 2) if short_obstacles else np.nan

    # Rule 1: Overhead Resistance ("Clear Air") Filter
    barriers: List[float] = list(mz["virgin_pocs_above"])
    if pd.notna(y_vah) and y_vah > curr_px:
        barriers.append(float(y_vah))
    # Prior 2Y-5Y weekly swing high excluding the current 2-week breakout candle zone
    if len(df_w) > 10:
        hist_w_high = float(df_w["High"].iloc[:-2].max())
        if hist_w_high > curr_px:
            barriers.append(hist_w_high)
    if barriers:
        nearest_barrier = min(barriers)
        overhead_pct = round(((nearest_barrier - curr_px) / curr_px) * 100.0, 2)
        above_y_vah = pd.isna(y_vah) or (curr_px > float(y_vah))
        no_vpoc_within_5 = all(((vp - curr_px) / curr_px) * 100.0 >= 5.0 for vp in mz["virgin_pocs_above"])
        if overhead_pct < 5.0 or (mz["virgin_pocs_above"] and not no_vpoc_within_5):
            clear_air_tag = "OVERHEAD_SUPPLY"
        elif overhead_pct >= 15.0 and above_y_vah:
            clear_air_tag = "CLEAR_AIR"
        else:
            clear_air_tag = "MODERATE"
    else:
        # Blue-sky 2Y/5Y breakout with zero overhead Virgin POCs or Yearly VAH barriers
        overhead_pct = 100.0
        clear_air_tag = "CLEAR_AIR"

    # Rule 4: Sub-Stage & Extension Tags (Spec Sec 5: Climax >= +4.5x ATR, Capitulation <= -4.0x ATR)
    ext_atr = float(r.get("Stock_30W_ATR_Mult", 0.0) or 0.0) if pd.notna(r.get("Stock_30W_ATR_Mult", np.nan)) else 0.0
    dist_30w = float(r.get("Stock_30W_Dist%", 0.0) or 0.0) if pd.notna(r.get("Stock_30W_Dist%", np.nan)) else 0.0
    w_since = int(r.get("Weeks_Since_30W_Cross", 0) or 0)

    if ext_atr >= 4.5 or dist_30w >= 30.0:
        extension_tag = "CLIMAX_OVERBOUGHT"
    elif ext_atr <= -4.0 or dist_30w <= -25.0:
        extension_tag = "CAPITULATION_OVERSOLD"
    elif abs(ext_atr) >= 2.5 or abs(dist_30w) >= 20.0:
        extension_tag = "EXTENDED"
    else:
        extension_tag = "NORMAL"

    # Rule 7 VAH rejection + 50 EMA breakdown
    ema_50 = float(df_d["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
    broke_50ema_down = bool(d_close < ema_50 and pd.notna(m_val) and d_close < float(m_val))
    high_vol_failed_vah = bool(
        pd.notna(m_vah)
        and d_high > float(m_vah)
        and d_close < float(m_vah)
        and weekly_vol_ratio_4w >= 1.30
    )
    stage3_vah_rejection = bool(stage3_churn or high_vol_failed_vah)

    if stage3_vah_rejection and aligned_regime != "BEAR":
        sub_stage = "2C->3"
    elif aligned_regime == "BULL":
        if extension_tag == "CLIMAX_OVERBOUGHT":
            sub_stage = "2C"
        elif 1 <= w_since <= 8:
            sub_stage = "2A"
        else:
            sub_stage = "2B"
    elif aligned_regime == "BEAR":
        sub_stage = "4A" if 1 <= w_since <= 8 else "4B"
    else:
        sub_stage = "STAGE1" if base_weeks >= 6 else "N/A"

    # Rule 5: Fibonacci Golden Pocket (0.50-0.618), 0.786 Invalidation & VAH/30W Retest Checks
    lb_sw = df_d.tail(60)
    sh = float(lb_sw["High"].max())
    sl = float(lb_sw["Low"].min())
    sw_rng = max(0.0, sh - sl)
    fib_50_long = sh - 0.500 * sw_rng
    fib_618_long = sh - 0.618 * sw_rng
    fib_786_long = sh - 0.786 * sw_rng
    fib_50_short = sl + 0.500 * sw_rng
    fib_618_short = sl + 0.618 * sw_rng
    fib_786_short = sl + 0.786 * sw_rng

    in_gp_long = bool(sw_rng > 0 and (fib_618_long * 0.99 <= d_close <= fib_50_long * 1.01 or fib_618_long * 0.99 <= d_low <= fib_50_long * 1.01))
    in_gp_short = bool(sw_rng > 0 and (fib_50_short * 0.99 <= d_close <= fib_618_short * 1.01 or fib_50_short * 0.99 <= d_high <= fib_618_short * 1.01))

    w_vah = r.get("Curr_W_VAH", r.get("Next_W_VAH", np.nan))
    s_30w = r.get("Stock_30W_SMA", np.nan)
    near_vah_support = any(
        pd.notna(lvl) and float(lvl) > 0 and abs(d_close - float(lvl)) / float(lvl) <= 0.02
        for lvl in (m_vah, w_vah, m_poc)
    )
    near_30w_or_val_resist = any(
        pd.notna(lvl) and float(lvl) > 0 and abs(d_close - float(lvl)) / float(lvl) <= 0.02
        for lvl in (s_30w, m_val)
    )
    stage2_golden_retest = bool(
        in_gp_long and near_vah_support and weekly_vol_ratio_4w < 0.70 and bullish_reversal_close
    )

    # Spec Sec 7 & 7.2: Stage 4 Selling Climax -> CLIMAX_VAL_TRAP (short-cover + Stage 1 seed)
    fib_neg_1618 = round(sl - 0.618 * sw_rng, 2) if sw_rng > 0 else np.nan
    fib_neg_2618 = round(sl - 1.618 * sw_rng, 2) if sw_rng > 0 else np.nan
    climax_sig = detect_climax_val_trap(
        {
            "week_high": week_high,
            "week_low": week_low,
            "week_close": week_close,
            "ext_atr": ext_atr,
            "weekly_vol_ratio_10w": weekly_vol_ratio_10w,
            "monthly_val": m_val,
            "quarterly_val": q_val,
            "yearly_virgin_poc_below": nearest_vpoc_below,
            "fib_neg_1618": fib_neg_1618,
            "fib_neg_2618": fib_neg_2618,
            "fib_786_long": fib_786_long,
        },
        require_mz_fib_sync=True,
    )
    climax_val_trap = bool(climax_sig == "CLIMAX_VAL_TRAP")
    if climax_val_trap:
        extension_tag = "CLIMAX_VAL_TRAP"

    return {
        "aligned_regime": aligned_regime,
        "close": round(d_close, 2),
        "clear_air_tag": clear_air_tag,
        "clear_air": clear_air_tag == "CLEAR_AIR",
        "overhead_pct": overhead_pct,
        "weekly_vol_ratio_4w": weekly_vol_ratio_4w,
        "weekly_vol_ratio_10w": weekly_vol_ratio_10w,
        "week_high": week_high,
        "week_low": week_low,
        "week_close": week_close,
        "pullback_vol_ratio_4w": weekly_vol_ratio_4w,
        "bounce_vol_ratio_4w": weekly_vol_ratio_4w,
        "base_weeks": int(base_weeks),
        "base_quality_tag": base_quality_tag,
        "base_low": base_low,
        "solid_base_coil": bool(mz["solid_base_coil"]),
        "sub_stage": sub_stage,
        "extension_tag": extension_tag,
        "climax_val_trap": climax_val_trap,
        "seed_stage1_watchlist": climax_val_trap,
        "ext_atr": round(ext_atr, 2),
        "abs_ext_atr": round(abs(ext_atr), 2),
        "monthly_vah": m_vah,
        "monthly_val": m_val,
        "monthly_poc": m_poc,
        "quarterly_vah": q_vah,
        "quarterly_val": q_val,
        "yearly_vah": y_vah,
        "nearest_virgin_poc_above": nearest_vpoc_above,
        "nearest_virgin_poc_below": nearest_vpoc_below,
        "stage3_churn": bool(stage3_churn),
        "stage3_vah_rejection": bool(stage3_vah_rejection),
        "broke_50ema_down": bool(broke_50ema_down),
        "in_golden_pocket_long": in_gp_long,
        "in_golden_pocket_short": in_gp_short,
        "near_vah_support": near_vah_support,
        "near_30w_or_val_resist": near_30w_or_val_resist,
        "bullish_reversal_close": bullish_reversal_close,
        "bearish_reversal_close": bearish_reversal_close,
        "fib_786_long": round(fib_786_long, 2),
        "fib_786_short": round(fib_786_short, 2),
        "higher_low_stop": higher_low_stop,
        "stage2_golden_retest": stage2_golden_retest,
    }


def classify_swing_trigger(row: Dict[str, Any], allow_early_dist_override: bool = False) -> Optional[Dict[str, Any]]:
    """Map precomputed Stage 0, Weinstein, Money Zone, and Fib metrics to a Swing Playbook."""
    regime = str(row.get("aligned_regime", "NEUTRAL") or "NEUTRAL").upper()
    if "STAGE 2" in regime:
        regime = "BULL"
    elif "STAGE 4" in regime:
        regime = "BEAR"
    ext_tag = str(row.get("extension_tag", "NORMAL") or "NORMAL").upper()
    close_px = float(row.get("close", 0.0) or 0.0)

    def _safe_bound(vals: List[Any], fn: Any, mult: float) -> float:
        valid = [float(v) for v in vals if pd.notna(v) and float(v) > 0]
        raw = float(fn(valid)) * mult if valid else close_px * mult
        bias = "SHORT" if mult > 1.0 else "LONG"
        return nudge_round_number_stop(raw, bias=bias)

    if regime == "BULL" and ext_tag != "CLIMAX_OVERBOUGHT":
        m_vah = row.get("monthly_vah", np.nan)
        m_val = row.get("monthly_val", np.nan)
        if (
            int(row.get("base_weeks", 0) or 0) >= 12
            and bool(row.get("clear_air", False))
            and bool(row.get("broke_darvas_top", False))
            and pd.notna(m_vah) and close_px > float(m_vah)
            and float(row.get("weekly_vol_ratio_4w", 0.0) or 0.0) >= 2.0
        ):
            return {
                "playbook": "L1_STAGE2A_LAUNCH",
                "bias": "LONG",
                "stop": _safe_bound([row.get("base_low"), m_val], min, 0.995),
            }

        if (
            bool(row.get("in_golden_pocket_long", False))
            and bool(row.get("near_vah_support", False))
            and float(row.get("pullback_vol_ratio_4w", 99.0) or 99.0) < 0.70
            and bool(row.get("bullish_reversal_close", False))
        ):
            return {
                "playbook": "L2_GOLDEN_VAH_RETEST",
                "bias": "LONG",
                "stop": _safe_bound([row.get("fib_786_long"), m_val], min, 0.995),
            }

        w_vah = row.get("weekly_vah", row.get("Curr_W_VAH", np.nan))
        m_poc = row.get("monthly_poc", np.nan)
        if (
            ext_tag != "EXTENDED"
            and bool(row.get("bb_kc_bull_fire", False))
            and bool(row.get("broke_darvas_top", False))
            and pd.notna(w_vah) and close_px > float(w_vah)
            and float(row.get("up_down_vol_50d", 0.0) or 0.0) >= 1.2
        ):
            return {
                "playbook": "L3_STAGE2B_SQUEEZE",
                "bias": "LONG",
                "stop": _safe_bound([row.get("darvas_floor"), m_poc, row.get("higher_low_stop")], min, 0.995),
            }

    if regime == "BEAR" and ext_tag not in ("CAPITULATION_OVERSOLD", "CLIMAX_VAL_TRAP"):
        m_val = row.get("monthly_val", np.nan)
        m_poc = row.get("monthly_poc", np.nan)
        if (
            bool(row.get("broke_darvas_bottom", False))
            and pd.notna(m_val) and close_px < float(m_val)
            and float(row.get("ext_atr", 0.0) or 0.0) > -2.0
        ):
            return {
                "playbook": "S1_STAGE4A_TRAPDOOR",
                "bias": "SHORT",
                "stop": _safe_bound([m_poc, row.get("darvas_bottom")], max, 1.005),
            }

        m_vah = row.get("monthly_vah", np.nan)
        if (
            bool(row.get("in_golden_pocket_short", False))
            and bool(row.get("near_30w_or_val_resist", False))
            and float(row.get("bounce_vol_ratio_4w", 99.0) or 99.0) < 0.75
            and bool(row.get("bearish_reversal_close", False))
        ):
            return {
                "playbook": "S2_BEAR_RALLY_REJECT",
                "bias": "SHORT",
                "stop": _safe_bound([row.get("fib_786_short"), m_vah], max, 1.005),
            }

    m_val_s3 = row.get("monthly_val", np.nan)
    m_vah_s3 = row.get("monthly_vah", np.nan)
    if (
        allow_early_dist_override
        and bool(row.get("stage3_vah_rejection", False))
        and bool(row.get("broke_50ema_down", False))
        and pd.notna(m_val_s3) and close_px < float(m_val_s3)
    ):
        return {
            "playbook": "S3_CLIMAX_50EMA_BREAK",
            "bias": "SHORT",
            "stop": _safe_bound([m_vah_s3, row.get("ema_20")], max, 1.005),
        }

    return None


def score_confluence_playbook(row: Dict[str, Any], playbook_res: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compute exact Spec Section 4 0-100 Confluence Score and guardrail summary."""
    score = 0
    reg = str(row.get("aligned_regime", "NEUTRAL") or "NEUTRAL").upper()
    sec_reg = str(row.get("sector_30w_regime", reg) or reg).upper()
    slope_state = str(row.get("slope_state", row.get("Stock_30W_Slope", "FLAT")) or "FLAT").upper()
    slope_ok = slope_state in ("RISING", "FALLING")
    if reg in ("BULL", "BEAR") and slope_ok and (sec_reg in (reg, "NEUTRAL", "UNKNOWN", "") or sec_reg == reg):
        score += 25

    if playbook_res and playbook_res.get("playbook"):
        score += 25
    pb_id = str((playbook_res or {}).get("playbook") or "")
    bias = str((playbook_res or {}).get("bias") or ("SHORT" if reg == "BEAR" else "LONG")).upper()

    close_px = float(row.get("close", 0.0) or 0.0)
    m_vah = row.get("monthly_vah", np.nan)
    m_val = row.get("monthly_val", np.nan)
    mz_hit = bool(
        (bias == "LONG" and ((pd.notna(m_vah) and close_px > float(m_vah)) or bool(row.get("near_vah_support"))))
        or (bias == "SHORT" and ((pd.notna(m_val) and close_px < float(m_val)) or bool(row.get("near_30w_or_val_resist"))))
    )
    if mz_hit:
        score += 20

    fib_hit = bool(
        row.get("in_golden_pocket_long")
        or row.get("in_golden_pocket_short")
        or row.get("clear_air")
        or str(row.get("clear_air_tag", "")) == "CLEAR_AIR"
    )
    if fib_hit:
        score += 15

    vol_base_ok = bool(
        float(row.get("weekly_vol_ratio_4w", 0.0) or 0.0) >= 2.0
        or (pb_id in ("L2_GOLDEN_VAH_RETEST", "S2_BEAR_RALLY_REJECT") and float(row.get("pullback_vol_ratio_4w", 99.0) or 99.0) < 0.70)
        or (pb_id == "L3_STAGE2B_SQUEEZE" and float(row.get("up_down_vol_50d", 0.0) or 0.0) >= 1.2)
        or int(row.get("base_weeks", 0) or 0) >= 12
    )
    if vol_base_ok:
        score += 15

    # Guardrail Penalties (up to -45 pts)
    penalties: List[str] = []
    w_conf = str(row.get("weekly_confirm_status", "") or "").upper()
    if w_conf.startswith("UNCONFIRMED"):
        score -= 10
        penalties.append("UNCONFIRMED(-10)")
    ext_tag = str(row.get("extension_tag", "NORMAL") or "NORMAL").upper()
    if ext_tag in ("EXTENDED", "CLIMAX_OVERBOUGHT", "CAPITULATION_OVERSOLD", "CLIMAX_VAL_TRAP"):
        score -= 10
        penalties.append(f"{ext_tag}(-10)")
    if str(row.get("clear_air_tag", "")) == "OVERHEAD_SUPPLY":
        score -= 10
        penalties.append("OVERHEAD_SUPPLY(-10)")
    if bool(row.get("is_chop_zone", False)):
        score -= 15
        penalties.append("CHOP_ZONE(-15)")

    clamped_score = int(max(0, min(100, score)))
    pilot_cap = 0.5 if w_conf.startswith("UNCONFIRMED") else 1.0
    if bool(row.get("stage3_churn", False)):
        penalties.append("STAGE3_CHURN")
    if bool(row.get("sector_fib_wall", False)):
        penalties.append("SECTOR_FIB_WALL")
    if bool(row.get("climax_val_trap", False)):
        penalties.append("Short-Cover • Stage 1 Seed")
    guardrail_summary = ", ".join(penalties) if penalties else ("50% Pilot" if pilot_cap < 1.0 else "Clean")
    return {
        "confluence_score": clamped_score,
        "pilot_size_cap": pilot_cap,
        "guardrail_summary": guardrail_summary,
    }


def build_playbook_input_row(row_series: Dict[str, Any], enh: Dict[str, Any]) -> Dict[str, Any]:
    """Build normalized dict consumed by classify_swing_trigger & score_confluence_playbook."""
    d_state_d = str(row_series.get("Darvas_State_D", "") or "").upper()
    d_up_d = str(row_series.get("Darvas_Upgrade_Signal_D", "") or "").upper()
    bb_alert_d = str(row_series.get("BB_KC_Alert_D", "") or "").upper()
    bb_alert_1h = str(row_series.get("BB_KC_Alert_1H", "") or "").upper()

    broke_darvas_top = bool(row_series.get("Darvas_Any_Breakout", False)) or d_state_d in ("BREAKOUT", "BREAKOUT_LOW_VOL") or d_up_d in ("RETEST_HOLD_LONG", "DARVAS_TRAP_LONG")
    broke_darvas_bottom = bool(row_series.get("Darvas_Any_Breakdown", False)) or d_state_d in ("BREAKDOWN", "BREAKDOWN_LOW_VOL") or d_up_d in ("RETEST_HOLD_SHORT", "DARVAS_TRAP_SHORT")
    bb_kc_bull_fire = bool(row_series.get("BB_KC_Long_Fire_D", False)) or bb_alert_d == "BULL_SQUEEZE_FIRE" or bb_alert_1h == "BULL_SQUEEZE_FIRE"

    return {
        **enh,
        "sector_30w_regime": row_series.get("Sector_30W_Regime", enh["aligned_regime"]),
        "slope_state": row_series.get("Stock_30W_Slope", "FLAT"),
        "weekly_confirm_status": row_series.get("Weekly_Confirm_Status", "CONFIRMED_BULL"),
        "is_chop_zone": bool(row_series.get("Is_Chop_Zone", False)),
        "weekly_vah": row_series.get("Curr_W_VAH", row_series.get("Next_W_VAH", np.nan)),
        "up_down_vol_50d": float(row_series.get("UD_Vol_Ratio_50D", 1.0) or 1.0),
        "broke_darvas_top": broke_darvas_top,
        "broke_darvas_bottom": broke_darvas_bottom,
        "darvas_floor": row_series.get("Darvas_Bottom_D", row_series.get("Darvas_Bottom_1H", np.nan)),
        "darvas_bottom": row_series.get("Darvas_Bottom_D", row_series.get("Darvas_Bottom_1H", np.nan)),
        "bb_kc_bull_fire": bb_kc_bull_fire,
        "ema_20": row_series.get("Stage3_EMA20", np.nan),
        "broke_50ema_down": bool(enh.get("broke_50ema_down", False)) or bool(row_series.get("Stage3_Active", False)),
    }


def enrich_confluence_playbook_df(
    df: Optional[pd.DataFrame],
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    allow_early_dist_override: bool = False,
    sector_gates: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Enrich Screener V2 / snapshot DataFrame with Stan Weinstein, Playbook, 3-State Slope & Scoring columns."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    out = df.copy()
    d_cache = daily_cache if daily_cache is not None else {}
    s_gates = sector_gates if sector_gates is not None else {}
    if not s_gates:
        try:
            s_gates = dual_30w_sma_gatekeeper_engine.load_sector_gates_parquet()
        except Exception:
            s_gates = {}
    enriched_rows: List[Dict[str, Any]] = []

    def _resolve_t1_and_rr(close_v: float, stop_v: float, bias_v: str, rec_v: Dict[str, Any]) -> Tuple[float, float]:
        is_short = str(bias_v or "LONG").upper() == "SHORT"
        cand_t1_v = np.nan
        if pd.notna(close_v):
            for key_c in ("Ext_Target_1", "Fib_Target_1", "Weekly_Fib_Target_1", "Plan_T1"):
                raw_c = pd.to_numeric(rec_v.get(key_c, np.nan), errors="coerce")
                if pd.notna(raw_c) and np.isfinite(float(raw_c)):
                    val_c = float(raw_c)
                    # Only accept an external target strictly on the profitable side of Entry/Close
                    if (is_short and val_c < float(close_v)) or ((not is_short) and val_c > float(close_v)):
                        cand_t1_v = val_c
                        break
            if pd.isna(cand_t1_v):
                sh_1h = pd.to_numeric(rec_v.get("Swing_High_1H", np.nan), errors="coerce")
                sl_1h = pd.to_numeric(rec_v.get("Swing_Low_1H", np.nan), errors="coerce")
                if pd.notna(sh_1h) and pd.notna(sl_1h) and float(sh_1h) > float(sl_1h):
                    try:
                        from fibonacci_screener_v2 import project_option1_extension_targets
                        opt_t1, _ = project_option1_extension_targets(
                            float(sh_1h), float(sl_1h), float(close_v), is_bull=(not is_short)
                        )
                        if pd.notna(opt_t1):
                            if (is_short and float(opt_t1) < float(close_v)) or ((not is_short) and float(opt_t1) > float(close_v)):
                                cand_t1_v = float(opt_t1)
                    except Exception:
                        pass
        if pd.isna(cand_t1_v) and pd.notna(close_v) and pd.notna(stop_v):
            rk_v = max(0.05, abs(float(close_v) - float(stop_v)))
            cand_t1_v = float(close_v) - 2.0 * rk_v if is_short else float(close_v) + 2.0 * rk_v
        t1_out = round(float(cand_t1_v), 2) if pd.notna(cand_t1_v) else np.nan
        if pd.notna(close_v) and pd.notna(stop_v) and pd.notna(t1_out) and abs(float(close_v) - float(stop_v)) > 0:
            reward_v = (float(close_v) - float(t1_out)) if is_short else (float(t1_out) - float(close_v))
            rr_out = round(max(0.0, reward_v) / abs(float(close_v) - float(stop_v)), 2)
        else:
            rr_out = np.nan
        return t1_out, rr_out

    for _, row_s in out.iterrows():
        rec = row_s.to_dict()
        sym = str(rec.get("Symbol", rec.get("ticker", "")) or "").replace(".NS", "").strip().upper()
        df_d = d_cache.get(sym)
        if df_d is None or (isinstance(df_d, pd.DataFrame) and df_d.empty):
            try:
                import parquet_store_engine
                df_d = parquet_store_engine.load_ticker_history_lazy(sym, engine="polars", allow_1d_fallback=True)
            except Exception:
                df_d = None

        enh = compute_weinstein_enhancements(df_d, row_dict=rec)
        sector_name = str(rec.get("Parent_Sector", rec.get("sector", "UNKNOWN")) or "UNKNOWN")
        sec_info = s_gates.get(sector_name, {}) if isinstance(s_gates, dict) else {}
        sec_fib_wall = bool(rec.get("Sector_Fib_Wall", sec_info.get("sector_fib_wall", False)))
        sec_peers_vah_pct = pd.to_numeric(
            rec.get("Peers_Above_VAH%", sec_info.get("sector_peers_above_vah_pct", np.nan)),
            errors="coerce",
        )

        pb_input = build_playbook_input_row(rec, enh)
        pb_input["sector_fib_wall"] = sec_fib_wall
        pb_input["sector_peers_above_vah_pct"] = float(sec_peers_vah_pct) if pd.notna(sec_peers_vah_pct) else np.nan
        pb_res = classify_swing_trigger(pb_input, allow_early_dist_override=allow_early_dist_override)
        sc_res = score_confluence_playbook(pb_input, pb_res)

        # Precompute live S3 Climax -> 50 EMA override candidate metadata so the UI toggle filters instantaneously
        pb_s3 = classify_swing_trigger(pb_input, allow_early_dist_override=True) if pb_res is None else None
        s3_eligible = bool(pb_s3 is not None and pb_s3.get("playbook") == "S3_CLIMAX_50EMA_BREAK")
        s3_sc_res = score_confluence_playbook(pb_input, pb_s3) if s3_eligible else None

        close_px = float(enh["close"]) if pd.notna(enh["close"]) else np.nan
        pb_id = pb_res["playbook"] if pb_res else None
        bias = pb_res["bias"] if pb_res else ("SHORT" if enh["aligned_regime"] == "BEAR" else "LONG")
        stop_px = pb_res["stop"] if pb_res else nudge_round_number_stop(
            rec.get("Plan_SL", close_px * (1.02 if bias == "SHORT" else 0.98)),
            bias=bias,
        )
        t1_raw, _ = _resolve_t1_and_rr(close_px, stop_px, bias, rec)
        vp_obst = enh.get("nearest_virgin_poc_below") if str(bias).upper() == "SHORT" else enh.get("nearest_virgin_poc_above")
        rr_gate = evaluate_rr_gate_with_mz_fib(
            close=close_px,
            structural_stop=stop_px,
            fib_1272_target=t1_raw,
            nearest_virgin_poc=vp_obst,
            bias=bias,
            min_rr=2.0,
        )
        t1_px = rr_gate["effective_target"]
        rr_val = rr_gate["rr_ratio"]
        passes_rr_gate = bool(rr_gate["passes_rr_gate"])

        if s3_eligible and pb_s3 is not None and s3_sc_res is not None:
            s3_stop = float(pb_s3["stop"])
            s3_t1_raw, _ = _resolve_t1_and_rr(close_px, s3_stop, "SHORT", rec)
            s3_rr_gate = evaluate_rr_gate_with_mz_fib(
                close=close_px,
                structural_stop=s3_stop,
                fib_1272_target=s3_t1_raw,
                nearest_virgin_poc=enh.get("nearest_virgin_poc_below"),
                bias="SHORT",
                min_rr=2.0,
            )
            s3_t1 = s3_rr_gate["effective_target"]
            s3_rr = s3_rr_gate["rr_ratio"]
            s3_score = int(s3_sc_res["confluence_score"])
            s3_guard = str(s3_sc_res["guardrail_summary"])
        else:
            s3_stop, s3_t1, s3_rr, s3_score, s3_guard = np.nan, np.nan, np.nan, np.nan, ""

        # Three-state 30W SMA slope states & badges for BOTH Sector and Stock (Spec Sec 5.1)
        stk_slope_st = str(rec.get("Stock_30W_Slope", "") or "").upper()
        stk_slope_pct = pd.to_numeric(rec.get("Stock_30W_Slope%", np.nan), errors="coerce")
        if stk_slope_st not in ("RISING", "FLAT", "FALLING") or pd.isna(stk_slope_pct):
            try:
                d_norm = _normalize_daily_ohlcv(df_d)
                if not d_norm.empty:
                    w_close = d_norm["Close"].resample("W-FRI").last()
                    s30_cls = classify_30w_slope(w_close.rolling(30).mean())
                    if stk_slope_st not in ("RISING", "FLAT", "FALLING"):
                        stk_slope_st = str(s30_cls["slope_state"])
                    if pd.isna(stk_slope_pct):
                        stk_slope_pct = s30_cls["slope_4w_pct"]
            except Exception:
                pass
        if stk_slope_st not in ("RISING", "FLAT", "FALLING"):
            stk_slope_st = "FLAT"
        stk_slope_pct_f = round(float(stk_slope_pct), 2) if pd.notna(stk_slope_pct) else np.nan
        stk_slope_badge = str(
            rec.get("stock_slope_badge")
            or dual_30w_sma_gatekeeper_engine.format_30w_slope_badge(stk_slope_st, stk_slope_pct_f)
        )

        sec_slope_st = str(rec.get("Sector_30W_Slope", sec_info.get("slope", "")) or "").upper()
        sec_slope_pct = pd.to_numeric(rec.get("Sector_30W_Slope%", sec_info.get("slope_pct", np.nan)), errors="coerce")
        if sec_slope_st not in ("RISING", "FLAT", "FALLING"):
            sec_reg_u = str(rec.get("Sector_30W_Regime", sec_info.get("regime", "")) or "").upper()
            sec_slope_st = "RISING" if sec_reg_u == "BULL" else ("FALLING" if sec_reg_u == "BEAR" else "FLAT")
        sec_slope_pct_f = round(float(sec_slope_pct), 2) if pd.notna(sec_slope_pct) else np.nan
        sec_slope_badge = str(
            rec.get("sector_slope_badge")
            or dual_30w_sma_gatekeeper_engine.format_30w_slope_badge(sec_slope_st, sec_slope_pct_f)
        )

        enriched_rows.append({
            "ticker": sym,
            "sector": sector_name,
            "playbook": pb_id,
            "bias": bias if pb_id else str(rec.get("Master_Direction", "LONG" if enh["aligned_regime"] == "BULL" else ("SHORT" if enh["aligned_regime"] == "BEAR" else "NEUTRAL"))),
            "confluence_score": sc_res["confluence_score"],
            "sub_stage": enh["sub_stage"],
            "extension_tag": enh["extension_tag"],
            "climax_val_trap": bool(enh.get("climax_val_trap", False)),
            "seed_stage1_watchlist": bool(enh.get("seed_stage1_watchlist", False)),
            "clear_air_tag": enh["clear_air_tag"],
            "clear_air": enh["clear_air"],
            "overhead_pct": enh["overhead_pct"],
            "nearest_virgin_poc": vp_obst,
            "passes_rr_gate": passes_rr_gate,
            "sector_fib_wall": sec_fib_wall,
            "sector_peers_above_vah_pct": round(float(sec_peers_vah_pct), 1) if pd.notna(sec_peers_vah_pct) else np.nan,
            "base_weeks": enh["base_weeks"],
            "base_quality_tag": enh["base_quality_tag"],
            "solid_base_coil": enh["solid_base_coil"],
            "weekly_vol_ratio_4w": enh["weekly_vol_ratio_4w"],
            "stage3_churn": enh["stage3_churn"],
            "stage3_vah_rejection": enh["stage3_vah_rejection"],
            "stage2_golden_retest": enh["stage2_golden_retest"],
            "stock_dist_30w_pct": rec.get("Stock_30W_Dist%", np.nan),
            "ext_atr": enh["ext_atr"],
            "abs_ext_atr": enh["abs_ext_atr"],
            "close": close_px,
            "structural_stop": stop_px,
            "target_1": t1_px,
            "rr_ratio": rr_val,
            "weekly_confirm_status": pb_input["weekly_confirm_status"],
            "guardrail_summary": sc_res["guardrail_summary"],
            "pilot_size_cap": sc_res["pilot_size_cap"],
            "stock_slope_state": stk_slope_st,
            "stock_slope_4w_pct": stk_slope_pct_f,
            "stock_slope_badge": stk_slope_badge,
            "Stock_30W_Slope": stk_slope_st,
            "Stock_30W_Slope%": stk_slope_pct_f,
            "sector_slope_state": sec_slope_st,
            "sector_slope_4w_pct": sec_slope_pct_f,
            "sector_slope_badge": sec_slope_badge,
            "Sector_30W_Slope": sec_slope_st,
            "Sector_30W_Slope%": sec_slope_pct_f,
            "s3_override_eligible": s3_eligible,
            "s3_override_score": s3_score,
            "s3_override_stop": s3_stop,
            "s3_override_target_1": s3_t1,
            "s3_override_rr": s3_rr,
            "s3_override_guardrail": s3_guard,
            "_playbook_v2": True,
            "Playbook_Tag": PLAYBOOK_LABELS.get(pb_id, "None") if pb_id else "None",
            "Playbook_Score": sc_res["confluence_score"],
            "Clear_Air_Tag": enh["clear_air_tag"],
            "Sub_Stage": enh["sub_stage"],
            "Stage1_Base_Weeks": enh["base_weeks"],
            "Stage3_Churn_Flag": enh["stage3_churn"],
        })

    enr_df = pd.DataFrame(enriched_rows, index=out.index)
    for col in enr_df.columns:
        out[col] = enr_df[col]
    return out


def build_dual_direction_confluence_universe(
    symbols: List[str],
    base_df: Optional[pd.DataFrame],
    daily_map: Optional[Dict[str, pd.DataFrame]] = None,
    sector_gates: Optional[Dict[str, Dict[str, Any]]] = None,
    lot_sizes: Optional[Dict[str, int]] = None,
    max_risk_inr: float = 25000.0,
    allow_early_dist_override: bool = False,
) -> pd.DataFrame:
    """Build combined Long + Falling/Short Confluence candidate table without Stage 0 single-side exclusion."""
    from sector_rotation_engine import STOCK_SECTOR_MAP
    import darvas_box_engine
    import bb_kc_squeeze_momentum_engine
    import stage3_52w_high_50ema_short_engine

    base = base_df.copy() if (base_df is not None and not base_df.empty) else pd.DataFrame()
    d_map = daily_map or {}
    s_gates = sector_gates or {}
    if not s_gates:
        try:
            s_gates = dual_30w_sma_gatekeeper_engine.load_sector_gates_parquet()
        except Exception:
            s_gates = {}

    # Backfill slope badges / S3 metadata / updated extension rules on pre-loaded snapshot rows
    if not base.empty and (
        "sector_slope_badge" not in base.columns
        or "stock_slope_badge" not in base.columns
        or "s3_override_eligible" not in base.columns
        or "_playbook_v2" not in base.columns
    ):
        base = enrich_confluence_playbook_df(
            base,
            daily_cache=d_map,
            allow_early_dist_override=allow_early_dist_override,
            sector_gates=s_gates,
        )

    existing_syms = set()
    if not base.empty:
        sym_col = "Symbol" if "Symbol" in base.columns else ("ticker" if "ticker" in base.columns else None)
        if sym_col:
            existing_syms = set(base[sym_col].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper())

    extra_rows: List[Dict[str, Any]] = []
    for raw_s in (symbols or []):
        sym = str(raw_s or "").replace(".NS", "").strip().upper()
        if not sym or sym in existing_syms:
            continue
        df_d = d_map.get(sym)
        if df_d is None or (isinstance(df_d, pd.DataFrame) and df_d.empty):
            continue
        d_norm = _normalize_daily_ohlcv(df_d)
        if d_norm.empty or len(d_norm) < 30:
            continue

        gate = dual_30w_sma_gatekeeper_engine.check_stage0_stock_gate(
            symbol=sym,
            df_daily=d_norm,
            sector_gates=s_gates,
            primary_regime="Off (Show All Stocks)",
            strict_sector_stock_align=False,
            require_slope=True,
            bypass_30w_early_dist=True,
        )

        curr_px = float(d_norm["Close"].iloc[-1])
        d_state = "NONE"
        d_upg = "NONE"
        d_floor = np.nan
        try:
            d_box = darvas_box_engine.enrich_darvas_upgrades(darvas_box_engine.compute_darvas_box(d_norm))
            d_snap = darvas_box_engine.extract_latest_darvas_snapshot(d_box)
            d_state = str(d_snap.get("darvas_state", "NONE") or "NONE").upper()
            d_upg = str(d_snap.get("darvas_upgrade_signal", "NONE") or "NONE").upper()
            d_floor = d_snap.get("darvas_bottom", np.nan)
        except Exception:
            pass

        bb_long_fire = False
        bb_alert_d = "NONE"
        try:
            sq_snap = bb_kc_squeeze_momentum_engine.extract_latest_snapshot(
                bb_kc_squeeze_momentum_engine.compute_bb_kc_squeeze(d_norm)
            )
            bb_long_fire = bool(sq_snap.get("long_fire", False))
            bb_alert_d = str(sq_snap.get("alert_trigger", "NONE") or "NONE").upper()
        except Exception:
            pass

        s3_active = False
        s3_ema20 = np.nan
        try:
            s3_snap = stage3_52w_high_50ema_short_engine.evaluate_stage3_snapshot(d_norm)
            s3_active = bool(s3_snap.get("stage3_active", False))
            s3_ema20 = s3_snap.get("stage3_ema20", np.nan)
        except Exception:
            pass

        lot_sz = int((lot_sizes or {}).get(sym, 0) or 0)
        extra_rows.append({
            "Symbol": sym,
            "LTP": round(curr_px, 2),
            "Parent_Sector": gate.get("parent_sector", STOCK_SECTOR_MAP.get(sym, "UNKNOWN")),
            "Aligned_Regime": gate.get("aligned_regime", "NEUTRAL"),
            "Stock_30W_SMA": gate.get("stock_30w_sma", np.nan),
            "Stock_30W_Dist%": gate.get("stock_30w_dist_pct", np.nan),
            "Stock_ATR_14": gate.get("atr_14", np.nan),
            "Stock_30W_ATR_Mult": gate.get("stock_30w_atr_mult", np.nan),
            "Stock_30W_Slope": gate.get("slope", "FLAT"),
            "Stock_30W_Slope%": gate.get("stock_30w_slope_pct", np.nan),
            "stock_slope_badge": gate.get("stock_slope_badge", "Flat (N/A)"),
            "Sector_30W_Regime": gate.get("sector_30w_regime", "NEUTRAL"),
            "Sector_30W_Dist%": gate.get("sector_30w_dist_pct", np.nan),
            "Sector_30W_ATR_Mult": gate.get("sector_30w_atr_mult", np.nan),
            "Sector_30W_Slope": gate.get("sector_30w_slope", "FLAT"),
            "Sector_30W_Slope%": gate.get("sector_30w_slope_pct", np.nan),
            "sector_slope_badge": gate.get("sector_slope_badge", "Flat (N/A)"),
            "Weekly_Confirm_Status": gate.get("weekly_confirm_status", "UNCONFIRMED"),
            "Is_Chop_Zone": bool(gate.get("is_chop_zone", False)),
            "Weeks_Since_30W_Cross": int(gate.get("weeks_since_30w_cross", 0) or 0),
            "UD_Vol_Ratio_50D": gate.get("ud_vol_ratio_50d", 1.0),
            "Darvas_State_D": d_state,
            "Darvas_Upgrade_Signal_D": d_upg,
            "Darvas_Bottom_D": d_floor,
            "Darvas_Any_Breakout": d_state in ("BREAKOUT", "BREAKOUT_LOW_VOL") or d_upg in ("RETEST_HOLD_LONG", "DARVAS_TRAP_LONG"),
            "Darvas_Any_Breakdown": d_state in ("BREAKDOWN", "BREAKDOWN_LOW_VOL") or d_upg in ("RETEST_HOLD_SHORT", "DARVAS_TRAP_SHORT"),
            "BB_KC_Long_Fire_D": bb_long_fire,
            "BB_KC_Alert_D": bb_alert_d,
            "Stage3_Active": s3_active,
            "Stage3_EMA20": s3_ema20,
            "Lot_Size": lot_sz,
            "Contract_Series": "CURRENT_MONTH",
            "Recommended_Lots": 1 if lot_sz > 0 else 0,
            "Sizing_Status": "50%_PILOT" if str(gate.get("weekly_confirm_status", "")).startswith("UNCONFIRMED") else "OK",
            "Risk_Per_Lot_INR": round(float(max_risk_inr) * 0.25, 2) if lot_sz > 0 else 0.0,
        })

    if not extra_rows:
        return base

    extra_df = enrich_confluence_playbook_df(
        pd.DataFrame(extra_rows),
        daily_cache=d_map,
        allow_early_dist_override=allow_early_dist_override,
        sector_gates=s_gates,
    )
    if base.empty:
        return extra_df
    return pd.concat([base, extra_df], ignore_index=True, sort=False)
