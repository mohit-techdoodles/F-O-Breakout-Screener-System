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


PLAYBOOK_LABELS: Dict[str, str] = {
    "L1_STAGE2A_LAUNCH": "L1: Stage 2A Launch",
    "L2_GOLDEN_VAH_RETEST": "L2: Golden VAH Retest",
    "L3_STAGE2B_SQUEEZE": "L3: Stage 2B Squeeze",
    "S1_STAGE4A_TRAPDOOR": "S1: Stage 4A Trapdoor",
    "S2_BEAR_RALLY_REJECT": "S2: Bear Rally Reject",
    "S3_CLIMAX_50EMA_BREAK": "S3: Climax 50EMA Break",
}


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
    """Derive Monthly, Prior-Monthly, Yearly VAH/VAL/POC & overhead Quarterly/Yearly Virgin POCs."""
    out: Dict[str, Any] = {
        "monthly_vah": np.nan,
        "monthly_val": np.nan,
        "monthly_poc": np.nan,
        "prev_monthly_vah": np.nan,
        "prev_monthly_val": np.nan,
        "yearly_vah": np.nan,
        "solid_base_coil": False,
        "virgin_pocs_above": [],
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
    if prev_years:
        y_df = df_d[df_d.index.to_period("Y") == prev_years[-1]]
        yvah, _, ypoc = _compute_period_value_area(y_df)
        out["yearly_vah"] = yvah
        after_y = df_d[df_d.index > y_df.index[-1]]
        if pd.notna(ypoc) and ypoc > curr_px and not after_y.empty:
            touched = ((after_y["Low"] <= ypoc) & (after_y["High"] >= ypoc)).any()
            if not touched:
                virgin_above.append(float(ypoc))

    curr_q = df_d.index[-1].to_period("Q")
    prev_qs = sorted({p for p in df_d.index.to_period("Q") if p < curr_q})
    for qp in prev_qs[-4:]:
        q_df = df_d[df_d.index.to_period("Q") == qp]
        _, _, qpoc = _compute_period_value_area(q_df)
        after_q = df_d[df_d.index > q_df.index[-1]]
        if pd.notna(qpoc) and qpoc > curr_px and not after_q.empty:
            touched = ((after_q["Low"] <= qpoc) & (after_q["High"] >= qpoc)).any()
            if not touched:
                virgin_above.append(float(qpoc))

    out["virgin_pocs_above"] = sorted(set(round(v, 2) for v in virgin_above))
    return out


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
        "pullback_vol_ratio_4w": 1.0,
        "bounce_vol_ratio_4w": 1.0,
        "base_weeks": 0,
        "base_quality_tag": "SHALLOW_BASE",
        "base_low": np.nan,
        "solid_base_coil": False,
        "sub_stage": "2B" if aligned_regime == "BULL" else ("4B" if aligned_regime == "BEAR" else "N/A"),
        "extension_tag": "NORMAL",
        "ext_atr": float(r.get("Stock_30W_ATR_Mult", 0.0) or 0.0) if pd.notna(r.get("Stock_30W_ATR_Mult", np.nan)) else 0.0,
        "abs_ext_atr": abs(float(r.get("Stock_30W_ATR_Mult", 0.0) or 0.0)) if pd.notna(r.get("Stock_30W_ATR_Mult", np.nan)) else 0.0,
        "monthly_vah": np.nan,
        "monthly_val": np.nan,
        "monthly_poc": np.nan,
        "yearly_vah": np.nan,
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
        curr_w_vol = float(w_vols.iloc[-1]) * (5.0 / min(5, days_in_curr_wk))
        prior_4w_vol = float(w_vols.iloc[-5:-1].mean()) if len(w_vols) >= 5 else float(w_vols.iloc[:-1].mean())
        weekly_vol_ratio_4w = round(curr_w_vol / max(prior_4w_vol, 1.0), 2)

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
        base_weeks = 0
        base_low = round(float(df_d["Low"].tail(20).min()), 2)
        base_quality_tag = "SHALLOW_BASE"
        higher_low_stop = base_low
        stage3_churn = False

    # Money Zone Levels (Monthly, Yearly VAH, Quarterly/Yearly Virgin POCs)
    mz = _compute_money_zone_levels(df_d, curr_px)
    m_vah = mz["monthly_vah"]
    m_val = mz["monthly_val"]
    m_poc = mz["monthly_poc"]
    y_vah = mz["yearly_vah"]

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

    # Rule 4: Sub-Stage & Extension Tags
    ext_atr = float(r.get("Stock_30W_ATR_Mult", 0.0) or 0.0) if pd.notna(r.get("Stock_30W_ATR_Mult", np.nan)) else 0.0
    dist_30w = float(r.get("Stock_30W_Dist%", 0.0) or 0.0) if pd.notna(r.get("Stock_30W_Dist%", np.nan)) else 0.0
    w_since = int(r.get("Weeks_Since_30W_Cross", 0) or 0)

    if ext_atr >= 3.0 or dist_30w >= 25.0:
        extension_tag = "CLIMAX_OVERBOUGHT"
    elif ext_atr <= -3.0 or dist_30w <= -25.0:
        extension_tag = "CAPITULATION_OVERSOLD"
    elif abs(ext_atr) >= 2.0 or abs(dist_30w) >= 20.0:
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

    return {
        "aligned_regime": aligned_regime,
        "close": round(d_close, 2),
        "clear_air_tag": clear_air_tag,
        "clear_air": clear_air_tag == "CLEAR_AIR",
        "overhead_pct": overhead_pct,
        "weekly_vol_ratio_4w": weekly_vol_ratio_4w,
        "pullback_vol_ratio_4w": weekly_vol_ratio_4w,
        "bounce_vol_ratio_4w": weekly_vol_ratio_4w,
        "base_weeks": int(base_weeks),
        "base_quality_tag": base_quality_tag,
        "base_low": base_low,
        "solid_base_coil": bool(mz["solid_base_coil"]),
        "sub_stage": sub_stage,
        "extension_tag": extension_tag,
        "ext_atr": round(ext_atr, 2),
        "abs_ext_atr": round(abs(ext_atr), 2),
        "monthly_vah": m_vah,
        "monthly_val": m_val,
        "monthly_poc": m_poc,
        "yearly_vah": y_vah,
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

    if regime == "BEAR" and ext_tag != "CAPITULATION_OVERSOLD":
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
    if ext_tag in ("EXTENDED", "CLIMAX_OVERBOUGHT", "CAPITULATION_OVERSOLD"):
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
) -> pd.DataFrame:
    """Enrich Screener V2 / snapshot DataFrame with Stan Weinstein, Playbook & Scoring columns."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    out = df.copy()
    d_cache = daily_cache if daily_cache is not None else {}
    enriched_rows: List[Dict[str, Any]] = []

    for _, row_s in out.iterrows():
        rec = row_s.to_dict()
        sym = str(rec.get("Symbol", rec.get("ticker", "")) or "").replace(".NS", "").strip().upper()
        df_d = d_cache.get(sym)
        if (df_d is None or (isinstance(df_d, pd.DataFrame) and df_d.empty)):
            try:
                import parquet_store_engine
                df_d = parquet_store_engine.load_ticker_history_lazy(sym, engine="polars", allow_1d_fallback=True)
            except Exception:
                df_d = None

        enh = compute_weinstein_enhancements(df_d, row_dict=rec)
        pb_input = build_playbook_input_row(rec, enh)
        pb_res = classify_swing_trigger(pb_input, allow_early_dist_override=allow_early_dist_override)
        sc_res = score_confluence_playbook(pb_input, pb_res)

        close_px = float(enh["close"]) if pd.notna(enh["close"]) else np.nan
        pb_id = pb_res["playbook"] if pb_res else None
        bias = pb_res["bias"] if pb_res else ("SHORT" if enh["aligned_regime"] == "BEAR" else "LONG")
        stop_px = pb_res["stop"] if pb_res else nudge_round_number_stop(
            rec.get("Plan_SL", close_px * (1.02 if bias == "SHORT" else 0.98)),
            bias=bias,
        )

        # Resolve T1 (1.272 Fib extension fallback or risk multiple) & R:R ratio cleanly
        cand_t1 = rec.get("Ext_Target_1", rec.get("Fib_Target_1", rec.get("Plan_T1", np.nan)))
        if pd.isna(cand_t1) and pd.notna(close_px) and pd.notna(stop_px):
            rk = max(0.05, abs(close_px - stop_px))
            cand_t1 = close_px - 2.0 * rk if bias == "SHORT" else close_px + 2.0 * rk
        t1_px = round(float(cand_t1), 2) if pd.notna(cand_t1) else np.nan

        if pd.notna(close_px) and pd.notna(stop_px) and pd.notna(t1_px) and abs(close_px - stop_px) > 0:
            rr_val = round(abs(t1_px - close_px) / abs(close_px - stop_px), 2)
        else:
            rr_val = np.nan

        enriched_rows.append({
            "ticker": sym,
            "sector": str(rec.get("Parent_Sector", rec.get("sector", "UNKNOWN")) or "UNKNOWN"),
            "playbook": pb_id,
            "bias": bias if pb_id else str(rec.get("Master_Direction", "LONG" if enh["aligned_regime"] == "BULL" else ("SHORT" if enh["aligned_regime"] == "BEAR" else "NEUTRAL"))),
            "confluence_score": sc_res["confluence_score"],
            "sub_stage": enh["sub_stage"],
            "extension_tag": enh["extension_tag"],
            "clear_air_tag": enh["clear_air_tag"],
            "clear_air": enh["clear_air"],
            "overhead_pct": enh["overhead_pct"],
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
