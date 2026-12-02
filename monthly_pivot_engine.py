"""
Monthly Pivot & Macro S1/S2/R1/R2 Level Engine
File: monthly_pivot_engine.py

Calculates:
1. Active Monthly Floor Pivots (PP, R1, R2, R3, S1, S2, S3) & optional Camarilla (H3, H4, L3, L4)
   strictly from the prior completed month (zero look-ahead bias).
2. Previous Historical Month's Pivots (Last Month PP, R1, R2, S1, S2) & Ascending/Descending Trend.
3. Projected Forward Next-Month Pivots (Next Month PP, R1, R2, S1, S2 & CPR Width%) from MTD bars.
4. Option A Live Triggers: Daily/current candle touch, bounce, cross, or rejection at
   Monthly S1 (including Last Month S1), Monthly Pivot (PP), Monthly R1, and Next-Month Notify flags.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes OHLCV column names and flattens MultiIndex if present."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        col_map = {}
        for c in df.columns:
            for level in c:
                if str(level).strip().capitalize() in ["Open", "High", "Low", "Close", "Volume"]:
                    col_map[c] = str(level).strip().capitalize()
                    break
        df.columns = [col_map.get(c, str(c[0])) for c in df.columns]
    df.columns = [c.capitalize() if c.lower() in ["open", "high", "low", "close", "volume"] else c for c in df.columns]
    return df


def _compute_floor_pivot_dict(h: float, l: float, c: float) -> Dict[str, float]:
    """Shared Floor & Camarilla Pivot formula helper for any OHLC bar."""
    rng = h - l
    pp = (h + l + c) / 3.0
    r1 = (2.0 * pp) - l
    s1 = (2.0 * pp) - h
    r2 = pp + rng
    s2 = pp - rng
    r3 = h + (2.0 * (pp - l))
    s3 = l - (2.0 * (h - pp))

    cam_h3 = c + (rng * 1.1 / 4.0)
    cam_h4 = c + (rng * 1.1 / 2.0)
    cam_l3 = c - (rng * 1.1 / 4.0)
    cam_l4 = c - (rng * 1.1 / 2.0)

    bc = (h + l) / 2.0
    tc = (pp - bc) + pp
    cpr_width_pct = (abs(tc - bc) / pp) * 100.0 if pp > 0 else 0.0

    return {
        "PP": round(pp, 2),
        "R1": round(r1, 2),
        "R2": round(r2, 2),
        "R3": round(r3, 2),
        "S1": round(s1, 2),
        "S2": round(s2, 2),
        "S3": round(s3, 2),
        "Cam_H3": round(cam_h3, 2),
        "Cam_H4": round(cam_h4, 2),
        "Cam_L3": round(cam_l3, 2),
        "Cam_L4": round(cam_l4, 2),
        "CPR_Top": round(max(tc, bc), 2),
        "CPR_Bottom": round(min(tc, bc), 2),
        "CPR_Width%": round(cpr_width_pct, 3),
    }


def _resample_monthly_bars(df_d: pd.DataFrame) -> pd.DataFrame:
    """Resamples clean daily DataFrame to monthly OHLC bars."""
    try:
        return df_d.resample("ME").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
        }).dropna()
    except Exception:
        return df_d.resample("M").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
        }).dropna()


def calculate_monthly_pivots(
    df_d: pd.DataFrame,
    target_date: Optional[pd.Timestamp] = None
) -> Optional[Dict[str, Any]]:
    """
    Computes:
      1) Active Monthly Pivots strictly from prior completed month (M-1).
      2) Historical Previous Month Pivots (M-2) for Ascending/Descending comparison.
      3) Forward Projected Next-Month Pivots from current MTD bars (M).
    """
    if df_d is None or df_d.empty:
        return None

    df_d = standardize_columns(df_d.copy())
    if df_d.index.tz is not None:
        df_d.index = df_d.index.tz_localize(None)

    ref_date = target_date if target_date is not None else pd.Timestamp.now()
    if hasattr(ref_date, "tz") and ref_date.tz is not None:
        ref_date = ref_date.tz_localize(None)

    target_month_period = ref_date.to_period("M")
    monthly_all = _resample_monthly_bars(df_d)
    completed = monthly_all[monthly_all.index.to_period("M") < target_month_period]

    if completed.empty:
        return None

    # Active Month Pivots (calculated from M-1 completed month)
    pm = completed.iloc[-1]
    pm_h, pm_l, pm_c, pm_o = float(pm["High"]), float(pm["Low"]), float(pm["Close"]), float(pm["Open"])
    active = _compute_floor_pivot_dict(pm_h, pm_l, pm_c)
    month_label = completed.index[-1].strftime("%B %Y")

    out: Dict[str, Any] = {
        "Month_Label": month_label,
        "Prev_M_Open": pm_o,
        "Prev_M_High": pm_h,
        "Prev_M_Low": pm_l,
        "Prev_M_Close": pm_c,
        "Prev_M_Range": pm_h - pm_l,
        "Monthly_PP": active["PP"],
        "Monthly_R1": active["R1"],
        "Monthly_R2": active["R2"],
        "Monthly_R3": active["R3"],
        "Monthly_S1": active["S1"],
        "Monthly_S2": active["S2"],
        "Monthly_S3": active["S3"],
        "Monthly_Cam_H3": active["Cam_H3"],
        "Monthly_Cam_H4": active["Cam_H4"],
        "Monthly_Cam_L3": active["Cam_L3"],
        "Monthly_Cam_L4": active["Cam_L4"],
        "Monthly_CPR_Top": active["CPR_Top"],
        "Monthly_CPR_Bottom": active["CPR_Bottom"],
        "Monthly_CPR_Width%": active["CPR_Width%"],
    }

    # Historical Previous Month Pivots (M-2 -> "Last Month's R1, R2, S1, S2")
    if len(completed) >= 2:
        pm2 = completed.iloc[-2]
        prev_piv = _compute_floor_pivot_dict(float(pm2["High"]), float(pm2["Low"]), float(pm2["Close"]))
        prev_label = completed.index[-2].strftime("%B %Y")
        out.update({
            "Prev_Month_Label": prev_label,
            "Prev_Monthly_PP": prev_piv["PP"],
            "Prev_Monthly_R1": prev_piv["R1"],
            "Prev_Monthly_R2": prev_piv["R2"],
            "Prev_Monthly_S1": prev_piv["S1"],
            "Prev_Monthly_S2": prev_piv["S2"],
        })
        if active["PP"] > prev_piv["PP"] and active["S1"] >= prev_piv["S1"]:
            out["Monthly_Pivot_Trend"] = "📈 Ascending Pivots"
        elif active["PP"] < prev_piv["PP"] and active["R1"] <= prev_piv["R1"]:
            out["Monthly_Pivot_Trend"] = "📉 Descending Pivots"
        else:
            out["Monthly_Pivot_Trend"] = "⚖️ Inside / Mixed"
    else:
        out.update({
            "Prev_Month_Label": "N/A",
            "Prev_Monthly_PP": np.nan,
            "Prev_Monthly_R1": np.nan,
            "Prev_Monthly_R2": np.nan,
            "Prev_Monthly_S1": np.nan,
            "Prev_Monthly_S2": np.nan,
            "Monthly_Pivot_Trend": "N/A",
        })

    # Forward Projected Next-Month Pivots (from current active month-to-date bars)
    curr_mtd = df_d[df_d.index.to_period("M") == target_month_period]
    if not curr_mtd.empty:
        mtd_h = float(curr_mtd["High"].max())
        mtd_l = float(curr_mtd["Low"].min())
        mtd_c = float(curr_mtd["Close"].iloc[-1])
        nxt = _compute_floor_pivot_dict(mtd_h, mtd_l, mtd_c)
        next_month_ts = (target_month_period + 1).to_timestamp()
        next_label = f"{next_month_ts.strftime('%B %Y')} (Projected)"
        if nxt["PP"] > active["PP"]:
            nxt_trend = "📈 Higher Next-Month Pivot"
        elif nxt["PP"] < active["PP"]:
            nxt_trend = "📉 Lower Next-Month Pivot"
        else:
            nxt_trend = "⚖️ Flat Next-Month Pivot"

        out.update({
            "Next_Month_Label": next_label,
            "Next_Month_PP": nxt["PP"],
            "Next_Month_R1": nxt["R1"],
            "Next_Month_R2": nxt["R2"],
            "Next_Month_S1": nxt["S1"],
            "Next_Month_S2": nxt["S2"],
            "Next_Month_CPR_Width%": nxt["CPR_Width%"],
            "Next_Month_Trend": nxt_trend,
        })
    else:
        out.update({
            "Next_Month_Label": "N/A",
            "Next_Month_PP": np.nan,
            "Next_Month_R1": np.nan,
            "Next_Month_R2": np.nan,
            "Next_Month_S1": np.nan,
            "Next_Month_S2": np.nan,
            "Next_Month_CPR_Width%": np.nan,
            "Next_Month_Trend": "N/A",
        })

    return out


def _detect_option_a_triggers(
    curr_high: float,
    curr_low: float,
    curr_close: float,
    prev_close: Optional[float],
    pp: float,
    r1: float,
    s1: float,
    prev_s1: float,
    tol_pct: float,
) -> Dict[str, Any]:
    """
    Option A Live Triggers: Daily/current candle touch, bounce, cross, or rejection
    at Monthly S1 (active & previous month), Monthly Pivot (PP), and Monthly R1.
    """
    signals: List[str] = []
    s1_trig = False
    pp_trig = False
    r1_trig = False

    # 1. Monthly S1 Triggers
    if curr_low <= s1 * (1.0 + tol_pct) and curr_close > s1:
        signals.append("🟢 Monthly S1 Support Bounce")
        s1_trig = True
    elif prev_close is not None and prev_close >= s1 and curr_close < s1:
        signals.append("🔻 Monthly S1 Cross Below")
        s1_trig = True
    elif abs(curr_close - s1) / s1 <= tol_pct:
        signals.append("🟡 Testing Monthly S1")
        s1_trig = True

    if pd.notna(prev_s1) and prev_s1 > 0:
        if curr_low <= prev_s1 * (1.0 + tol_pct) and curr_close > prev_s1:
            signals.append("🔵 Last Month S1 Reclaim/Bounce")
            s1_trig = True
        elif abs(curr_close - prev_s1) / prev_s1 <= tol_pct:
            signals.append("🔵 Testing Last Month S1")
            s1_trig = True

    # 2. Monthly Pivot (PP) Triggers
    if prev_close is not None and prev_close <= pp and curr_close > pp:
        signals.append("🚀 Monthly Pivot Cross Above")
        pp_trig = True
    elif prev_close is not None and prev_close >= pp and curr_close < pp:
        signals.append("⚠️ Monthly Pivot Cross Below")
        pp_trig = True
    elif curr_low <= pp * (1.0 + tol_pct) and curr_close > pp:
        signals.append("📌 Monthly Pivot Bounce")
        pp_trig = True
    elif abs(curr_close - pp) / pp <= tol_pct:
        signals.append("📌 At Monthly Pivot")
        pp_trig = True

    # 3. Monthly R1 Triggers
    if prev_close is not None and prev_close <= r1 and curr_close > r1:
        signals.append("🚀 Monthly R1 Breakout Cross")
        r1_trig = True
    elif curr_high >= r1 * (1.0 - tol_pct) and curr_close < r1:
        signals.append("🔴 Monthly R1 Rejection / Test")
        r1_trig = True
    elif abs(curr_close - r1) / r1 <= tol_pct:
        signals.append("🟠 At Monthly R1")
        r1_trig = True

    return {
        "Is_S1_Trigger": s1_trig,
        "Is_Pivot_Trigger": pp_trig,
        "Is_R1_Trigger": r1_trig,
        "Has_Pivot_Or_R1_Trigger": bool(pp_trig or r1_trig),
        "Has_S1_Trigger": s1_trig,
        "Has_Any_Trigger": bool(s1_trig or pp_trig or r1_trig),
        "Trigger_Signals": " | ".join(signals) if signals else "—",
    }


def evaluate_stock_monthly_levels(
    symbol: str,
    df_d: pd.DataFrame,
    ltp: Optional[float] = None,
    day_chg_pct: Optional[float] = None,
    tol_pct: float = 0.0075,
    include_camarilla: bool = False,
    target_date: Optional[pd.Timestamp] = None
) -> Optional[Dict[str, Any]]:
    """
    Evaluates a stock's current price & latest candle against its Monthly Pivot Matrix
    (Active Month, Last Month comparison, Projected Next Month, and Option A Triggers).
    """
    pivots = calculate_monthly_pivots(df_d, target_date=target_date)
    if not pivots:
        return None

    df_d_std = standardize_columns(df_d)
    if df_d_std.index.tz is not None:
        df_d_std.index = df_d_std.index.tz_localize(None)

    latest_bar = df_d_std.iloc[-1]
    curr_high = float(latest_bar["High"])
    curr_low = float(latest_bar["Low"])
    curr_close = float(latest_bar["Close"])
    prev_close_bar = float(df_d_std["Close"].iloc[-2]) if len(df_d_std) >= 2 else None

    current_price = ltp
    if current_price is None or np.isnan(current_price):
        current_price = curr_close

    # Include live LTP in intrabar extrema checks when supplied
    eff_high = max(curr_high, current_price)
    eff_low = min(curr_low, current_price)

    chg_pct = day_chg_pct
    if chg_pct is None or np.isnan(chg_pct):
        if prev_close_bar is not None and prev_close_bar > 0:
            chg_pct = round(((current_price - prev_close_bar) / prev_close_bar) * 100.0, 2)
        else:
            chg_pct = 0.0

    pp = pivots["Monthly_PP"]
    r1 = pivots["Monthly_R1"]
    r2 = pivots["Monthly_R2"]
    r3 = pivots["Monthly_R3"]
    s1 = pivots["Monthly_S1"]
    s2 = pivots["Monthly_S2"]
    s3 = pivots["Monthly_S3"]

    dist_pp = round(((current_price - pp) / pp) * 100.0, 2)
    dist_r1 = round(((current_price - r1) / r1) * 100.0, 2)
    dist_r2 = round(((current_price - r2) / r2) * 100.0, 2)
    dist_s1 = round(((current_price - s1) / s1) * 100.0, 2)
    dist_s2 = round(((current_price - s2) / s2) * 100.0, 2)

    if current_price > r2:
        zone_tag = "🚀 Above R2 (Super Bullish Macro Breakout)"
        zone_category = "Breakout_R2"
    elif current_price > r1:
        zone_tag = "🐂 R1–R2 Bullish Zone"
        zone_category = "Zone_R1_R2"
    elif current_price >= s1:
        zone_tag = "⚖️ S1–R1 Equilibrium Neutral Zone"
        zone_category = "Zone_Neutral"
    elif current_price >= s2:
        zone_tag = "🐻 S1–S2 Bearish Zone"
        zone_category = "Zone_S1_S2"
    else:
        zone_tag = "🔻 Below S2 (Super Bearish Macro Breakdown)"
        zone_category = "Breakdown_S2"

    testing_r1 = abs(current_price - r1) / r1 <= tol_pct
    testing_r2 = abs(current_price - r2) / r2 <= tol_pct
    testing_s1 = abs(current_price - s1) / s1 <= tol_pct
    testing_s2 = abs(current_price - s2) / s2 <= tol_pct

    testing_resistance = testing_r1 or testing_r2
    testing_support = testing_s1 or testing_s2

    all_levels = {
        "Monthly R1": (r1, dist_r1),
        "Monthly R2": (r2, dist_r2),
        "Monthly PP": (pp, dist_pp),
        "Monthly S1": (s1, dist_s1),
        "Monthly S2": (s2, dist_s2),
    }

    if include_camarilla:
        cam_h3 = pivots["Monthly_Cam_H3"]
        cam_h4 = pivots["Monthly_Cam_H4"]
        cam_l3 = pivots["Monthly_Cam_L3"]
        cam_l4 = pivots["Monthly_Cam_L4"]
        all_levels["Monthly Cam H3"] = (cam_h3, round(((current_price - cam_h3) / cam_h3) * 100.0, 2))
        all_levels["Monthly Cam H4"] = (cam_h4, round(((current_price - cam_h4) / cam_h4) * 100.0, 2))
        all_levels["Monthly Cam L3"] = (cam_l3, round(((current_price - cam_l3) / cam_l3) * 100.0, 2))
        all_levels["Monthly Cam L4"] = (cam_l4, round(((current_price - cam_l4) / cam_l4) * 100.0, 2))

    nearest_name = min(all_levels.keys(), key=lambda k: abs(all_levels[k][1]))
    nearest_price, nearest_dist = all_levels[nearest_name]

    # Option A Live Triggers
    trig_info = _detect_option_a_triggers(
        curr_high=eff_high,
        curr_low=eff_low,
        curr_close=current_price,
        prev_close=prev_close_bar,
        pp=pp,
        r1=r1,
        s1=s1,
        prev_s1=pivots.get("Prev_Monthly_S1", np.nan),
        tol_pct=tol_pct,
    )

    # Next Month Pivot / R1 Notify Check
    nxt_pp = pivots.get("Next_Month_PP", np.nan)
    nxt_r1 = pivots.get("Next_Month_R1", np.nan)
    nxt_cpr_w = pivots.get("Next_Month_CPR_Width%", np.nan)
    nxt_notify_reasons: List[str] = []

    if pd.notna(nxt_pp) and nxt_pp > 0:
        if prev_close_bar is not None and prev_close_bar <= nxt_pp and current_price > nxt_pp:
            nxt_notify_reasons.append("🔔 Crossed Projected Next-M Pivot")
        elif abs(current_price - nxt_pp) / nxt_pp <= tol_pct:
            nxt_notify_reasons.append("🔔 Near Projected Next-M Pivot")
    if pd.notna(nxt_r1) and nxt_r1 > 0:
        if prev_close_bar is not None and prev_close_bar <= nxt_r1 and current_price > nxt_r1:
            nxt_notify_reasons.append("🚀 Above Projected Next-M R1")
        elif abs(current_price - nxt_r1) / nxt_r1 <= tol_pct:
            nxt_notify_reasons.append("🔔 Near Projected Next-M R1")
    if pd.notna(nxt_cpr_w) and nxt_cpr_w < 1.0:
        nxt_notify_reasons.append(f"⚡ Tight Next-M CPR ({nxt_cpr_w:.2f}%)")

    has_next_notify = len(nxt_notify_reasons) > 0
    nxt_notify_str = " | ".join(nxt_notify_reasons) if nxt_notify_reasons else "—"

    res = {
        "Symbol": symbol,
        "LTP": round(current_price, 2),
        "Chg%": chg_pct,
        "Macro_Zone": zone_tag,
        "Zone_Category": zone_category,
        "Nearest_Level": nearest_name,
        "Nearest_Price": nearest_price,
        "Nearest_Dist%": nearest_dist,
        "Monthly_PP": pp,
        "Monthly_R1": r1,
        "Monthly_R2": r2,
        "Monthly_R3": r3,
        "Monthly_S1": s1,
        "Monthly_S2": s2,
        "Monthly_S3": s3,
        "Dist_R1%": dist_r1,
        "Dist_R2%": dist_r2,
        "Dist_PP%": dist_pp,
        "Dist_S1%": dist_s1,
        "Dist_S2%": dist_s2,
        "Is_Testing_R1": testing_r1,
        "Is_Testing_R2": testing_r2,
        "Is_Testing_S1": testing_s1,
        "Is_Testing_S2": testing_s2,
        "Is_Testing_Resistance": testing_resistance,
        "Is_Testing_Support": testing_support,
        "Is_Macro_Breakout": current_price > r2,
        "Is_Macro_Breakdown": current_price < s2,
        "Month_Label": pivots["Month_Label"],
        "Prev_M_High": pivots["Prev_M_High"],
        "Prev_M_Low": pivots["Prev_M_Low"],
        "Prev_M_Close": pivots["Prev_M_Close"],
        # Historical Last Month Comparison
        "Prev_Month_Label": pivots["Prev_Month_Label"],
        "Prev_Monthly_PP": pivots["Prev_Monthly_PP"],
        "Prev_Monthly_R1": pivots["Prev_Monthly_R1"],
        "Prev_Monthly_R2": pivots["Prev_Monthly_R2"],
        "Prev_Monthly_S1": pivots["Prev_Monthly_S1"],
        "Prev_Monthly_S2": pivots["Prev_Monthly_S2"],
        "Monthly_Pivot_Trend": pivots["Monthly_Pivot_Trend"],
        # Forward Projected Next Month
        "Next_Month_Label": pivots["Next_Month_Label"],
        "Next_Month_PP": pivots["Next_Month_PP"],
        "Next_Month_R1": pivots["Next_Month_R1"],
        "Next_Month_R2": pivots["Next_Month_R2"],
        "Next_Month_S1": pivots["Next_Month_S1"],
        "Next_Month_S2": pivots["Next_Month_S2"],
        "Next_Month_CPR_Width%": pivots["Next_Month_CPR_Width%"],
        "Next_Month_Trend": pivots["Next_Month_Trend"],
        "Is_Next_Month_Notify": has_next_notify,
        "Next_Month_Notify_Reason": nxt_notify_str,
        # Option A Live Triggers
        **trig_info,
    }

    if include_camarilla:
        res["Monthly_Cam_H3"] = pivots["Monthly_Cam_H3"]
        res["Monthly_Cam_H4"] = pivots["Monthly_Cam_H4"]
        res["Monthly_Cam_L3"] = pivots["Monthly_Cam_L3"]
        res["Monthly_Cam_L4"] = pivots["Monthly_Cam_L4"]

    return res


def scan_universe_monthly_levels(
    symbols: List[str],
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    tol_pct: float = 0.0075,
    include_camarilla: bool = False,
    max_workers: int = 8
) -> pd.DataFrame:
    """
    Scans a universe of F&O symbols and returns the complete Monthly Levels Matrix.
    """
    records = []
    d_cache = daily_cache if daily_cache is not None else {}

    def _eval(sym: str):
        try:
            df_d = d_cache.get(sym)
            if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 30:
                yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                df_d = yf.download(yf_sym, period="1y", interval="1d", auto_adjust=True, progress=False)
            if df_d.empty:
                return None
            return evaluate_stock_monthly_levels(
                symbol=sym,
                df_d=df_d,
                tol_pct=tol_pct,
                include_camarilla=include_camarilla
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_eval, sym): sym for sym in symbols}
        for future in as_completed(futures):
            item = future.result()
            if item:
                records.append(item)

    if not records:
        return pd.DataFrame()

    out_df = pd.DataFrame(records)
    out_df = out_df.sort_values(by=["Nearest_Dist%"], key=abs, ascending=True).reset_index(drop=True)
    return out_df
