"""
Monthly Pivot & Macro S1/S2/R1/R2 Level Engine
File: monthly_pivot_engine.py

Calculates institutional Macro Monthly Pivots (PP, R1, R2, R3, S1, S2, S3)
and optional Monthly Camarilla Levels (H3, H4, L3, L4) with strict zero look-ahead bias,
and evaluates live stock proximity, resistance tests, support bounces, and macro breakouts.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed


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


def calculate_monthly_pivots(
    df_d: pd.DataFrame,
    target_date: Optional[pd.Timestamp] = None
) -> Optional[Dict[str, Any]]:
    """
    Computes Monthly Pivot levels strictly from the prior completed month.
    Zero look-ahead guarantee: bars belonging to target_date's month are excluded.
    """
    if df_d is None or df_d.empty:
        return None

    df_d = standardize_columns(df_d.copy())

    # Timezone normalization to naive for clean monthly aggregation
    if df_d.index.tz is not None:
        df_d.index = df_d.index.tz_localize(None)

    ref_date = target_date if target_date is not None else pd.Timestamp.now()
    if hasattr(ref_date, "tz") and ref_date.tz is not None:
        ref_date = ref_date.tz_localize(None)

    target_month_period = ref_date.to_period("M")

    # Resample daily data to monthly (ME = Month End)
    try:
        monthly = df_d.resample("ME").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last"
        }).dropna()
    except Exception:
        monthly = df_d.resample("M").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last"
        }).dropna()

    # Filter strictly for completed months prior to current active month
    monthly = monthly[monthly.index.to_period("M") < target_month_period]

    if monthly.empty or len(monthly) < 1:
        return None

    pm = monthly.iloc[-1]
    pm_h = float(pm["High"])
    pm_l = float(pm["Low"])
    pm_c = float(pm["Close"])
    pm_o = float(pm["Open"])
    pm_range = pm_h - pm_l

    # Standard Floor Monthly Pivots
    pp = (pm_h + pm_l + pm_c) / 3.0
    r1 = (2.0 * pp) - pm_l
    s1 = (2.0 * pp) - pm_h
    r2 = pp + pm_range
    s2 = pp - pm_range
    r3 = pm_h + (2.0 * (pp - pm_l))
    s3 = pm_l - (2.0 * (pm_h - pp))

    # Camarilla Monthly Levels
    cam_h3 = pm_c + (pm_range * 1.1 / 4.0)
    cam_h4 = pm_c + (pm_range * 1.1 / 2.0)
    cam_l3 = pm_c - (pm_range * 1.1 / 4.0)
    cam_l4 = pm_c - (pm_range * 1.1 / 2.0)

    # Monthly CPR
    bc = (pm_h + pm_l) / 2.0
    tc = (pp - bc) + pp
    cpr_width_pct = (abs(tc - bc) / pp) * 100.0 if pp > 0 else 0.0

    month_label = monthly.index[-1].strftime("%B %Y")

    return {
        "Month_Label": month_label,
        "Prev_M_Open": pm_o,
        "Prev_M_High": pm_h,
        "Prev_M_Low": pm_l,
        "Prev_M_Close": pm_c,
        "Prev_M_Range": pm_range,
        "Monthly_PP": round(pp, 2),
        "Monthly_R1": round(r1, 2),
        "Monthly_R2": round(r2, 2),
        "Monthly_R3": round(r3, 2),
        "Monthly_S1": round(s1, 2),
        "Monthly_S2": round(s2, 2),
        "Monthly_S3": round(s3, 2),
        "Monthly_Cam_H3": round(cam_h3, 2),
        "Monthly_Cam_H4": round(cam_h4, 2),
        "Monthly_Cam_L3": round(cam_l3, 2),
        "Monthly_Cam_L4": round(cam_l4, 2),
        "Monthly_CPR_Top": round(max(tc, bc), 2),
        "Monthly_CPR_Bottom": round(min(tc, bc), 2),
        "Monthly_CPR_Width%": round(cpr_width_pct, 3),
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
    Evaluates a stock's current price against its Monthly Pivot Matrix.
    """
    pivots = calculate_monthly_pivots(df_d, target_date=target_date)
    if not pivots:
        return None

    df_d_std = standardize_columns(df_d)
    current_price = ltp
    if current_price is None or np.isnan(current_price):
        current_price = float(df_d_std["Close"].iloc[-1])

    chg_pct = day_chg_pct
    if chg_pct is None or np.isnan(chg_pct):
        if len(df_d_std) >= 2:
            prev_close = float(df_d_std["Close"].iloc[-2])
            chg_pct = round(((current_price - prev_close) / prev_close) * 100.0, 2)
        else:
            chg_pct = 0.0

    pp = pivots["Monthly_PP"]
    r1 = pivots["Monthly_R1"]
    r2 = pivots["Monthly_R2"]
    r3 = pivots["Monthly_R3"]
    s1 = pivots["Monthly_S1"]
    s2 = pivots["Monthly_S2"]
    s3 = pivots["Monthly_S3"]

    # Calculate percentage distance to key levels
    dist_pp = round(((current_price - pp) / pp) * 100.0, 2)
    dist_r1 = round(((current_price - r1) / r1) * 100.0, 2)
    dist_r2 = round(((current_price - r2) / r2) * 100.0, 2)
    dist_s1 = round(((current_price - s1) / s1) * 100.0, 2)
    dist_s2 = round(((current_price - s2) / s2) * 100.0, 2)

    # Determine Macro Zone Tag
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

    # Testing Proximity Flags (within tol_pct band)
    testing_r1 = abs(current_price - r1) / r1 <= tol_pct
    testing_r2 = abs(current_price - r2) / r2 <= tol_pct
    testing_s1 = abs(current_price - s1) / s1 <= tol_pct
    testing_s2 = abs(current_price - s2) / s2 <= tol_pct

    testing_resistance = testing_r1 or testing_r2
    testing_support = testing_s1 or testing_s2

    # Find nearest level among PP, R1, R2, S1, S2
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
