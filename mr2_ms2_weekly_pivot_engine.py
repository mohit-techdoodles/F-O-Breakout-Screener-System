"""
Module: mr2_ms2_weekly_pivot_engine.py
Monthly R2 / S2 + Weekly Pivot Multi-Timeframe Scanner Engine.

Implements Client-Confirmed Specifications:
  1. Setup 1 (MR2 Close + Current Week Daily Close On/Above Weekly Pivot):
     - Last completed month's closing candle >= Last Month's Monthly R2 (MR2),
       AND any trading day's Daily Close (or Live LTP for active session) in the
       current week is on or above the current week's Weekly Pivot (PP) within `tol_pct`
       (`day_close >= curr_weekly_pp * (1 - tol_pct)`).
  2. Setup 2 (MS2 Condition + Current Week Daily Close On/Above Weekly Pivot):
     - Last completed month closed <= Last Month's Monthly S2 (MS2)
       [optional broad toggle: or low touched/traded below Last/Active MS2],
       AND any trading day's Daily Close (or Live LTP for active session) in the
       current week is on or above the current week's Weekly Pivot (PP) within `tol_pct`.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf

import monthly_pivot_engine
importlib.reload(monthly_pivot_engine)

from monthly_pivot_engine import (
    standardize_columns,
    _compute_floor_pivot_dict,
    _resample_monthly_bars,
)


def _resample_weekly_bars(df_d: pd.DataFrame) -> pd.DataFrame:
    """Resamples clean daily OHLC DataFrame into W-FRI weekly bars."""
    return df_d.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()


def evaluate_stock_mr2_ms2_weekly_pivot(
    symbol: str,
    df_d: pd.DataFrame,
    ltp: Optional[float] = None,
    tol_pct: float = 0.005,
    target_date: Optional[pd.Timestamp] = None,
) -> Optional[Dict[str, Any]]:
    """
    Evaluates a single stock against both Monthly R2/S2 + Weekly Pivot setups.
    Returns a summary dictionary or None if insufficient monthly/weekly history.
    """
    if df_d is None or df_d.empty or len(df_d) < 35:
        return None

    df_d_std = standardize_columns(df_d.copy())
    for col in ("Open", "High", "Low", "Close"):
        if col not in df_d_std.columns:
            return None
    df_d_std = df_d_std.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    if df_d_std.empty:
        return None
    if df_d_std.index.tz is not None:
        df_d_std.index = df_d_std.index.tz_localize(None)

    ref_date = target_date if target_date is not None else pd.Timestamp.now()
    if hasattr(ref_date, "tz") and ref_date.tz is not None:
        ref_date = ref_date.tz_localize(None)

    curr_month_period = ref_date.to_period("M")
    monthly_all = _resample_monthly_bars(df_d_std)
    completed_months = monthly_all[monthly_all.index.to_period("M") < curr_month_period]

    if len(completed_months) < 2:
        return None

    # Last completed month (e.g. Nov) and prior completed month (e.g. Oct)
    last_m = completed_months.iloc[-1]
    prev_m = completed_months.iloc[-2]
    last_m_label = completed_months.index[-1].strftime("%B %Y")
    prev_m_label = completed_months.index[-2].strftime("%B %Y")

    last_m_high = float(last_m["High"])
    last_m_low = float(last_m["Low"])
    last_m_close = float(last_m["Close"])

    # Last month's MR2 / MS2 (derived from prior completed month M-2)
    last_m_piv = _compute_floor_pivot_dict(
        float(prev_m["High"]), float(prev_m["Low"]), float(prev_m["Close"])
    )
    last_m_mr2 = float(last_m_piv["R2"])
    last_m_ms2 = float(last_m_piv["S2"])

    # Active current month's MR2 / MS2 (derived from last completed month M-1)
    active_m_piv = _compute_floor_pivot_dict(last_m_high, last_m_low, last_m_close)
    active_mr2 = float(active_m_piv["R2"])
    active_ms2 = float(active_m_piv["S2"])

    # Weekly Pivot map keyed by W-FRI week period (calculated strictly from prior completed week)
    weekly_all = _resample_weekly_bars(df_d_std)
    if len(weekly_all) < 2:
        return None

    w_periods = list(weekly_all.index.to_period("W-FRI"))
    weekly_pp_map: Dict[Any, float] = {}
    for w_idx in range(1, len(weekly_all)):
        pw = weekly_all.iloc[w_idx - 1]
        pw_pp = round((float(pw["High"]) + float(pw["Low"]) + float(pw["Close"])) / 3.0, 2)
        weekly_pp_map[w_periods[w_idx]] = pw_pp

    latest_close = float(df_d_std["Close"].iloc[-1])
    prev_day_close = float(df_d_std["Close"].iloc[-2]) if len(df_d_std) >= 2 else latest_close
    curr_price = float(ltp) if (ltp is not None and not np.isnan(ltp)) else latest_close
    chg_pct = round(((curr_price - prev_day_close) / prev_day_close) * 100.0, 2) if prev_day_close > 0 else 0.0

    # Daily bars strictly inside current calendar month (up to ref_date)
    df_up_to_ref = df_d_std[df_d_std.index <= ref_date]
    if df_up_to_ref.empty:
        df_up_to_ref = df_d_std
    curr_m_daily = df_up_to_ref[df_up_to_ref.index.to_period("M") == curr_month_period]

    curr_m_low = (
        min(float(curr_m_daily["Low"].min()), curr_price)
        if not curr_m_daily.empty
        else curr_price
    )

    # Active trading week (strictly up to ref_date) and its Weekly Pivot from prior completed week
    curr_w_p = df_up_to_ref.index[-1].to_period("W-FRI")
    curr_weekly_pp = weekly_pp_map.get(curr_w_p, np.nan)
    curr_w_bars = df_up_to_ref[df_up_to_ref.index.to_period("W-FRI") == curr_w_p]
    curr_w_label = f"Week Ending {curr_w_p.end_time.strftime('%Y-%m-%d')}"

    curr_w_matches: List[Dict[str, Any]] = []
    if not curr_w_bars.empty and pd.notna(curr_weekly_pp) and curr_weekly_pp > 0:
        last_curr_w_ts = curr_w_bars.index[-1]
        w_high = max(float(curr_w_bars["High"].max()), curr_price)
        w_low = min(float(curr_w_bars["Low"].min()), curr_price)
        has_live_ltp = (ltp is not None and not np.isnan(ltp))

        for dt_ts, bar in curr_w_bars.iterrows():
            is_last_bar = (dt_ts == last_curr_w_ts)
            match_date_str = dt_ts.strftime("%Y-%m-%d")
            day_close = curr_price if (is_last_bar and has_live_ltp) else float(bar["Close"])
            close_src = f"Live LTP ({match_date_str})" if (is_last_bar and has_live_ltp) else f"Daily Close ({match_date_str})"
            if day_close >= float(curr_weekly_pp) * (1.0 - tol_pct):
                curr_w_matches.append({
                    "match_date": match_date_str,
                    "week_label": curr_w_label + (" (Live)" if (is_last_bar and has_live_ltp) else ""),
                    "weekly_pp": float(curr_weekly_pp),
                    "daily_close": round(day_close, 2),
                    "week_low": round(w_low, 2),
                    "week_high": round(w_high, 2),
                    "dist_wpp_pct": round(((day_close - float(curr_weekly_pp)) / float(curr_weekly_pp)) * 100.0, 2),
                    "close_source": close_src,
                })

    curr_w_daily_on_or_above = len(curr_w_matches) > 0
    latest_w_match = curr_w_matches[-1] if curr_w_matches else None

    # Setup 1: Monthly R2 Close last month + Current Week Daily Close On/Above Weekly PP
    is_last_m_mr2_close = bool(last_m_close >= last_m_mr2)
    is_setup1_match = bool(is_last_m_mr2_close and curr_w_daily_on_or_above)

    # Setup 2: Monthly S2 Condition + Current Week Daily Close On/Above Weekly PP
    is_last_m_ms2_close = bool(last_m_close <= last_m_ms2)
    is_last_m_ms2_touch = bool(last_m_low <= last_m_ms2)
    is_active_ms2_touch = bool(curr_m_low <= active_ms2)
    is_ms2_broad = bool(is_last_m_ms2_close or is_last_m_ms2_touch or is_active_ms2_touch)

    if is_last_m_ms2_close:
        ms2_trigger_reason = f"Last-M ({last_m_label}) Closed <= MS2"
    elif is_last_m_ms2_touch:
        ms2_trigger_reason = f"Last-M ({last_m_label}) Low <= MS2"
    elif is_active_ms2_touch:
        ms2_trigger_reason = "Current Month Low <= Active MS2"
    else:
        ms2_trigger_reason = "None"

    is_setup2_strict = bool(is_last_m_ms2_close and curr_w_daily_on_or_above)
    is_setup2_broad = bool(is_ms2_broad and curr_w_daily_on_or_above)

    fallback_dist = (
        round(((curr_price - float(curr_weekly_pp)) / float(curr_weekly_pp)) * 100.0, 2)
        if pd.notna(curr_weekly_pp) and curr_weekly_pp > 0 else np.nan
    )

    return {
        "Symbol": symbol,
        "LTP": round(curr_price, 2),
        "Chg%": chg_pct,
        "Curr_Month_Label": curr_month_period.to_timestamp().strftime("%B %Y"),
        "Last_Month_Label": last_m_label,
        "Prev_Month_Label": prev_m_label,
        "Last_M_Close": round(last_m_close, 2),
        "Last_M_Low": round(last_m_low, 2),
        "Last_M_MR2": round(last_m_mr2, 2),
        "Last_M_MS2": round(last_m_ms2, 2),
        "Active_MR2": round(active_mr2, 2),
        "Active_MS2": round(active_ms2, 2),
        "Curr_Weekly_PP": curr_weekly_pp,
        # Setup 1 outputs
        "Is_Last_M_MR2_Close": is_last_m_mr2_close,
        "Is_Curr_M_WPP_Touched": curr_w_daily_on_or_above,
        "Is_Curr_W_WPP_Daily_Match": curr_w_daily_on_or_above,
        "Is_Setup1_Match": is_setup1_match,
        "Setup1_Touch_Count": len(curr_w_matches),
        "Setup1_Touch_Date": latest_w_match["match_date"] if latest_w_match else "—",
        "Setup1_Week_Label": latest_w_match["week_label"] if latest_w_match else curr_w_label,
        "Setup1_Weekly_PP": latest_w_match["weekly_pp"] if latest_w_match else curr_weekly_pp,
        "Setup1_Daily_Close": latest_w_match["daily_close"] if latest_w_match else np.nan,
        "Setup1_Close_Source": latest_w_match["close_source"] if latest_w_match else "—",
        "Setup1_Week_Low": latest_w_match["week_low"] if latest_w_match else np.nan,
        "Setup1_Week_High": latest_w_match["week_high"] if latest_w_match else np.nan,
        "Setup1_Dist_WPP%": latest_w_match["dist_wpp_pct"] if latest_w_match else fallback_dist,
        # Setup 2 outputs
        "Is_Last_M_MS2_Close": is_last_m_ms2_close,
        "Is_MS2_Broad": is_ms2_broad,
        "MS2_Trigger_Reason": ms2_trigger_reason,
        "Has_Curr_M_WPP_Close": curr_w_daily_on_or_above,
        "Is_Setup2_Strict": is_setup2_strict,
        "Is_Setup2_Broad": is_setup2_broad,
        "Setup2_Weeks_Matched": len(curr_w_matches),
        "Setup2_Match_Date": latest_w_match["match_date"] if latest_w_match else "—",
        "Setup2_Week_Label": latest_w_match["week_label"] if latest_w_match else curr_w_label,
        "Setup2_Weekly_PP": latest_w_match["weekly_pp"] if latest_w_match else curr_weekly_pp,
        "Setup2_Week_Close": latest_w_match["daily_close"] if latest_w_match else np.nan,
        "Setup2_Week_Low": latest_w_match["week_low"] if latest_w_match else np.nan,
        "Setup2_Week_High": latest_w_match["week_high"] if latest_w_match else np.nan,
        "Setup2_Dist_WPP%": latest_w_match["dist_wpp_pct"] if latest_w_match else fallback_dist,
        "Setup2_Close_Source": latest_w_match["close_source"] if latest_w_match else "—",
    }


def _slice_symbol_daily(daily_cache: Any, sym: str) -> pd.DataFrame:
    """Extracts a clean per-symbol daily DataFrame from either dict or MultiIndex DataFrame."""
    if isinstance(daily_cache, dict):
        return daily_cache.get(sym, pd.DataFrame())
    if isinstance(daily_cache, pd.DataFrame) and not daily_cache.empty:
        yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
        if isinstance(daily_cache.columns, pd.MultiIndex):
            lvl0 = daily_cache.columns.get_level_values(0)
            lvl1 = daily_cache.columns.get_level_values(1) if daily_cache.columns.nlevels > 1 else []
            for key in (yf_sym, sym):
                if key in lvl0:
                    return daily_cache[key].dropna(how="all").copy()
                if key in lvl1:
                    return daily_cache.xs(key, axis=1, level=1).dropna(how="all").copy()
    return pd.DataFrame()


def scan_universe_mr2_ms2_weekly_pivot(
    symbols: List[str],
    daily_cache: Optional[Any] = None,
    tol_pct: float = 0.005,
    max_workers: int = 8,
    target_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Scans a universe of F&O symbols for Setup 1 (MR2 Close + Current Month Weekly Pivot Touch)
    and Setup 2 (MS2 + Weekly Pivot Reclaim Close Any Week).
    """
    records: List[Dict[str, Any]] = []

    def _eval(sym: str) -> Optional[Dict[str, Any]]:
        try:
            df_d = _slice_symbol_daily(daily_cache, sym)
            if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 35:
                yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                df_d = yf.download(yf_sym, period="1y", interval="1d", auto_adjust=True, progress=False)
            if df_d is None or df_d.empty:
                return None
            return evaluate_stock_mr2_ms2_weekly_pivot(
                symbol=sym,
                df_d=df_d,
                tol_pct=tol_pct,
                target_date=target_date,
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_eval, sym) for sym in symbols]
        for fut in as_completed(futures):
            item = fut.result()
            if item is not None:
                records.append(item)

    if not records:
        return pd.DataFrame()

    df_out = pd.DataFrame(records)
    return df_out.sort_values(
        by=["Is_Setup1_Match", "Is_Setup2_Strict", "Symbol"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
