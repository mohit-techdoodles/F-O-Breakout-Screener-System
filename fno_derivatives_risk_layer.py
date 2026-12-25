"""
Module: fno_derivatives_risk_layer.py
Part I of Technical Specification: NSE F&O Derivatives & Risk Layer.

Implements:
  1.1 Auto-Contract & Expiry Rollover Guard (Holiday-aware trading days < threshold -> NEXT_MONTH).
  1.2 IV Percentile (IVP / 252-Day HVP Proxy) Execution Tag:
      OPTION_BUY_FRIENDLY (< 35%), NEUTRAL_STANDARD (35-70%), USE_SPREAD_OR_FUTURES (> 70%).
  1.3 Official Daily NSE F&O Ban Filter (nsearchives fo_secban.csv) & Official Lot Sizes
      (nsearchives fo_mktlots.csv) + Automated Position Sizer (Recommended_Lots, RISK_EXCEEDS_CAP).
  1.4 0-100 Composite Confluence Score & Screener V2 DataFrame Enrichment.
"""

import calendar
import datetime
import importlib
import io
import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# Default Configurable Parameters (Spec Section 1.4)
ROLLOVER_DAYS_THRESHOLD: int = 8
IVP_LOW_THRESHOLD: float = 35.0
IVP_HIGH_THRESHOLD: float = 70.0
MAX_RISK_INR: float = 10000.0

NSE_BAN_CSV_URL: str = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"
NSE_MKT_LOTS_URL: str = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
NSE_HOLIDAY_API_URL: str = "https://www.nseindia.com/api/holiday-master?type=trading"

# Built-in fallback NSE Trading Holidays (2025-2027) used cleanly if holiday API is unreachable
BUILTIN_NSE_HOLIDAYS: Set[str] = {
    # 2025 Major NSE Holidays
    "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10", "2025-04-14",
    "2025-04-18", "2025-05-01", "2025-08-15", "2025-08-27", "2025-10-02",
    "2025-10-21", "2025-10-22", "2025-11-05", "2025-12-25",
    # 2026 Major NSE Holidays
    "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26",
    "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
    "2026-12-25",
    # 2027 Anchor Dates
    "2027-01-26", "2027-05-01", "2027-08-15", "2027-10-02", "2027-12-25",
}


def get_nse_holidays(timeout: float = 5.0) -> Set[datetime.date]:
    """
    Returns known NSE equity/F&O trading holidays by merging BUILTIN_NSE_HOLIDAYS
    with live dates from NSE's holiday-master endpoint when reachable.
    """
    holidays: Set[datetime.date] = {
        datetime.date.fromisoformat(d) for d in BUILTIN_NSE_HOLIDAYS
    }
    try:
        resp = requests.get(
            NSE_HOLIDAY_API_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            for bucket in ("FO", "CM", "CBM"):
                for item in data.get(bucket, []) or []:
                    dt_str = str(item.get("tradingDate", "")).strip()
                    if dt_str:
                        try:
                            holidays.add(datetime.datetime.strptime(dt_str, "%d-%b-%Y").date())
                        except Exception:
                            pass
    except Exception:
        pass
    return holidays


def is_nse_trading_day(
    target_date: Optional[datetime.date] = None,
    holidays: Optional[Set[datetime.date]] = None,
) -> bool:
    """Returns True if `target_date` (IST today if omitted) is Mon-Fri and not an NSE holiday."""
    dt = target_date or datetime.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    if dt.weekday() >= 5:
        return False
    hols = holidays if holidays is not None else get_nse_holidays()
    return dt not in hols


def _last_thursday_of_month(year: int, month: int) -> datetime.date:
    last_day = calendar.monthrange(year, month)[1]
    last_dt = datetime.date(year, month, last_day)
    offset = (last_dt.weekday() - 3) % 7
    return last_dt - datetime.timedelta(days=offset)


def _adjust_for_nse_holiday(dt: datetime.date, holidays: Set[datetime.date]) -> datetime.date:
    """Shifts expiry backward to prior trading session if expiry falls on weekend/holiday."""
    cur = dt
    while cur.weekday() >= 5 or cur in holidays:
        cur -= datetime.timedelta(days=1)
    return cur


def get_active_monthly_expiry(
    ref_date: Optional[datetime.date] = None,
    holidays: Optional[Set[datetime.date]] = None,
) -> datetime.date:
    """Computes the nearest current-month NSE monthly F&O expiry date (holiday-adjusted)."""
    dt = ref_date or datetime.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    hols = holidays if holidays is not None else get_nse_holidays()

    expiry = _adjust_for_nse_holiday(_last_thursday_of_month(dt.year, dt.month), hols)
    if dt > expiry:
        next_m = dt.month + 1 if dt.month < 12 else 1
        next_y = dt.year if dt.month < 12 else dt.year + 1
        expiry = _adjust_for_nse_holiday(_last_thursday_of_month(next_y, next_m), hols)
    return expiry


def compute_trading_days_to_expiry(
    ref_date: Optional[datetime.date] = None,
    holidays: Optional[Set[datetime.date]] = None,
) -> int:
    """
    Counts remaining NSE trading sessions (Mon-Fri excluding NSE holidays)
    between `ref_date` (exclusive) and `expiry_date` (inclusive). Returns >= 0.
    """
    dt = ref_date or datetime.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    hols = holidays if holidays is not None else get_nse_holidays()
    expiry = get_active_monthly_expiry(ref_date=dt, holidays=hols)
    if expiry <= dt:
        return 0

    count = 0
    cur = dt + datetime.timedelta(days=1)
    while cur <= expiry:
        if cur.weekday() < 5 and cur not in hols:
            count += 1
        cur += datetime.timedelta(days=1)
    return count


def parse_nse_ban_csv(csv_text: str) -> Set[str]:
    """Parses `fo_secban.csv` content cleanly into a set of uppercase NSE F&O symbols."""
    banned: Set[str] = set()
    if not csv_text:
        return banned
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("securities in ban"):
            continue
        parts = [p.strip().upper() for p in line.split(",") if p.strip()]
        if len(parts) >= 2 and parts[0].isdigit():
            banned.add(parts[1])
        elif len(parts) == 1 and not parts[0].isdigit():
            banned.add(parts[0])
    return banned


def fetch_nse_ban_list(timeout: float = 6.0) -> Set[str]:
    """Fetches daily F&O Security in Ban List from `nsearchives.nseindia.com`."""
    try:
        resp = requests.get(
            NSE_BAN_CSV_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            return parse_nse_ban_csv(resp.text)
    except Exception:
        pass
    return set()


def parse_nse_lot_sizes_csv(csv_text: str) -> Dict[str, int]:
    """
    Parses NSE `fo_mktlots.csv` into `Dict[SYMBOL -> near_month_lot_size]`.
    Strips column padding (`SYMBOL    `, `DEC-26     `) robustly.
    """
    lot_map: Dict[str, int] = {}
    if not csv_text or "SYMBOL" not in csv_text.upper():
        return lot_map
    try:
        df = pd.read_csv(io.StringIO(csv_text))
        df.columns = [str(c).strip() for c in df.columns]
        sym_col = next((c for c in df.columns if c.upper() == "SYMBOL"), None)
        if not sym_col:
            return lot_map
        # Contract month columns appear right after SYMBOL (e.g. DEC-26, JAN-27...)
        month_cols = [
            c for c in df.columns
            if c not in ("UNDERLYING", sym_col) and "-" in c
        ]
        if not month_cols:
            month_cols = [c for c in df.columns if c not in ("UNDERLYING", sym_col)]

        for _, row in df.iterrows():
            sym = str(row.get(sym_col, "")).strip().upper()
            if not sym or sym in ("SYMBOL", "NAN"):
                continue
            for mc in month_cols:
                raw_val = str(row.get(mc, "")).strip().replace(",", "")
                if raw_val.isdigit() and int(raw_val) > 0:
                    lot_map[sym] = int(raw_val)
                    break
    except Exception:
        pass
    return lot_map


def fetch_nse_lot_sizes(timeout: float = 8.0) -> Dict[str, int]:
    """Fetches official NSE F&O Lot Sizes from `nsearchives.nseindia.com`."""
    try:
        resp = requests.get(
            NSE_MKT_LOTS_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            return parse_nse_lot_sizes_csv(resp.text)
    except Exception:
        pass
    return {}


def compute_hvp_252(df_daily: Optional[pd.DataFrame], hv_window: int = 20, lookback: int = 252) -> float:
    """
    Free Day-1 IV Percentile Proxy (`252-Day Historical Volatility Percentile`):
    Computes rolling 20-day annualized close-to-close realized volatility (`std * sqrt(252)`)
    and calculates the percentage of trailing `lookback` observations strictly below current HV.
    """
    if df_daily is None or df_daily.empty or "Close" not in df_daily.columns:
        return 50.0
    closes = pd.to_numeric(df_daily["Close"], errors="coerce").dropna()
    if len(closes) < hv_window + 15:
        return 50.0

    log_ret = np.log(closes / closes.shift(1)).dropna()
    hv_series = (log_ret.rolling(hv_window).std() * np.sqrt(252.0) * 100.0).dropna()
    if len(hv_series) < 5:
        return 50.0

    hist_vals = hv_series.iloc[-min(lookback, len(hv_series)):].values.astype(float)
    curr_hv = float(hist_vals[-1])
    prev_vals = hist_vals[:-1] if len(hist_vals) > 1 else hist_vals
    ivp = (float(np.sum(prev_vals < curr_hv)) / float(len(prev_vals))) * 100.0
    return round(max(0.0, min(100.0, ivp)), 1)


def enrich_fno_risk_layer(
    symbol: str,
    entry_price: float,
    stop_loss: float,
    lot_size: int,
    trading_days_to_expiry: int,
    ivp: float,
    ban_list: Set[str],
    max_risk_inr: float = MAX_RISK_INR,
    rollover_days: int = ROLLOVER_DAYS_THRESHOLD,
    ivp_low: float = IVP_LOW_THRESHOLD,
    ivp_high: float = IVP_HIGH_THRESHOLD,
) -> Dict[str, Any]:
    """
    Spec Section 1.4 Reference Function: Post-signal F&O Risk Gating, Rollover Guard,
    IVP Execution Tagging, Ban Exclusion, and Lot Sizing.
    """
    clean_sym = str(symbol).replace(".NS", "").strip().upper()
    if clean_sym in ban_list:
        return {
            "symbol": clean_sym,
            "is_in_ban": True,
            "actionable": False,
            "contract_series": "BANNED",
            "ivp": round(float(ivp), 1),
            "ivp_tag": "EXCLUDED_FO_BAN",
            "lot_size": int(lot_size),
            "risk_per_lot_inr": 0.0,
            "recommended_lots": 0,
            "sizing_status": "FO_BAN_EXCLUDED",
        }

    # 1. Contract Rollover Guard
    contract_series = "NEXT_MONTH" if int(trading_days_to_expiry) < int(rollover_days) else "CURRENT_MONTH"

    # 2. IV Percentile Execution Tag
    ivp_val = float(ivp)
    if ivp_val < float(ivp_low):
        ivp_tag = "OPTION_BUY_FRIENDLY"
    elif ivp_val > float(ivp_high):
        ivp_tag = "USE_SPREAD_OR_FUTURES"
    else:
        ivp_tag = "NEUTRAL_STANDARD"

    # 3. Position Sizing
    risk_per_share = abs(float(entry_price) - float(stop_loss))
    if risk_per_share <= 0 or int(lot_size) <= 0:
        return {
            "symbol": clean_sym,
            "is_in_ban": False,
            "actionable": False,
            "error": "Invalid SL" if risk_per_share <= 0 else "Invalid Lot Size",
            "contract_series": contract_series,
            "ivp": round(ivp_val, 1),
            "ivp_tag": ivp_tag,
            "lot_size": int(lot_size),
            "risk_per_lot_inr": 0.0,
            "recommended_lots": 0,
            "sizing_status": "INVALID_SL",
        }

    risk_per_lot = risk_per_share * int(lot_size)
    recommended_lots = math.floor(float(max_risk_inr) / risk_per_lot) if risk_per_lot > 0 else 0
    sizing_status = "OK" if recommended_lots >= 1 else "RISK_EXCEEDS_CAP"

    return {
        "symbol": clean_sym,
        "is_in_ban": False,
        "actionable": recommended_lots >= 1,
        "contract_series": contract_series,
        "ivp": round(ivp_val, 1),
        "ivp_tag": ivp_tag,
        "lot_size": int(lot_size),
        "risk_per_lot_inr": round(risk_per_lot, 2),
        "recommended_lots": int(recommended_lots),
        "sizing_status": sizing_status,
    }


def compute_confluence_score_and_plan(
    row: pd.Series,
    forced_direction: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes a deterministic 0-100 Composite Confluence Score (`Confluence_Score`)
    plus actionable Trade Plan (`Direction`, `Plan_Entry`, `Plan_SL`, `Plan_T1`, `Plan_T2`,
    `Primary_Setup_Type`) from Screener V2 row signals.
    """
    score = 0.0
    tags: List[str] = []

    # 1. Core MTF Alignment (up to 25 pts)
    mtf_bull = bool(row.get("MTF_Bullish", False))
    mtf_bear = bool(row.get("MTF_Bearish", False))
    opt_bull = bool(row.get("Opt_A_Bull", False) or row.get("Opt_B_Bull", False) or row.get("Opt_C_Bull", False))
    opt_bear = bool(row.get("Opt_A_Bear", False) or row.get("Opt_B_Bear", False) or row.get("Opt_C_Bear", False))
    if mtf_bull or mtf_bear:
        score += 15.0
        tags.append("MTF_BREAK")
    if opt_bull or opt_bear:
        score += 10.0

    # 2. Volume & 2D Momentum Confirmation (up to 20 pts)
    if bool(row.get("Is_RVOL_Valid", False)):
        score += 10.0
    if bool(row.get("Is_Long_Buildup_2D", False) or row.get("Is_Short_Buildup_2D", False)):
        score += 10.0
        tags.append("2D_OI_BUILDUP")

    # 3. Structural Fibonacci & Money Zone Confluence (up to 30 pts)
    if bool(row.get("Is_Golden_Pivot_Bullish", False) or row.get("Is_Golden_Pivot_Bearish", False)):
        score += 12.0
        tags.append("GOLDEN_PIVOT")
    if bool(row.get("Vol_Fib_Confluence_Flag", False)):
        score += 10.0
        tags.append("VOL_FIB_POC")
    if bool(row.get("Is_Cluster_Active", False) or row.get("Is_Ext_Breakout", False)):
        score += 8.0
        tags.append("FIB_CLUSTER_EXT")
    if bool(row.get("Weekly_CPR_Squeeze_Active", False) or row.get("Is_Macro_Anchor_Bull", False) or row.get("Is_Macro_Anchor_Bear", False)):
        score += 5.0

    # 4. Swing Filters & Top-Down Sector Gatekeeper (up to 25 pts)
    if bool(row.get("Is_RS_Outperforming", False) or row.get("Is_RS_Underperforming", False)):
        score += 10.0
    if bool(row.get("Is_Coiled_Spring", False)):
        score += 8.0
        tags.append("COILED_SPRING")
    if bool(row.get("Sector_Bull_Pass", False) or row.get("Sector_Bear_Pass", False)):
        score += 7.0
        tags.append("SECTOR_GATE")
    if bool(row.get("Stage3_Active", False)):
        score += 10.0
        tags.append(str(row.get("Stage3_Mode") or "STAGE3_50EMA_SHORT"))

    score_penalty = float(row.get("Stage0_Score_Penalty", 0.0)) if pd.notna(row.get("Stage0_Score_Penalty", 0.0)) else 0.0
    if score_penalty == 0.0 and str(row.get("Weekly_Confirm_Status", "")).startswith("UNCONFIRMED"):
        score_penalty = -10.0

    fresh_tag = str(row.get("Freshness_Tag", ""))
    if fresh_tag == "FRESH":
        score += 5.0
        tags.append("STAGE_FRESH")

    score = round(max(0.0, min(100.0, score + score_penalty)), 1)

    # Infer Directional Bias cleanly
    bull_votes = int(mtf_bull) + int(opt_bull) + int(bool(row.get("Is_Golden_Pivot_Bullish", False))) + int(bool(row.get("Is_Long_Buildup_2D", False))) + int(bool(row.get("Is_RS_Outperforming", False)))
    bear_votes = int(mtf_bear) + int(opt_bear) + int(bool(row.get("Is_Golden_Pivot_Bearish", False))) + int(bool(row.get("Is_Short_Buildup_2D", False))) + int(bool(row.get("Is_RS_Underperforming", False))) + (2 if bool(row.get("Stage3_Active", False)) else 0)
    chg_pct = float(row.get("Chg%", 0.0)) if pd.notna(row.get("Chg%", 0.0)) else 0.0

    if forced_direction in ("BULLISH", "BEARISH"):
        direction = forced_direction
    elif bull_votes > bear_votes:
        direction = "BULLISH"
    elif bear_votes > bull_votes:
        direction = "BEARISH"
    else:
        direction = "BULLISH" if chg_pct >= 0.0 else "BEARISH"

    ltp = float(row.get("LTP", np.nan))
    sh = row.get("Swing_High_1H", np.nan)
    sl = row.get("Swing_Low_1H", np.nan)
    ib_h = row.get("IB_High", np.nan)
    ib_l = row.get("IB_Low", np.nan)
    d_high = row.get("Day_High", np.nan)
    d_low = row.get("Day_Low", np.nan)

    if pd.isna(ltp) or ltp <= 0:
        return {
            "Confluence_Score": score,
            "Risk_Direction": direction,
            "Primary_Setup_Type": tags[0] if tags else "SCREENER_V2",
            "Plan_Entry": np.nan,
            "Plan_SL": np.nan,
            "Plan_T1": np.nan,
            "Plan_T2": np.nan,
        }

    # Build causal risk stop and Fibonacci targets (1.272 / 1.618)
    if pd.notna(sh) and pd.notna(sl) and float(sh) > float(sl):
        swing_rng = float(sh) - float(sl)
        s_low = float(sl)
        s_high = float(sh)
    else:
        ref_l = float(d_low) if pd.notna(d_low) else ltp * 0.99
        ref_h = float(d_high) if pd.notna(d_high) else ltp * 1.01
        swing_rng = max(ltp * 0.012, ref_h - ref_l)
        s_low = min(ref_l, ltp - swing_rng * 0.5)
        s_high = max(ref_h, ltp + swing_rng * 0.5)

    if direction == "BULLISH":
        cand_sl = float(ib_l) if pd.notna(ib_l) and 0 < float(ib_l) < ltp else s_low
        if cand_sl >= ltp or (ltp - cand_sl) / ltp > 0.06:
            cand_sl = round(ltp * 0.985, 2)
        risk = max(0.05, ltp - cand_sl)
        t1 = max(s_low + 1.272 * swing_rng, ltp + 1.5 * risk)
        t2 = max(s_low + 1.618 * swing_rng, ltp + 2.5 * risk)
    else:
        s3_ep = row.get("Stage3_Entry", np.nan)
        s3_sl = row.get("Stage3_SL", np.nan)
        s3_t1 = row.get("Stage3_T1", np.nan)
        s3_t2 = row.get("Stage3_T2", np.nan)
        if bool(row.get("Stage3_Active", False)) and pd.notna(s3_sl) and float(s3_sl) > ltp:
            cand_sl = float(s3_sl)
            risk = max(0.05, cand_sl - ltp)
            t1 = float(s3_t1) if pd.notna(s3_t1) and float(s3_t1) < ltp else (ltp - 2.0 * risk)
            t2 = float(s3_t2) if pd.notna(s3_t2) and float(s3_t2) < t1 else (t1 - risk)
        else:
            cand_sl = float(ib_h) if pd.notna(ib_h) and float(ib_h) > ltp else s_high
            if cand_sl <= ltp or (cand_sl - ltp) / ltp > 0.06:
                cand_sl = round(ltp * 1.015, 2)
            risk = max(0.05, cand_sl - ltp)
            t1 = min(s_high - 1.272 * swing_rng, ltp - 1.5 * risk)
            t2 = min(s_high - 1.618 * swing_rng, ltp - 2.5 * risk)

    return {
        "Confluence_Score": score,
        "Risk_Direction": direction,
        "Primary_Setup_Type": tags[0] if tags else "SCREENER_V2",
        "Plan_Entry": round(ltp, 2),
        "Plan_SL": round(float(cand_sl), 2),
        "Plan_T1": round(float(t1), 2),
        "Plan_T2": round(float(t2), 2),
    }


def enrich_screener_v2_with_risk_layer(
    df: pd.DataFrame,
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    ban_list: Optional[Set[str]] = None,
    lot_sizes: Optional[Dict[str, int]] = None,
    trading_days_to_expiry: Optional[int] = None,
    max_risk_inr: float = MAX_RISK_INR,
    rollover_days: int = ROLLOVER_DAYS_THRESHOLD,
    ivp_low: float = IVP_LOW_THRESHOLD,
    ivp_high: float = IVP_HIGH_THRESHOLD,
    market_breadth_info: Optional[Dict[str, Any]] = None,
    override_breadth_throttle: bool = False,
    stage0_primary_regime: str = "Off",
    bypass_stage3_early_dist: bool = False,
) -> pd.DataFrame:
    """
    Enriches a Screener V2 DataFrame with Confluence Scores (Freshness bonus &
    UNCONFIRMED -10 penalty), 50% Pilot Sizing Cap, Market Breadth Regime Throttle,
    252-Day HVP (`IVP` Proxy), F&O Ban status, Expiry Rollover Contract Series,
    Lot Size, and Position Sizing.
    """
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    out = df.copy()
    d_cache = daily_cache if daily_cache is not None else {}
    b_set = ban_list if ban_list is not None else fetch_nse_ban_list()
    l_map = lot_sizes if lot_sizes is not None else fetch_nse_lot_sizes()
    t_days = (
        int(trading_days_to_expiry)
        if trading_days_to_expiry is not None
        else compute_trading_days_to_expiry()
    )
    breadth_pct = (market_breadth_info or {}).get("fno_breadth_pct", np.nan)
    min_long_score = float((market_breadth_info or {}).get("min_long_confluence_score", 0.0) or 0.0)

    scores, dirs, setup_types = [], [], []
    entries, sls, t1s, t2s = [], [], [], []
    series_list, ivps, ivp_tags = [], [], []
    in_bans, actionables, lot_list, risk_lot_list, rec_lots_list, sizing_list = [], [], [], [], [], []

    import dual_30w_sma_gatekeeper_engine

    _s0_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_primary_regime)
    for _, row in out.iterrows():
        sym = str(row.get("Symbol", "")).replace(".NS", "").strip().upper()
        _forced_dir: Optional[str] = None
        if _s0_bias == "BULL" and not (bypass_stage3_early_dist and bool(row.get("Stage3_Active", False))):
            _forced_dir = "BULLISH"
        elif _s0_bias == "BEAR":
            _forced_dir = "BEARISH"
        plan = compute_confluence_score_and_plan(row, forced_direction=_forced_dir)
        sym_daily = d_cache.get(sym)
        ivp_val = compute_hvp_252(sym_daily)
        lot_sz = int(l_map.get(sym, 250))

        ep = plan["Plan_Entry"]
        slp = plan["Plan_SL"]
        if pd.isna(ep) or pd.isna(slp):
            ep, slp = 0.0, 0.0

        raw_cap = row.get("Stage0_Size_Cap", 1.0)
        size_cap = float(raw_cap) if pd.notna(raw_cap) else 1.0
        if str(row.get("Weekly_Confirm_Status", "")).startswith("UNCONFIRMED"):
            size_cap = min(size_cap, 0.5)
        eff_max_risk = float(max_risk_inr) * max(0.0, min(1.0, size_cap))

        risk_info = enrich_fno_risk_layer(
            symbol=sym,
            entry_price=ep,
            stop_loss=slp,
            lot_size=lot_sz,
            trading_days_to_expiry=t_days,
            ivp=ivp_val,
            ban_list=b_set,
            max_risk_inr=eff_max_risk,
            rollover_days=rollover_days,
            ivp_low=ivp_low,
            ivp_high=ivp_high,
        )

        is_actionable = bool(risk_info["actionable"])
        sizing_st = str(risk_info["sizing_status"])
        if not risk_info["is_in_ban"] and size_cap < 1.0 and risk_info["recommended_lots"] >= 1:
            sizing_st = "PILOT_50%_UNCONFIRMED"

        if (
            not override_breadth_throttle
            and plan["Risk_Direction"] == "BULLISH"
            and pd.notna(breadth_pct)
            and float(breadth_pct) < 35.0
            and float(plan["Confluence_Score"]) < max(80.0, min_long_score)
        ):
            is_actionable = False
            sizing_st = "BREADTH_THROTTLED_REQ_80"

        scores.append(plan["Confluence_Score"])
        dirs.append(plan["Risk_Direction"])
        setup_types.append(plan["Primary_Setup_Type"])
        entries.append(plan["Plan_Entry"])
        sls.append(plan["Plan_SL"])
        t1s.append(plan["Plan_T1"])
        t2s.append(plan["Plan_T2"])
        series_list.append(risk_info["contract_series"])
        ivps.append(risk_info["ivp"])
        ivp_tags.append(risk_info["ivp_tag"])
        in_bans.append(bool(risk_info["is_in_ban"]))
        actionables.append(is_actionable)
        lot_list.append(int(risk_info["lot_size"]))
        risk_lot_list.append(float(risk_info["risk_per_lot_inr"]))
        rec_lots_list.append(int(risk_info["recommended_lots"]))
        sizing_list.append(sizing_st)

    out["Confluence_Score"] = scores
    out["Risk_Direction"] = dirs
    out["Primary_Setup_Type"] = setup_types
    out["Plan_Entry"] = entries
    out["Plan_SL"] = sls
    out["Plan_T1"] = t1s
    out["Plan_T2"] = t2s
    out["Trading_Days_To_Expiry"] = t_days
    out["Contract_Series"] = series_list
    out["IVP"] = ivps
    out["IVP_Tag"] = ivp_tags
    out["Is_In_Ban"] = in_bans
    out["Actionable"] = actionables
    out["Lot_Size"] = lot_list
    out["Risk_Per_Lot_INR"] = risk_lot_list
    out["Recommended_Lots"] = rec_lots_list
    out["Sizing_Status"] = sizing_list
    return out
