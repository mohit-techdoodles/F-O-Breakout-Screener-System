"""Stage 0: Dual 30-Week SMA Primary Gatekeeper (Sector & Stock).

Enforces Stan Weinstein Stage 2 (Close > 30W SMA) and Stage 4 (Close < 30W SMA)
macro trend alignment across both NSE Sectoral Indices (Stage 0A) and individual
F&O constituents (Stage 0B) before running heavy Stage 1 technical modules.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_MA_WEEKS = 30
DEFAULT_STRICT_SECTOR_STOCK_ALIGN = True
DEFAULT_REQUIRE_SLOPE = True
DEFAULT_SLOPE_LOOKBACK_WEEKS = 4
DEFAULT_SLOPE_THRESHOLD_PCT = 0.25
DEFAULT_CHOP_BAND_PCT = 1.5
DEFAULT_OVEREXTENDED_PCT = 20.0
DEFAULT_BYPASS_EARLY_DIST = False

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
SECTOR_GATES_PARQUET_PATH = CACHE_DIR / "sector_gates_daily.parquet"

PRIMARY_REGIME_OPTIONS = [
    "Bullish > 30W SMA",
    "Both",
    "Bearish < 30W SMA",
    "Off (Show All Stocks)",
]


def _normalize_primary_regime(choice: str) -> str:
    txt = str(choice or "Bullish > 30W SMA").strip().lower()
    if txt.startswith("off"):
        return "OFF"
    if "bull" in txt:
        return "BULL"
    if "bear" in txt:
        return "BEAR"
    return "BOTH"


def _ensure_datetime_series(s: pd.Series) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    out = pd.to_numeric(s, errors="coerce").dropna()
    if out.empty:
        return out
    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index)
        except Exception:
            return pd.Series(dtype=float)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out[~out.index.duplicated(keep="last")].sort_index()


def format_30w_slope_badge(slope_state: Any, slope_4w_pct: Any) -> str:
    """Format canonical 3-state 30W slope badge, e.g. 'Rising (+1.45%)'."""
    st_u = str(slope_state or "FLAT").strip().upper()
    if st_u == "RISING":
        lbl = "Rising"
    elif st_u == "FALLING":
        lbl = "Falling"
    else:
        lbl = "Flat"
    val = pd.to_numeric(slope_4w_pct, errors="coerce")
    if pd.notna(val) and np.isfinite(float(val)):
        return f"{lbl} ({float(val):+.2f}%)"
    return f"{lbl} (N/A)"


def classify_30w_slope(
    sma_30w_series: pd.Series,
    dead_zone_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
) -> Dict[str, Any]:
    """Classifies 30W SMA slope into RISING, FLAT, or FALLING using 4-week % change."""
    if sma_30w_series is None or len(sma_30w_series.dropna()) < int(lookback_weeks) + 1:
        return {"slope_state": "FLAT", "slope_4w_pct": np.nan, "slope_badge": "Flat (N/A)"}
    clean_s = pd.to_numeric(sma_30w_series, errors="coerce").dropna()
    curr_ma = float(clean_s.iloc[-1])
    prev_4w_ma = float(clean_s.iloc[-(int(lookback_weeks) + 1)])
    if prev_4w_ma <= 0 or not np.isfinite(curr_ma) or not np.isfinite(prev_4w_ma):
        return {"slope_state": "FLAT", "slope_4w_pct": np.nan, "slope_badge": "Flat (N/A)"}
    slope_4w_pct = ((curr_ma - prev_4w_ma) / prev_4w_ma) * 100.0
    dz = float(dead_zone_pct)
    if slope_4w_pct >= dz:
        state = "RISING"
    elif slope_4w_pct <= -dz:
        state = "FALLING"
    else:
        state = "FLAT"
    slope_round = round(slope_4w_pct, 2)
    return {
        "slope_state": state,
        "slope_4w_pct": slope_round,
        "slope_badge": format_30w_slope_badge(state, slope_round),
    }


def _classify_slope(
    sma_series: pd.Series,
    lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
) -> Tuple[str, float]:
    """Computes N-week percentage slope and classifies RISING, FALLING, or FLAT."""
    res = classify_30w_slope(
        sma_30w_series=sma_series,
        dead_zone_pct=threshold_pct,
        lookback_weeks=lookback_weeks,
    )
    return str(res["slope_state"]), res["slope_4w_pct"]


def evaluate_sector_30w_gates(
    sector_closes: pd.DataFrame,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    is_backtest: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Stage 0A: Evaluates all NSE Sectoral Indices against their true Friday 30-Week SMA & 4W slope."""
    if sector_closes is None or not isinstance(sector_closes, pd.DataFrame) or sector_closes.empty:
        return {}

    idx_df = sector_closes.copy()
    if not isinstance(idx_df.index, pd.DatetimeIndex):
        try:
            idx_df.index = pd.to_datetime(idx_df.index)
        except Exception:
            return {}
    if idx_df.index.tz is not None:
        idx_df.index = idx_df.index.tz_localize(None)
    idx_df = idx_df.sort_index()

    weekly = idx_df.resample("W-FRI").last()
    sma_30w = weekly.rolling(window=int(ma_weeks)).mean()
    if is_backtest:
        sma_30w = sma_30w.shift(1)

    sector_gates: Dict[str, Dict[str, Any]] = {}
    min_bars = int(slope_lookback_weeks) + 1
    for sector in idx_df.columns:
        valid_px = pd.to_numeric(idx_df[sector], errors="coerce").dropna()
        valid_ma = pd.to_numeric(sma_30w[sector], errors="coerce").dropna()
        if len(valid_px) == 0 or len(valid_ma) < min_bars:
            sector_gates[sector] = {
                "regime": "INSUFFICIENT_DATA",
                "sma_30w": np.nan,
                "dist_pct": np.nan,
                "atr_mult": np.nan,
                "slope": "FLAT",
                "slope_pct": np.nan,
                "status_label": "Insufficient (<30W)",
            }
            continue

        curr_price = float(valid_px.iloc[-1])
        curr_ma = float(valid_ma.iloc[-1])
        if curr_ma <= 0 or not np.isfinite(curr_ma):
            sector_gates[sector] = {
                "regime": "INSUFFICIENT_DATA",
                "sma_30w": np.nan,
                "dist_pct": np.nan,
                "atr_mult": np.nan,
                "slope": "FLAT",
                "slope_pct": np.nan,
                "status_label": "N/A",
            }
            continue

        dist_pct = ((curr_price - curr_ma) / curr_ma) * 100.0
        # Daily close-to-close ATR proxy (~1.35 * mean(|ΔClose|, 14)) for index/sector extension scale
        sec_abs_chg = valid_px.diff().abs().ewm(span=14, adjust=False).mean().iloc[-1]
        sec_atr_proxy = float(sec_abs_chg) * 1.35 if pd.notna(sec_abs_chg) and float(sec_abs_chg) > 0 else np.nan
        sec_atr_mult = round((curr_price - curr_ma) / sec_atr_proxy, 2) if pd.notna(sec_atr_proxy) and sec_atr_proxy > 0 else np.nan
        ma_slope, slope_pct = _classify_slope(valid_ma, slope_lookback_weeks, slope_threshold_pct)

        if curr_price > curr_ma and (not require_slope or ma_slope == "RISING"):
            regime = "BULL"
        elif curr_price < curr_ma and (not require_slope or ma_slope == "FALLING"):
            regime = "BEAR"
        else:
            regime = "NEUTRAL"

        pos_lbl = "Above" if curr_price > curr_ma else ("Below" if curr_price < curr_ma else "At")
        slope_str = f"Slope {slope_pct:+.2f}%" if pd.notna(slope_pct) else "Slope N/A"
        sector_gates[sector] = {
            "regime": regime,
            "sma_30w": round(curr_ma, 2),
            "dist_pct": round(dist_pct, 2),
            "atr_mult": sec_atr_mult,
            "slope": ma_slope,
            "slope_pct": slope_pct,
            "status_label": f"{pos_lbl} ({dist_pct:+.1f}% | {slope_str})",
        }
    return sector_gates


def evaluate_30w_ma_gatekeeper(
    df_daily: Optional[pd.DataFrame],
    ma_weeks: int = DEFAULT_MA_WEEKS,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
    is_backtest: bool = False,
    live_ltp: Optional[float] = None,
) -> Dict[str, Any]:
    """Stage 0B: Evaluates an individual F&O stock against its true W-FRI 30-Week SMA & 4W slope."""
    default_res: Dict[str, Any] = {
        "regime": "INSUFFICIENT_DATA",
        "aligned_regime": "INSUFFICIENT_DATA",
        "stock_30w_sma": np.nan,
        "stock_30w_dist_pct": np.nan,
        "slope": "FLAT",
        "stock_30w_slope_pct": np.nan,
        "is_extended": False,
        "extended_flag": "OK",
    }
    if df_daily is None or not isinstance(df_daily, pd.DataFrame) or df_daily.empty or "Close" not in df_daily.columns:
        return default_res

    closes = _ensure_datetime_series(df_daily["Close"])
    if closes.empty:
        return default_res

    weekly = closes.resample("W-FRI").last()
    sma_30w = weekly.rolling(window=int(ma_weeks)).mean()
    if is_backtest:
        sma_30w = sma_30w.shift(1)

    valid_ma = sma_30w.dropna()
    min_bars = int(slope_lookback_weeks) + 1
    if len(valid_ma) < min_bars:
        return default_res

    curr_price = float(live_ltp) if (live_ltp is not None and pd.notna(live_ltp) and float(live_ltp) > 0) else float(closes.iloc[-1])
    curr_ma = float(valid_ma.iloc[-1])
    if curr_ma <= 0 or not np.isfinite(curr_ma):
        return default_res

    dist_pct = ((curr_price - curr_ma) / curr_ma) * 100.0
    ma_slope, slope_pct = _classify_slope(valid_ma, slope_lookback_weeks, slope_threshold_pct)

    if curr_price > curr_ma and (not require_slope or ma_slope == "RISING"):
        regime = "BULL"
        aligned_regime = "Stage 2"
    elif curr_price < curr_ma and (not require_slope or ma_slope == "FALLING"):
        regime = "BEAR"
        aligned_regime = "Stage 4"
    else:
        regime = "NEUTRAL"
        aligned_regime = "NEUTRAL"

    is_ext = abs(dist_pct) > float(overextended_pct)
    return {
        "regime": regime,
        "aligned_regime": aligned_regime,
        "stock_30w_sma": round(curr_ma, 2),
        "stock_30w_dist_pct": round(dist_pct, 2),
        "slope": ma_slope,
        "stock_30w_slope_pct": slope_pct,
        "is_extended": is_ext,
        "extended_flag": "⚠️ EXTENDED" if is_ext else "OK",
    }


def compute_30w_regime_series_for_backtest(
    df_daily: Optional[pd.DataFrame],
    ma_weeks: int = DEFAULT_MA_WEEKS,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Zero look-ahead Daily alignment of completed W-FRI 30-Week SMA (`sma_30w.shift(1)`).

    Ensures Monday-Thursday daily bars only see the completed prior Friday's 30W SMA.
    """
    if df_daily is None or df_daily.empty or "Close" not in df_daily.columns:
        return pd.DataFrame()

    closes = _ensure_datetime_series(df_daily["Close"])
    if closes.empty:
        return pd.DataFrame(index=df_daily.index)

    weekly = closes.resample("W-FRI").last()
    sma_30w_lag = weekly.rolling(window=int(ma_weeks)).mean().shift(1)
    prior_lag = sma_30w_lag.shift(int(slope_lookback_weeks))
    slope_4w_lag = ((sma_30w_lag - prior_lag) / prior_lag.replace(0, np.nan)) * 100.0
    thr = float(slope_threshold_pct)
    sma_slope_lag = slope_4w_lag >= thr
    sma_fall_lag = slope_4w_lag <= -thr

    w_frame = pd.DataFrame({
        "sma_30w_lagged": sma_30w_lag,
        "slope_4w_pct_lagged": slope_4w_lag,
        "sma_30w_rising_lagged": sma_slope_lag,
        "sma_30w_falling_lagged": sma_fall_lag,
    })

    # Reindex weekly Friday values forward onto daily timestamps without look-ahead
    daily_idx = closes.index
    aligned = w_frame.reindex(daily_idx.union(w_frame.index)).sort_index().ffill().reindex(daily_idx)
    aligned["dist_from_30w_pct"] = ((closes - aligned["sma_30w_lagged"]) / aligned["sma_30w_lagged"]) * 100.0

    bull_mask = closes > aligned["sma_30w_lagged"]
    bear_mask = closes < aligned["sma_30w_lagged"]
    if require_slope:
        bull_mask = bull_mask & aligned["sma_30w_rising_lagged"].fillna(False).astype(bool)
        bear_mask = bear_mask & aligned["sma_30w_falling_lagged"].fillna(False).astype(bool)

    aligned["regime_30w_lagged"] = np.where(
        bull_mask, "BULL", np.where(bear_mask, "BEAR", "NEUTRAL")
    )
    return aligned


def evaluate_smart_screening_filters(
    df_daily: Optional[pd.DataFrame],
    regime: str,
    ma_weeks: int = DEFAULT_MA_WEEKS,
) -> Dict[str, Any]:
    """Spec Section 6.1: Computes Stage Freshness, ATR% Sweet-Spot, and 50D Up/Down Volume Ratio."""
    default_out: Dict[str, Any] = {
        "weeks_since_30w_cross": 0,
        "freshness_tag": "INSUFFICIENT_DATA",
        "atr_14": np.nan,
        "atr_pct": np.nan,
        "atr_sweet_spot": False,
        "atr_avoid": False,
        "ud_vol_ratio_50d": np.nan,
        "vol_accum_ok": False,
    }
    if df_daily is None or not isinstance(df_daily, pd.DataFrame) or df_daily.empty or "Close" not in df_daily.columns:
        return default_out

    work = df_daily.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        try:
            work.index = pd.to_datetime(work.index)
        except Exception:
            return default_out
    if work.index.tz is not None:
        work.index = work.index.tz_localize(None)
    work = work.sort_index()
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=["Close"])
    if work.empty:
        return default_out

    # 1. Stage 2 / Stage 4 Freshness Counter
    stock_w = work["Close"].resample("W-FRI").last()
    sma_30w = stock_w.rolling(int(ma_weeks)).mean()
    above_30w = (stock_w > sma_30w)[sma_30w.notna() & stock_w.notna()]
    if above_30w.empty:
        weeks_since_cross = 0
        freshness_tag = "INSUFFICIENT_DATA"
    else:
        curr_side = bool(above_30w.iloc[-1])
        if (above_30w == curr_side).all():
            weeks_since_cross = int(len(above_30w))
        else:
            last_flip_idx = (above_30w != curr_side)[::-1].idxmax()
            pos = above_30w.index.get_loc(last_flip_idx)
            if isinstance(pos, slice):
                pos = pos.stop - 1
            elif isinstance(pos, (np.ndarray, list)):
                pos = int(np.flatnonzero(pos)[-1])
            weeks_since_cross = int(len(above_30w) - 1 - int(pos))
        freshness_tag = (
            "FRESH" if 1 <= weeks_since_cross <= 12
            else ("MATURE_TREND" if weeks_since_cross > 35 else "MID_STAGE")
        )

    # 2. ATR% Sweet-Spot (14-Day)
    if "High" in work.columns and "Low" in work.columns and len(work) >= 2:
        prev_c = work["Close"].shift(1)
        tr = pd.concat([
            work["High"] - work["Low"],
            (work["High"] - prev_c).abs(),
            (work["Low"] - prev_c).abs(),
        ], axis=1).max(axis=1)
        atr_14 = float(tr.ewm(span=14, adjust=False).mean().iloc[-1])
        last_close = float(work["Close"].iloc[-1])
        atr_pct = round((atr_14 / last_close) * 100.0, 2) if last_close > 0 and np.isfinite(atr_14) else np.nan
    else:
        atr_14 = np.nan
        atr_pct = np.nan
    atr_ok = bool(pd.notna(atr_pct) and 1.5 <= atr_pct <= 4.5)
    atr_avoid = bool(pd.notna(atr_pct) and (atr_pct < 1.2 or atr_pct > 5.5))

    # 3. 50-Day Up-Volume / Down-Volume Ratio
    if "Volume" in work.columns and len(work) >= 2:
        recent_50 = work.tail(50)
        up_vol = float(recent_50.loc[recent_50["Close"] > recent_50["Close"].shift(1), "Volume"].sum())
        dn_vol = float(recent_50.loc[recent_50["Close"] < recent_50["Close"].shift(1), "Volume"].sum())
        ud_vol_ratio = round(up_vol / max(dn_vol, 1.0), 2)
    else:
        ud_vol_ratio = np.nan

    reg_u = str(regime or "").strip().upper()
    if reg_u == "BULL":
        vol_ok = bool(pd.notna(ud_vol_ratio) and ud_vol_ratio >= 1.20)
    elif reg_u == "BEAR":
        vol_ok = bool(pd.notna(ud_vol_ratio) and ud_vol_ratio <= 0.85)
    else:
        vol_ok = False

    return {
        "weeks_since_30w_cross": int(weeks_since_cross),
        "freshness_tag": freshness_tag,
        "atr_14": round(atr_14, 2) if pd.notna(atr_14) else np.nan,
        "atr_pct": atr_pct,
        "atr_sweet_spot": atr_ok,
        "atr_avoid": atr_avoid,
        "ud_vol_ratio_50d": ud_vol_ratio,
        "vol_accum_ok": vol_ok,
    }


def evaluate_weekly_confirmation_and_chop(
    df_daily: Optional[pd.DataFrame],
    ma_weeks: int = DEFAULT_MA_WEEKS,
    chop_band_pct: float = DEFAULT_CHOP_BAND_PCT,
    live_ltp: Optional[float] = None,
) -> Dict[str, Any]:
    """Spec Section 7.3: Mid-week 30W SMA confirmation (ISO-week holiday-safe) and Chop-Zone whipsaw check."""
    default_out: Dict[str, Any] = {
        "weekly_confirm_status": "INSUFFICIENT_DATA",
        "warning_msg": None,
        "score_penalty": 0,
        "size_cap": 1.0,
        "is_chop_zone": False,
        "chop_badge": "",
        "flips_4w": 0,
    }
    if df_daily is None or not isinstance(df_daily, pd.DataFrame) or df_daily.empty or "Close" not in df_daily.columns:
        return default_out

    closes = _ensure_datetime_series(df_daily["Close"])
    if closes.empty:
        return default_out

    weekly_close = closes.resample("W-FRI").last().dropna()
    sma_30w = weekly_close.rolling(window=int(ma_weeks)).mean().dropna()
    common_idx = weekly_close.index.intersection(sma_30w.index)
    if len(common_idx) < 2:
        return default_out

    weekly_close = weekly_close.loc[common_idx]
    sma_30w = sma_30w.loc[common_idx]

    curr_dt = closes.index[-1]
    curr_px = float(live_ltp) if (live_ltp is not None and pd.notna(live_ltp) and float(live_ltp) > 0) else float(closes.iloc[-1])
    curr_30w = float(sma_30w.iloc[-1])
    if curr_30w <= 0 or not np.isfinite(curr_30w):
        return default_out

    # Holiday-safe check: compare ISO (year, week) to identify last strictly COMPLETED week
    latest_w_dt = weekly_close.index[-1]
    same_iso_week = curr_dt.isocalendar()[:2] == latest_w_dt.isocalendar()[:2]
    is_friday_close = curr_dt.day_of_week == 4
    prev_pos = len(common_idx) - 1 if (not same_iso_week or is_friday_close) else len(common_idx) - 2
    if prev_pos < 0:
        prev_pos = 0

    prev_w_close = float(weekly_close.iloc[prev_pos])
    prev_above = prev_w_close > float(sma_30w.iloc[prev_pos])
    daily_above = curr_px > curr_30w

    if daily_above and prev_above:
        status, warning, score_penalty, size_cap = "CONFIRMED_BULL", None, 0, 1.0
    elif daily_above and not prev_above:
        status, score_penalty, size_cap = "UNCONFIRMED_BULL", -10, 0.5
        warning = (
            f"Mid-week cross ABOVE 30W SMA (₹{curr_30w:.2f}). "
            f"Prior week closed BELOW at ₹{prev_w_close:.2f}. Wait for Friday close or use 50% pilot size."
        )
    elif not daily_above and not prev_above:
        status, warning, score_penalty, size_cap = "CONFIRMED_BEAR", None, 0, 1.0
    else:
        status, score_penalty, size_cap = "UNCONFIRMED_BEAR", -10, 0.5
        warning = (
            f"Mid-week cross BELOW 30W SMA (₹{curr_30w:.2f}). "
            f"Prior week closed ABOVE at ₹{prev_w_close:.2f}. Risk of Friday reclaim / bear trap."
        )

    # Chop-Zone / Whipsaw Check: within ±chop_band_pct of 30W SMA OR 2+ flips in last 4 completed weeks
    dist_pct = abs((curr_px - curr_30w) / curr_30w) * 100.0
    win_start = max(0, prev_pos - 3)
    recent_4w = weekly_close.iloc[win_start : prev_pos + 1] > sma_30w.iloc[win_start : prev_pos + 1]
    flips_4w = int(recent_4w.ne(recent_4w.shift(1)).sum() - 1) if len(recent_4w) >= 2 else 0
    is_chop_zone = bool((dist_pct <= float(chop_band_pct)) or (flips_4w >= 2))

    return {
        "weekly_confirm_status": status,
        "warning_msg": warning,
        "score_penalty": int(score_penalty),
        "size_cap": float(size_cap),
        "is_chop_zone": is_chop_zone,
        "chop_badge": "⚠️ CHOP_ZONE" if is_chop_zone else "",
        "flips_4w": flips_4w,
    }


def compute_market_breadth_throttle(
    daily_cache: Any,
    live_ltp_map: Optional[Dict[str, float]] = None,
    ma_weeks: int = DEFAULT_MA_WEEKS,
) -> Dict[str, Any]:
    """Spec Section 6 & 8: Computes % of F&O Universe > 30W SMA and portfolio Market Breadth Regime Throttle."""
    valid_count = 0
    above_count = 0
    if isinstance(daily_cache, dict):
        for sym, df_d in daily_cache.items():
            if df_d is None or not isinstance(df_d, pd.DataFrame) or df_d.empty or "Close" not in df_d.columns:
                continue
            closes = _ensure_datetime_series(df_d["Close"])
            if closes.empty:
                continue
            sma_30w = closes.resample("W-FRI").last().rolling(int(ma_weeks)).mean().dropna()
            if sma_30w.empty:
                continue
            curr_ma = float(sma_30w.iloc[-1])
            if curr_ma <= 0 or not np.isfinite(curr_ma):
                continue
            sym_k = str(sym).replace(".NS", "").strip().upper()
            ltp_override = (live_ltp_map or {}).get(sym_k)
            px = float(ltp_override) if (ltp_override is not None and pd.notna(ltp_override) and float(ltp_override) > 0) else float(closes.iloc[-1])
            valid_count += 1
            if px > curr_ma:
                above_count += 1

    if valid_count == 0:
        return {
            "fno_breadth_pct": np.nan,
            "above_30w_count": 0,
            "valid_count": 0,
            "breadth_regime": "UNKNOWN",
            "min_long_confluence_score": 0.0,
            "long_size_mult": 1.0,
        }

    breadth_pct = round((above_count / valid_count) * 100.0, 1)
    if breadth_pct > 65.0:
        breadth_regime = "RISK_ON_FULL_SIZE"
        min_long_score = 0.0
        long_mult = 1.0
    elif breadth_pct < 35.0:
        breadth_regime = "RISK_OFF_SHORTS_FOCUS"
        min_long_score = 80.0
        long_mult = 0.5
    else:
        breadth_regime = "NEUTRAL_SELECTIVE"
        min_long_score = 0.0
        long_mult = 1.0

    return {
        "fno_breadth_pct": breadth_pct,
        "above_30w_count": above_count,
        "valid_count": valid_count,
        "breadth_regime": breadth_regime,
        "min_long_confluence_score": min_long_score,
        "long_size_mult": long_mult,
    }


def classify_sector_30w_rotation_matrix(
    sector_regime: str,
    quadrant: str,
    bypass_30w_early_dist: bool = DEFAULT_BYPASS_EARLY_DIST,
) -> Dict[str, Any]:
    """Spec Section 3: Combines Sector 30W SMA with 4-Quadrant RRG Rotation."""
    reg = str(sector_regime or "").strip().upper()
    quad = str(quadrant or "").strip().lower()
    is_bull_q = any(k in quad for k in ("improving", "leading"))
    is_bear_q = any(k in quad for k in ("weakening", "lagging"))

    if reg == "BULL" and is_bull_q:
        return {
            "macro_verdict": "True Stage 2 Uptrend",
            "routing_action": "Prime Longs (Darvas Breakout, Squeeze Fire, 0.618 Long)",
            "allowed_direction": "BULL",
            "early_dist_short_allowed": False,
        }
    if reg == "BULL" and is_bear_q:
        return {
            "macro_verdict": "Pullback / Early Top",
            "routing_action": "Caution (Early-Dist Shorts Allowed)" if bypass_30w_early_dist else "Caution (Pause Fresh Longs)",
            "allowed_direction": "SHORT_OVERRIDE" if bypass_30w_early_dist else "NONE",
            "early_dist_short_allowed": bool(bypass_30w_early_dist),
        }
    if reg == "BEAR" and is_bear_q:
        return {
            "macro_verdict": "True Stage 4 Downtrend",
            "routing_action": "Prime Shorts (Darvas Breakdown, Mon 1H R1 Short, Squeeze Bear)",
            "allowed_direction": "BEAR",
            "early_dist_short_allowed": True,
        }
    if reg == "BEAR" and is_bull_q:
        return {
            "macro_verdict": "Bear-Market Rally",
            "routing_action": "Skip (Block Longs Until > 30W SMA)",
            "allowed_direction": "NONE",
            "early_dist_short_allowed": False,
        }
    return {
        "macro_verdict": "Neutral / Insufficient Data",
        "routing_action": "Hold / Monitor",
        "allowed_direction": "NONE",
        "early_dist_short_allowed": False,
    }


def check_stage0_stock_gate(
    symbol: str,
    df_daily: Optional[pd.DataFrame],
    sector_gates: Optional[Dict[str, Dict[str, Any]]] = None,
    primary_regime: str = "Bullish > 30W SMA",
    strict_sector_stock_align: bool = DEFAULT_STRICT_SECTOR_STOCK_ALIGN,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
    bypass_30w_early_dist: bool = DEFAULT_BYPASS_EARLY_DIST,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    chop_band_pct: float = DEFAULT_CHOP_BAND_PCT,
    live_ltp: Optional[float] = None,
    sector_quadrants: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Evaluates Stage 0A (Sector) + Stage 0B (Stock) gate decision for one symbol."""
    from sector_rotation_engine import STOCK_SECTOR_MAP

    sym_clean = str(symbol).replace(".NS", "").strip().upper()
    parent_sec = STOCK_SECTOR_MAP.get(sym_clean, "UNKNOWN")
    mode = _normalize_primary_regime(primary_regime)

    sec_info = (sector_gates or {}).get(parent_sec, {})
    sec_regime = str(sec_info.get("regime", "INSUFFICIENT_DATA")).upper()
    sec_dist = sec_info.get("dist_pct", np.nan)
    sec_atr_mult = sec_info.get("atr_mult", np.nan)
    sec_slope = str(sec_info.get("slope", "FLAT")).upper()
    sec_slope_pct = sec_info.get("slope_pct", np.nan)
    sec_slope_badge = format_30w_slope_badge(sec_slope, sec_slope_pct)
    sec_quad = (sector_quadrants or {}).get(parent_sec, "")
    matrix = classify_sector_30w_rotation_matrix(
        sec_regime, sec_quad, bypass_30w_early_dist=bypass_30w_early_dist
    )

    # Fast Stage 0A sector short-circuit before scanning constituent stock bars when strict alignment is enabled
    if mode != "OFF" and strict_sector_stock_align and sector_gates:
        if mode == "BULL" and sec_regime != "BULL":
            return {
                "passed": False,
                "skip_stage": "STAGE_0A",
                "parent_sector": parent_sec,
                "sector_30w_regime": sec_regime,
                "sector_30w_dist_pct": sec_dist,
                "sector_30w_atr_mult": sec_atr_mult,
                "stage0_verdict": matrix["macro_verdict"],
                "regime": "SKIPPED_0A",
                "aligned_regime": "SKIPPED_0A",
                "stock_30w_sma": np.nan,
                "stock_30w_dist_pct": np.nan,
                "stock_30w_atr_mult": np.nan,
                "atr_14": np.nan,
                "slope": "N/A",
                "stock_30w_slope_pct": np.nan,
                "is_extended": False,
                "extended_flag": "OK",
                "early_dist_override": False,
                "weekly_confirm_status": "SKIPPED_0A",
                "warning_msg": None,
                "score_penalty": 0,
                "size_cap": 1.0,
                "is_chop_zone": False,
                "chop_badge": "",
                "flips_4w": 0,
                "weeks_since_30w_cross": 0,
                "freshness_tag": "N/A",
                "atr_pct": np.nan,
                "atr_sweet_spot": False,
                "atr_avoid": False,
                "ud_vol_ratio_50d": np.nan,
                "vol_accum_ok": False,
            }
        if mode == "BEAR" and sec_regime != "BEAR" and not bypass_30w_early_dist:
            return {
                "passed": False,
                "skip_stage": "STAGE_0A",
                "parent_sector": parent_sec,
                "sector_30w_regime": sec_regime,
                "sector_30w_dist_pct": sec_dist,
                "sector_30w_atr_mult": sec_atr_mult,
                "stage0_verdict": matrix["macro_verdict"],
                "regime": "SKIPPED_0A",
                "aligned_regime": "SKIPPED_0A",
                "stock_30w_sma": np.nan,
                "stock_30w_dist_pct": np.nan,
                "stock_30w_atr_mult": np.nan,
                "atr_14": np.nan,
                "slope": "N/A",
                "stock_30w_slope_pct": np.nan,
                "is_extended": False,
                "extended_flag": "OK",
                "early_dist_override": False,
                "weekly_confirm_status": "SKIPPED_0A",
                "warning_msg": None,
                "score_penalty": 0,
                "size_cap": 1.0,
                "is_chop_zone": False,
                "chop_badge": "",
                "flips_4w": 0,
                "weeks_since_30w_cross": 0,
                "freshness_tag": "N/A",
                "atr_pct": np.nan,
                "atr_sweet_spot": False,
                "atr_avoid": False,
                "ud_vol_ratio_50d": np.nan,
                "vol_accum_ok": False,
            }
        if mode == "BOTH" and sec_regime not in ("BULL", "BEAR") and not bypass_30w_early_dist:
            return {
                "passed": False,
                "skip_stage": "STAGE_0A",
                "parent_sector": parent_sec,
                "sector_30w_regime": sec_regime,
                "sector_30w_dist_pct": sec_dist,
                "sector_30w_atr_mult": sec_atr_mult,
                "stage0_verdict": matrix["macro_verdict"],
                "regime": "SKIPPED_0A",
                "aligned_regime": "SKIPPED_0A",
                "stock_30w_sma": np.nan,
                "stock_30w_dist_pct": np.nan,
                "stock_30w_atr_mult": np.nan,
                "atr_14": np.nan,
                "slope": "N/A",
                "stock_30w_slope_pct": np.nan,
                "is_extended": False,
                "extended_flag": "OK",
                "early_dist_override": False,
                "weekly_confirm_status": "SKIPPED_0A",
                "warning_msg": None,
                "score_penalty": 0,
                "size_cap": 1.0,
                "is_chop_zone": False,
                "chop_badge": "",
                "flips_4w": 0,
                "weeks_since_30w_cross": 0,
                "freshness_tag": "N/A",
                "atr_pct": np.nan,
                "atr_sweet_spot": False,
                "atr_avoid": False,
                "ud_vol_ratio_50d": np.nan,
                "vol_accum_ok": False,
            }

    # Stage 0B: Stock 30-Week SMA check
    st_res = evaluate_30w_ma_gatekeeper(
        df_daily=df_daily,
        ma_weeks=ma_weeks,
        require_slope=require_slope,
        slope_lookback_weeks=slope_lookback_weeks,
        slope_threshold_pct=slope_threshold_pct,
        overextended_pct=overextended_pct,
        is_backtest=False,
        live_ltp=live_ltp,
    )
    st_regime = st_res["regime"]

    passed = True
    early_dist_override = False
    if mode != "OFF":
        if mode == "BULL":
            passed = (st_regime == "BULL") and (
                not strict_sector_stock_align or not sector_gates or sec_regime == "BULL"
            )
        elif mode == "BEAR":
            if bypass_30w_early_dist:
                # Allow early-distribution Stage 3 setups even while stock/sector still > 30W
                passed = st_regime in ("BEAR", "BULL", "NEUTRAL")
                early_dist_override = st_regime != "BEAR"
            else:
                passed = (st_regime == "BEAR") and (
                    not strict_sector_stock_align or not sector_gates or sec_regime == "BEAR"
                )
        else:  # BOTH
            if strict_sector_stock_align and sector_gates:
                passed = (st_regime in ("BULL", "BEAR")) and (st_regime == sec_regime)
                if not passed and bypass_30w_early_dist and sec_regime in ("BULL", "NEUTRAL"):
                    passed = True
                    early_dist_override = True
            else:
                passed = st_regime in ("BULL", "BEAR") or bool(bypass_30w_early_dist)

    smart = evaluate_smart_screening_filters(df_daily=df_daily, regime=st_regime, ma_weeks=ma_weeks)
    conf_chop = evaluate_weekly_confirmation_and_chop(
        df_daily=df_daily,
        ma_weeks=ma_weeks,
        chop_band_pct=chop_band_pct,
        live_ltp=live_ltp,
    )

    sma_val = st_res.get("stock_30w_sma", np.nan)
    atr_14_val = smart.get("atr_14", np.nan)
    px_ref = np.nan
    if live_ltp is not None and pd.notna(live_ltp) and float(live_ltp) > 0:
        px_ref = float(live_ltp)
    elif df_daily is not None and isinstance(df_daily, pd.DataFrame) and not df_daily.empty and "Close" in df_daily.columns:
        try:
            px_ref = float(pd.to_numeric(df_daily["Close"], errors="coerce").dropna().iloc[-1])
        except Exception:
            px_ref = np.nan
    stock_atr_mult = (
        round((px_ref - float(sma_val)) / float(atr_14_val), 2)
        if pd.notna(px_ref) and pd.notna(sma_val) and pd.notna(atr_14_val) and float(atr_14_val) > 0
        else np.nan
    )

    return {
        "passed": bool(passed),
        "skip_stage": "NONE" if passed else "STAGE_0B",
        "parent_sector": parent_sec,
        "sector_30w_regime": sec_regime,
        "sector_30w_dist_pct": sec_dist,
        "sector_30w_atr_mult": sec_atr_mult,
        "sector_30w_slope": sec_slope,
        "sector_30w_slope_pct": sec_slope_pct,
        "sector_slope_badge": sec_slope_badge,
        "stock_30w_atr_mult": stock_atr_mult,
        "stock_slope_badge": format_30w_slope_badge(st_res.get("slope"), st_res.get("stock_30w_slope_pct")),
        "stage0_verdict": matrix["macro_verdict"],
        "early_dist_override": early_dist_override,
        **st_res,
        **smart,
        **conf_chop,
    }


def save_sector_gates_parquet(
    sector_gates: Dict[str, Dict[str, Any]],
    benchmark_ticker: str = "^CRSLDX",
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    cache_path: Optional[Path] = None,
) -> Path:
    """Persist Stage 0A Sector 30W gates to `sector_gates_daily.parquet` for O(1) lookups."""
    path = cache_path or SECTOR_GATES_PARQUET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    rows = []
    for sec_key, info in (sector_gates or {}).items():
        rows.append({
            "Sector_Key": str(sec_key),
            "regime": str(info.get("regime", "INSUFFICIENT_DATA")),
            "sma_30w": info.get("sma_30w", np.nan),
            "dist_pct": info.get("dist_pct", np.nan),
            "atr_mult": info.get("atr_mult", np.nan),
            "slope": str(info.get("slope", "FLAT")),
            "slope_pct": info.get("slope_pct", np.nan),
            "status_label": str(info.get("status_label", "N/A")),
            "_meta_cached_ist_date": now_ist.strftime("%Y-%m-%d"),
            "_meta_benchmark": str(benchmark_ticker),
            "_meta_require_slope": bool(require_slope),
            "_meta_ma_weeks": int(ma_weeks),
            "_meta_slope_lookback_weeks": int(slope_lookback_weeks),
            "_meta_slope_threshold_pct": float(slope_threshold_pct),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return path


def load_sector_gates_parquet(
    benchmark_ticker: str = "^CRSLDX",
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    cache_path: Optional[Path] = None,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Load cached Stage 0A Sector 30W gates if fresh for today's IST session (and post-16:00 close)."""
    path = cache_path or SECTOR_GATES_PARQUET_PATH
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.empty or "_meta_cached_ist_date" not in df.columns or "_meta_slope_threshold_pct" not in df.columns:
            return None
        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        mtime_ist = datetime.fromtimestamp(path.stat().st_mtime, ZoneInfo("Asia/Kolkata"))
        if str(df["_meta_cached_ist_date"].iloc[0]) != now_ist.strftime("%Y-%m-%d"):
            return None
        if now_ist.hour >= 16 and mtime_ist.date() == now_ist.date() and mtime_ist.hour < 16:
            return None
        if (
            str(df["_meta_benchmark"].iloc[0]) != str(benchmark_ticker)
            or bool(df["_meta_require_slope"].iloc[0]) != bool(require_slope)
            or int(df["_meta_ma_weeks"].iloc[0]) != int(ma_weeks)
            or int(df.get("_meta_slope_lookback_weeks", pd.Series([DEFAULT_SLOPE_LOOKBACK_WEEKS])).iloc[0]) != int(slope_lookback_weeks)
            or abs(float(df["_meta_slope_threshold_pct"].iloc[0]) - float(slope_threshold_pct)) > 1e-6
        ):
            return None
        out: Dict[str, Dict[str, Any]] = {}
        for _, r in df.iterrows():
            out[str(r["Sector_Key"])] = {
                "regime": str(r["regime"]),
                "sma_30w": float(r["sma_30w"]) if pd.notna(r["sma_30w"]) else np.nan,
                "dist_pct": float(r["dist_pct"]) if pd.notna(r["dist_pct"]) else np.nan,
                "atr_mult": float(r["atr_mult"]) if ("atr_mult" in r and pd.notna(r["atr_mult"])) else np.nan,
                "slope": str(r["slope"]),
                "slope_pct": float(r["slope_pct"]) if ("slope_pct" in r and pd.notna(r["slope_pct"])) else np.nan,
                "status_label": str(r["status_label"]),
            }
        return out
    except Exception:
        return None


def get_or_compute_sector_30w_gates(
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    benchmark_ticker: str = "^CRSLDX",
    sector_closes: Optional[pd.DataFrame] = None,
    use_parquet_cache: bool = True,
    cache_path: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return Stage 0A sector 30W gates via O(1) Parquet lookup or compute from 1Y sectoral closes."""
    if use_parquet_cache:
        cached = load_sector_gates_parquet(
            benchmark_ticker=benchmark_ticker,
            require_slope=require_slope,
            ma_weeks=ma_weeks,
            slope_lookback_weeks=slope_lookback_weeks,
            slope_threshold_pct=slope_threshold_pct,
            cache_path=cache_path,
        )
        if cached:
            return cached

    if sector_closes is None or sector_closes.empty:
        from sector_rotation_engine import SECTOR_INDEX_CONFIG, build_media_equal_weight_proxy, _extract_close_from_raw, MEDIA_PROXY_CONSTITUENTS
        from fo_stocks import get_yf_symbol

        tickers = [meta["feed_symbol"] for meta in SECTOR_INDEX_CONFIG.values() if meta["feed_symbol"] != "CUSTOM_EW_MEDIA"]
        tickers.extend(get_yf_symbol(s) for s in MEDIA_PROXY_CONSTITUENTS)
        try:
            raw = yf.download(list(dict.fromkeys(tickers)), period="1y", interval="1d", progress=False, threads=True)
        except Exception:
            try:
                raw = yf.download(list(dict.fromkeys(tickers)), period="1y", interval="1d", progress=False, threads=False)
            except Exception:
                raw = pd.DataFrame()
        sec_map: Dict[str, pd.Series] = {}
        if raw is not None and not raw.empty:
            for k, meta in SECTOR_INDEX_CONFIG.items():
                if meta["feed_symbol"] == "CUSTOM_EW_MEDIA":
                    continue
                s = _extract_close_from_raw(raw, meta["feed_symbol"])
                if s is not None and not s.empty:
                    sec_map[k] = s
            m_dict = {}
            for m_sym in MEDIA_PROXY_CONSTITUENTS:
                s_m = _extract_close_from_raw(raw, get_yf_symbol(m_sym))
                if s_m is not None and not s_m.empty:
                    m_dict[m_sym] = s_m
            proxy = build_media_equal_weight_proxy(m_dict, MEDIA_PROXY_CONSTITUENTS)
            if not proxy.empty:
                sec_map["NIFTY_MEDIA"] = proxy
        sector_closes = pd.DataFrame(sec_map)

    if sector_closes is None or sector_closes.empty:
        return {}

    gates = evaluate_sector_30w_gates(
        sector_closes,
        ma_weeks=ma_weeks,
        require_slope=require_slope,
        slope_lookback_weeks=slope_lookback_weeks,
        slope_threshold_pct=slope_threshold_pct,
        is_backtest=False,
    )
    if use_parquet_cache and gates:
        try:
            save_sector_gates_parquet(
                gates,
                benchmark_ticker=benchmark_ticker,
                require_slope=require_slope,
                ma_weeks=ma_weeks,
                slope_lookback_weeks=slope_lookback_weeks,
                slope_threshold_pct=slope_threshold_pct,
                cache_path=cache_path,
            )
        except Exception:
            pass
    return gates


def _slice_daily_cache(daily_cache: Any, symbol: str) -> Optional[pd.DataFrame]:
    if daily_cache is None:
        return None
    sym_u = str(symbol).replace(".NS", "").strip().upper()
    if isinstance(daily_cache, dict):
        val = daily_cache.get(sym_u)
        return val if val is not None else daily_cache.get(f"{sym_u}.NS")
    if isinstance(daily_cache, pd.DataFrame) and not daily_cache.empty:
        yf_t = f"{sym_u}.NS"
        try:
            if isinstance(daily_cache.columns, pd.MultiIndex):
                if yf_t in daily_cache.columns.levels[0]:
                    return daily_cache[yf_t].dropna(how="all")
                if "Ticker" in daily_cache.columns.names:
                    return daily_cache.xs(yf_t, axis=1, level="Ticker").dropna(how="all")
        except Exception:
            return None
    return None


def filter_dataframe_by_stage0(
    df: Optional[pd.DataFrame],
    daily_cache: Any,
    sector_gates: Optional[Dict[str, Dict[str, Any]]] = None,
    primary_regime: str = "Bullish > 30W SMA",
    strict_sector_stock_align: bool = DEFAULT_STRICT_SECTOR_STOCK_ALIGN,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
    bypass_30w_early_dist: bool = DEFAULT_BYPASS_EARLY_DIST,
    symbol_col: str = "Symbol",
    ltp_col: str = "LTP",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply Stage 0 Dual 30W SMA Gatekeeper to any Screener DataFrame and annotate 30W columns."""
    stats = {"input_count": 0, "passed_count": 0, "skipped_0a": 0, "skipped_0b": 0}
    if df is None or df.empty or symbol_col not in df.columns:
        return (pd.DataFrame() if df is None else df.copy()), stats

    stats["input_count"] = len(df)
    keep_rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        sym = str(row.get(symbol_col, "")).strip()
        ltp_val = row.get(ltp_col, np.nan)
        df_d = _slice_daily_cache(daily_cache, sym)
        gate = check_stage0_stock_gate(
            symbol=sym,
            df_daily=df_d,
            sector_gates=sector_gates,
            primary_regime=primary_regime,
            strict_sector_stock_align=strict_sector_stock_align,
            require_slope=require_slope,
            slope_lookback_weeks=slope_lookback_weeks,
            slope_threshold_pct=slope_threshold_pct,
            overextended_pct=overextended_pct,
            bypass_30w_early_dist=bypass_30w_early_dist,
            live_ltp=float(ltp_val) if pd.notna(ltp_val) else None,
        )
        if not gate["passed"]:
            if gate["skip_stage"] == "STAGE_0A":
                stats["skipped_0a"] += 1
            else:
                stats["skipped_0b"] += 1
            continue

        row_dict = row.to_dict()
        row_dict["Aligned_Regime"] = gate["aligned_regime"]
        row_dict["Stock_30W_SMA"] = gate["stock_30w_sma"]
        row_dict["Stock_30W_Dist%"] = gate["stock_30w_dist_pct"]
        row_dict["Stock_30W_Slope"] = gate["slope"]
        row_dict["Stock_30W_Slope%"] = gate["stock_30w_slope_pct"]
        row_dict["stock_slope_badge"] = gate.get(
            "stock_slope_badge",
            format_30w_slope_badge(gate["slope"], gate["stock_30w_slope_pct"]),
        )
        row_dict["Is_Extended"] = gate["is_extended"]
        row_dict["Extended_Flag"] = gate["extended_flag"]
        row_dict["Sector_30W_Regime"] = gate["sector_30w_regime"]
        row_dict["Sector_30W_Dist%"] = gate["sector_30w_dist_pct"]
        row_dict["Sector_30W_Slope"] = gate.get("sector_30w_slope", "FLAT")
        row_dict["Sector_30W_Slope%"] = gate.get("sector_30w_slope_pct", np.nan)
        row_dict["sector_slope_badge"] = gate.get(
            "sector_slope_badge",
            format_30w_slope_badge(gate.get("sector_30w_slope", "FLAT"), gate.get("sector_30w_slope_pct", np.nan)),
        )
        row_dict["Stage0_Matrix_Verdict"] = gate["stage0_verdict"]
        row_dict["Weekly_Confirm_Status"] = gate["weekly_confirm_status"]
        row_dict["Weekly_Confirm_Warning"] = gate["warning_msg"]
        row_dict["Stage0_Score_Penalty"] = gate["score_penalty"]
        row_dict["Stage0_Size_Cap"] = gate["size_cap"]
        row_dict["Is_Chop_Zone"] = gate["is_chop_zone"]
        row_dict["Chop_Zone_Badge"] = gate["chop_badge"]
        row_dict["Weeks_Since_30W_Cross"] = gate["weeks_since_30w_cross"]
        row_dict["Freshness_Tag"] = gate["freshness_tag"]
        row_dict["ATR%_14D"] = gate["atr_pct"]
        row_dict["ATR_Sweet_Spot"] = gate["atr_sweet_spot"]
        row_dict["UD_Vol_Ratio_50D"] = gate["ud_vol_ratio_50d"]
        row_dict["Vol_Accum_OK"] = gate["vol_accum_ok"]
        keep_rows.append(row_dict)

    stats["passed_count"] = len(keep_rows)
    if not keep_rows:
        out_empty = df.iloc[0:0].copy()
        for col in (
            "Aligned_Regime", "Stock_30W_SMA", "Stock_30W_Dist%", "Stock_30W_Slope", "Stock_30W_Slope%",
            "Is_Extended", "Extended_Flag", "Sector_30W_Regime", "Sector_30W_Dist%",
            "Stage0_Matrix_Verdict", "Weekly_Confirm_Status", "Weekly_Confirm_Warning",
            "Stage0_Score_Penalty", "Stage0_Size_Cap", "Is_Chop_Zone", "Chop_Zone_Badge",
            "Weeks_Since_30W_Cross", "Freshness_Tag", "ATR%_14D", "ATR_Sweet_Spot",
            "UD_Vol_Ratio_50D", "Vol_Accum_OK",
        ):
            if col not in out_empty.columns:
                out_empty[col] = pd.Series(dtype=object)
        return out_empty, stats
    return pd.DataFrame(keep_rows).reset_index(drop=True), stats


def merge_stage0_columns_from_ref(
    target_df: Optional[pd.DataFrame],
    ref_df: Optional[pd.DataFrame],
    symbol_col: str = "Symbol",
) -> pd.DataFrame:
    """Attach Stage 0 30W columns onto secondary scan DataFrames matched by normalized Symbol."""
    if target_df is None or not isinstance(target_df, pd.DataFrame):
        return pd.DataFrame()
    out = target_df.copy()
    stage0_cols = [
        "Aligned_Regime", "Stock_30W_SMA", "Stock_30W_Dist%", "Stock_30W_Slope%",
        "Extended_Flag", "Weekly_Confirm_Status", "Is_Chop_Zone", "Chop_Zone_Badge",
        "Freshness_Tag", "ATR%_14D", "UD_Vol_Ratio_50D",
    ]
    if out.empty or ref_df is None or not isinstance(ref_df, pd.DataFrame) or ref_df.empty:
        return out
    if symbol_col not in out.columns or "Symbol" not in ref_df.columns:
        return out

    ref_clean = ref_df.copy()
    ref_clean["_sym_key"] = ref_clean["Symbol"].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
    ref_clean = ref_clean.drop_duplicates(subset=["_sym_key"], keep="first").set_index("_sym_key")

    tgt_keys = out[symbol_col].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
    for col in stage0_cols:
        if col not in ref_clean.columns:
            continue
        mapped = tgt_keys.map(ref_clean[col])
        if col not in out.columns:
            out[col] = mapped.values
        else:
            out[col] = out[col].where(out[col].notna(), mapped.values)
    return out


_PRICE_ANCHOR_PRIORITY = (
    "Day Chg %", "Today Chg %", "Chg %", "Chg%",
    "LTP (₹)", "Current (₹)", "Today Close / LTP (₹)", "LTP",
    "Spot Close", "Spot_Close", "Current_Price", "Close",
    "1H_Close", "Day_Close", "Daily_Open", "Open",
    "Symbol", "Index", "Ticker", "Index / Sector",
)


def _find_near_price_insert_pos(columns: List[str]) -> int:
    """Return 0-based index right after the Price / Chg% column cluster."""
    col_set = set(columns)
    for anchor in _PRICE_ANCHOR_PRIORITY:
        if anchor in col_set:
            return columns.index(anchor) + 1
    return min(1, len(columns))


def _resolve_30w_series(
    df: pd.DataFrame,
    source_df: Optional[pd.DataFrame],
    col_name: str,
) -> Optional[pd.Series]:
    if col_name in df.columns:
        return df[col_name]
    if source_df is None or not isinstance(source_df, pd.DataFrame) or col_name not in source_df.columns:
        return None
    if len(source_df) == len(df) and list(source_df.index) == list(df.index):
        return source_df[col_name]
    for key_col in ("Symbol", "Index", "Ticker", "Index / Sector"):
        if key_col in df.columns:
            src_key = key_col if key_col in source_df.columns else ("Symbol" if "Symbol" in source_df.columns else None)
            if src_key:
                lkp = source_df.drop_duplicates(subset=[src_key]).set_index(src_key)[col_name]
                return df[key_col].map(lkp)
    if len(source_df) == len(df):
        return pd.Series(source_df[col_name].values, index=df.index)
    return None


def attach_30w_columns_near_price(
    display_df: Optional[pd.DataFrame],
    source_df: Optional[pd.DataFrame] = None,
    currency: str = "₹",
    index_mode: bool = False,
    preformatted: bool = False,
    fmt_dict: Optional[Dict[str, str]] = None,
    col_labels: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Ensure 30W SMA columns are present and positioned immediately next to Price / LTP columns."""
    if display_df is None or not isinstance(display_df, pd.DataFrame):
        return pd.DataFrame()
    out = display_df.copy()

    sma_src = "Index_30W_SMA" if index_mode else "Stock_30W_SMA"
    dist_src = "Index_30W_Dist%" if index_mode else "Stock_30W_Dist%"
    slope_src = "Index_30W_Slope%" if index_mode else "Stock_30W_Slope%"
    reg_src = "Aligned_Regime"

    s_reg = _resolve_30w_series(out, source_df, reg_src)
    s_slope = _resolve_30w_series(out, source_df, slope_src)
    s_sma = _resolve_30w_series(out, source_df, sma_src)
    s_dist = _resolve_30w_series(out, source_df, dist_src)
    if s_reg is None and s_slope is None and s_sma is None and s_dist is None:
        return out

    sma_lbl = f"30W SMA ({currency})" if currency else "30W SMA"
    if preformatted:
        target_reg = "30W Regime"
        target_slope = "30W Slope %"
        target_sma = sma_lbl
        target_dist = "30W Dist %"
        if s_reg is not None:
            out[target_reg] = s_reg.fillna("N/A").astype(str).values
        if s_slope is not None:
            slope_num = pd.to_numeric(s_slope, errors="coerce")
            out[target_slope] = slope_num.map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A").values
        if s_sma is not None:
            sma_num = pd.to_numeric(s_sma, errors="coerce")
            out[target_sma] = sma_num.map(
                lambda x: f"{currency}{x:,.2f}" if currency and pd.notna(x) else (f"{x:,.2f}" if pd.notna(x) else "N/A")
            ).values
        if s_dist is not None:
            dist_num = pd.to_numeric(s_dist, errors="coerce")
            out[target_dist] = dist_num.map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A").values
    else:
        lbl_map = col_labels or {}
        target_reg = lbl_map.get(reg_src, reg_src)
        target_slope = lbl_map.get(slope_src, slope_src)
        target_sma = lbl_map.get(sma_src, sma_src)
        target_dist = lbl_map.get(dist_src, dist_src)
        if s_reg is not None:
            out[target_reg] = s_reg.values
        if s_slope is not None:
            out[target_slope] = pd.to_numeric(s_slope, errors="coerce").values
        if s_sma is not None:
            out[target_sma] = pd.to_numeric(s_sma, errors="coerce").values
        if s_dist is not None:
            out[target_dist] = pd.to_numeric(s_dist, errors="coerce").values
        if fmt_dict is not None:
            if target_slope in out.columns and target_slope not in fmt_dict:
                fmt_dict[target_slope] = "{:+.2f}%"
            if target_sma in out.columns and target_sma not in fmt_dict:
                fmt_dict[target_sma] = f"{currency}{{:.2f}}" if currency else "{:,.2f}"
            if target_dist in out.columns and target_dist not in fmt_dict:
                fmt_dict[target_dist] = "{:+.2f}%"

    injected = [c for c in (target_reg, target_slope, target_sma, target_dist) if c in out.columns]
    if not injected:
        return out

    remaining = [c for c in out.columns if c not in injected]
    ins_pos = _find_near_price_insert_pos(remaining)
    ordered = remaining[:ins_pos] + injected + remaining[ins_pos:]
    return out[ordered]


def evaluate_index_30w_row(
    df_daily: Optional[pd.DataFrame],
    live_ltp: Optional[float] = None,
    primary_regime: str = "Bullish > 30W SMA",
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
) -> Dict[str, Any]:
    """Evaluate a single NSE index against its 30W SMA and Stage 0 index regime filter."""
    mode = _normalize_primary_regime(primary_regime)
    gate = evaluate_30w_ma_gatekeeper(
        df_daily=df_daily,
        require_slope=require_slope,
        slope_lookback_weeks=slope_lookback_weeks,
        slope_threshold_pct=slope_threshold_pct,
        overextended_pct=overextended_pct,
        live_ltp=live_ltp,
    )
    regime = gate["regime"]
    if mode == "OFF":
        passed = True
    elif mode == "BULL":
        passed = regime == "BULL"
    elif mode == "BEAR":
        passed = regime == "BEAR"
    else:
        passed = regime in ("BULL", "BEAR")
    return {
        "passed": bool(passed),
        "aligned_regime": gate["aligned_regime"],
        "index_30w_sma": gate["stock_30w_sma"],
        "index_30w_dist_pct": gate["stock_30w_dist_pct"],
        "slope": gate["slope"],
        "slope_pct": gate["stock_30w_slope_pct"],
        "is_extended": gate["is_extended"],
        "extended_flag": gate["extended_flag"],
    }


def render_stage0_sidebar_controls(key_prefix: str = "stage0", on_regime_change: Optional[Any] = None) -> Dict[str, Any]:
    """Shared Streamlit sidebar controls for Stage 0 Dual 30-Week SMA Gatekeeper across all screeners."""
    import streamlit as st

    st.sidebar.markdown("---")
    st.sidebar.subheader("🛡️ Stage 0: Dual 30-Week SMA Gatekeeper")
    _sb_kw: Dict[str, Any] = {}
    if on_regime_change is not None:
        _sb_kw["on_change"] = on_regime_change
    primary_regime = st.sidebar.selectbox(
        "Primary Regime (30W SMA)",
        options=PRIMARY_REGIME_OPTIONS,
        index=0,
        key=f"{key_prefix}_primary_regime",
        help="Stage 0 Gatekeeper: enforces Stage 2 (Close > 30W SMA) / Stage 4 (Close < 30W SMA) before running secondary setups.",
        **_sb_kw,
    )
    strict_align = st.sidebar.checkbox(
        "Strict Sector + Stock 30W Alignment",
        value=True,
        key=f"{key_prefix}_strict_align",
        help="Requires both the parent NSE Sectoral Index and the stock to be in the same 30W SMA regime.",
    )
    require_slope = st.sidebar.checkbox(
        "Require Rising / Falling 30W Slope",
        value=True,
        key=f"{key_prefix}_require_slope",
        help="Requires RISING 4W 30W-SMA slope (>= +threshold%) for BULL or FALLING (<= -threshold%) for BEAR to skip FLAT bases.",
    )
    slope_threshold_pct = float(st.sidebar.slider(
        "4W Slope FLAT Dead-Zone (±%)",
        min_value=0.05,
        max_value=1.00,
        value=float(DEFAULT_SLOPE_THRESHOLD_PCT),
        step=0.05,
        key=f"{key_prefix}_slope_threshold_pct",
        help="Minimum 4-week % change required to exit the FLAT dead-zone (e.g. 0.15% defensives, 0.25% standard, 0.40% high-beta).",
    ))
    bypass_early_dist = st.sidebar.checkbox(
        "Bypass 30W for Stage 3 Early-Dist Shorts",
        value=False,
        key=f"{key_prefix}_bypass_early_dist",
        help="Allows Stage 3 52W High -> 50 EMA Breakdown shorts to run even when price is still above 30W SMA.",
    )
    return {
        "primary_regime": primary_regime,
        "strict_align": strict_align,
        "require_slope": require_slope,
        "slope_threshold_pct": slope_threshold_pct,
        "bypass_early_dist": bypass_early_dist,
    }


def render_live_breadth_throttle_pill(
    breadth_info: Optional[Dict[str, Any]],
    override_key: str = "breadth_throttle_override",
) -> bool:
    """Screener V2 Blueprint Sec 1: Pinned top header status pill with active throttle rules + 1-click Override Popover."""
    if not breadth_info or pd.isna(breadth_info.get("fno_breadth_pct", np.nan)):
        return False
    import html
    import streamlit as st

    b_pct = float(breadth_info["fno_breadth_pct"])
    above_cnt = int(breadth_info.get("above_30w_count", 0))
    total_cnt = int(breadth_info.get("valid_count", 0))
    b_reg = str(breadth_info.get("breadth_regime", "NEUTRAL_SELECTIVE"))
    is_override = bool(st.session_state.get(override_key, False))

    ad_avail = bool(breadth_info.get("ad_available", False))
    ad_mom = pd.to_numeric(breadth_info.get("weinstein_mom_idx", np.nan), errors="coerce")
    ad_osc = pd.to_numeric(breadth_info.get("ad_osc_10_30", np.nan), errors="coerce")
    ad_div = bool(breadth_info.get("bearish_ad_divergence", False))
    ad_reg_lbl = str(breadth_info.get("ad_regime", "Neutral") or "Neutral")
    is_ad_bear = bool(ad_avail and pd.notna(ad_mom) and float(ad_mom) < 0.0)

    if b_pct > 65.0 and not is_ad_bear:
        tier_label, color, bg, border, rule_txt = (
            "Risk-On", "#10B981", "rgba(16, 185, 129, 0.12)", "#10B981",
            "Narrowing A/D Divergence: S3 Climax override auto-enabled" if ad_div else "Full-size longs permitted",
        )
    elif b_pct < 35.0 or is_ad_bear:
        tier_label, color, bg, border, rule_txt = (
            "Defensive", "#EF4444", "rgba(239, 68, 68, 0.12)", "#EF4444",
            (
                "Bearish A/D Momentum (200D < 0): Longs Score ≥ 80 • Shorts primary"
                if (is_ad_bear and not is_override)
                else (
                    "Auto-Throttle Active: Longs require Score ≥ 80 (Shorts favored)"
                    if not is_override
                    else "⚠️ Manual Override ACTIVE: Long ≥ 80 gate bypassed"
                )
            ),
        )
    else:
        tier_label, color, bg, border, rule_txt = (
            "Selective", "#F59E0B", "rgba(245, 158, 11, 0.12)", "#F59E0B",
            "Narrowing A/D Divergence: S3 Climax override auto-enabled" if ad_div else "Selective longs / standard sizing",
        )

    ad_mom_html = ""
    if ad_avail and pd.notna(ad_mom):
        mom_f = float(ad_mom)
        mom_col = "#10B981" if mom_f > 0 else ("#FB7185" if mom_f < 0 else "#94A3B8")
        ad_mom_html = (
            f" &nbsp;|&nbsp; A/D Mom (200D): "
            f"<span style='color:{mom_col}; font-variant-numeric:tabular-nums;'>{mom_f:+.1f}</span>"
        )
    div_badge_html = (
        " &nbsp;<span style='background:rgba(245,158,11,0.20); color:#FCD34D; border:1px solid rgba(245,158,11,0.55); "
        "border-radius:999px; padding:1px 8px; font-size:0.74rem; font-weight:700; white-space:nowrap;'>⚠️ A/D Divergence</span>"
        if ad_div else ""
    )

    woe_score = breadth_info.get("woe_score")
    woe_tier = str(breadth_info.get("woe_tier", "") or "").upper()
    woe_action = str(breadth_info.get("woe_action", "") or "")
    n_struct_lbl = str(breadth_info.get("nifty_structure_label", "") or "")
    nh_cnt = int(breadth_info.get("new_highs", 0) or 0)
    nl_cnt = int(breadth_info.get("new_lows", 0) or 0)
    net_nhnl = int(breadth_info.get("net_nh_nl", 0) or 0)
    nhnl_div = bool(breadth_info.get("nh_nl_divergence", False))
    n_mvah = pd.to_numeric(breadth_info.get("nifty_monthly_vah", np.nan), errors="coerce")
    n_mval = pd.to_numeric(breadth_info.get("nifty_monthly_val", np.nan), errors="coerce")
    n_mpoc = pd.to_numeric(breadth_info.get("nifty_monthly_poc", np.nan), errors="coerce")

    woe_badge_html = ""
    if woe_score is not None and woe_tier:
        w_col, w_bg = (
            ("#10B981", "rgba(16,185,129,0.16)")
            if woe_tier == "BULL_CONFIRMED"
            else (("#FBBF24", "rgba(245,158,11,0.16)") if woe_tier == "NEUTRAL_MIXED" else ("#FB7185", "rgba(239,68,68,0.18)"))
        )
        woe_badge_html = (
            f" &nbsp;<span style='background:{w_bg}; color:{w_col}; border:1px solid {w_col}; "
            f"border-radius:999px; padding:1px 8px; font-size:0.74rem; font-weight:700; white-space:nowrap;'>"
            f"WoE: {int(woe_score)}/4 {html.escape(woe_tier)}</span>"
        )
    nifty_badge_html = (
        f" &nbsp;<span style='background:rgba(56,189,248,0.12); color:#7DD3FC; border:1px solid rgba(56,189,248,0.38); "
        f"border-radius:999px; padding:1px 8px; font-size:0.72rem; font-weight:600; white-space:nowrap;'>"
        f"Nifty: {html.escape(n_struct_lbl)}</span>"
        if n_struct_lbl else ""
    )

    c_pulse, c_pop = st.columns([4.2, 1.3], gap="small")
    with c_pulse:
        ov_tag = " &bull; <span style='color:#FBBF24;'>OVERRIDE ON</span>" if ((b_pct < 35.0 or is_ad_bear) and is_override) else ""
        pulse_html = (
            f'<div style="background:{bg}; border:1px solid {border}; border-radius:10px; padding:10px 14px; margin-bottom:6px; '
            f'display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px 12px;">'
            f'<div style="font-size:0.90rem; font-weight:700; color:#EAECEF; line-height:1.45; display:flex; flex-wrap:wrap; align-items:center; gap:4px 6px;">'
            f'<span>📡 Breadth: <span style="color:{color}; font-variant-numeric:tabular-nums;">{b_pct:.1f}% ({tier_label})</span> '
            f'<span style="font-size:0.78rem; color:#94A3B8; font-weight:500;">({above_cnt}/{total_cnt} &gt; 30W SMA &bull; {html.escape(b_reg)}){ov_tag}</span></span>'
            f'{ad_mom_html}{div_badge_html}{woe_badge_html}{nifty_badge_html}'
            f'</div>'
            f'<div style="font-size:0.79rem; color:#CBD5E1; font-weight:600; line-height:1.3;">{html.escape(woe_action or rule_txt)}</div>'
            f'</div>'
        )
        st.markdown(pulse_html, unsafe_allow_html=True)
    with c_pop:
        pop_lbl = f"🎛️ Breadth: {b_pct:.0f}% ({'Override' if is_override else tier_label})"
        with st.popover(pop_lbl, width="stretch"):
            st.markdown(f"**F&O Universe > 30W SMA:** `{b_pct:.1f}%` ({above_cnt}/{total_cnt})")
            st.markdown(f"**Regime:** `{b_reg}`")
            if ad_avail:
                mom_s = f"{float(ad_mom):+.2f}" if pd.notna(ad_mom) else "N/A"
                osc_s = f"{float(ad_osc):+.2f}" if pd.notna(ad_osc) else "N/A"
                st.markdown(f"**Weinstein A/D Regime:** `{ad_reg_lbl}`")
                st.markdown(f"**A/D Mom (200D):** `{mom_s}` &bull; **10/30 Thrust:** `{osc_s}` &bull; **A/D Div:** `{'ACTIVE ⚠️' if ad_div else 'Clear'}`")
                st.markdown(f"**F&O NH–NL:** `{nh_cnt} NH / {nl_cnt} NL` (`Net {net_nhnl:+d}` &bull; `Div: {'ACTIVE ⚠️' if nhnl_div else 'Clear'}`)")
            if woe_score is not None and woe_tier:
                st.markdown(f"**Weight of Evidence:** `{int(woe_score)}/4 ({woe_tier})` &bull; **Playbook Rule:** `{woe_action}`")
            if pd.notna(n_mvah) and pd.notna(n_mval):
                poc_s = f"{float(n_mpoc):,.0f}" if pd.notna(n_mpoc) else "N/A"
                st.markdown(f"**Nifty Monthly MZ:** `VAH {float(n_mvah):,.0f} | POC {poc_s} | VAL {float(n_mval):,.0f}` ({n_struct_lbl})")
            st.markdown(
                "- **3–4 (`BULL_CONFIRMED`):** Standard `70+` (prioritize `L2` on GP + Monthly VAL dip)\n"
                "- **2 (`NEUTRAL_MIXED`):** Cap **50% pilot size** + auto-enable `S3` Override on div/reject\n"
                "- **0–1 (`BEAR_CONFIRMED`):** Prioritize `S1`/`S2` shorts + raise Long Min Score to **`85+`**"
            )
            st.toggle(
                "Override Throttle",
                key=override_key,
                help="Bypass the Longs ≥ 80 confluence throttle on sharp market reversals.",
            )
    return bool(st.session_state.get(override_key, False))


def render_market_pulse_banner(breadth_info: Optional[Dict[str, Any]]) -> None:
    """Spec Section 8: Render top Market Pulse Header showing live fno_breadth_pct and regime threshold."""
    if not breadth_info or pd.isna(breadth_info.get("fno_breadth_pct", np.nan)):
        return
    import streamlit as st

    b_pct = float(breadth_info["fno_breadth_pct"])
    above_cnt = int(breadth_info.get("above_30w_count", 0))
    total_cnt = int(breadth_info.get("valid_count", 0))
    b_reg = str(breadth_info.get("breadth_regime", "NEUTRAL_SELECTIVE"))
    if b_pct > 65.0:
        color, bg, border, note = "#10B981", "rgba(16, 185, 129, 0.12)", "#10B981", "Full-size longs permitted"
    elif b_pct < 35.0:
        color, bg, border, note = "#EF4444", "rgba(239, 68, 68, 0.12)", "#EF4444", "Longs require Score ≥ 80 (Shorts favored)"
    else:
        color, bg, border, note = "#F59E0B", "rgba(245, 158, 11, 0.12)", "#F59E0B", "Selective longs / standard sizing"

    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid {border}; border-radius:8px; padding:10px 16px; margin-bottom:10px;
                    display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div style="font-size:0.95rem; font-weight:700; color:#EAECEF;">
                📡 Market Pulse &nbsp;|&nbsp;
                <span style="color:{color};">F&O Breadth (&gt;30W SMA): {b_pct:.1f}% ({above_cnt}/{total_cnt}) &bull; {b_reg}</span>
            </div>
            <div style="font-size:0.84rem; color:#CBD5E1; font-weight:600;">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_guardrail_pill_strip(row: Any) -> None:
    """Screener V2 Blueprint Sec 1: Compact horizontal pill strip above charts with hover tooltips."""
    if row is None:
        return
    import html
    import streamlit as st

    def _get(k: str, default: Any = None) -> Any:
        try:
            return row.get(k, default) if hasattr(row, "get") else default
        except Exception:
            return default

    warning_msg = _get("Weekly_Confirm_Warning")
    w_status = str(_get("Weekly_Confirm_Status", "") or "")
    is_chop = bool(_get("Is_Chop_Zone", False))
    size_cap = _get("Stage0_Size_Cap", 1.0)
    is_ext = bool(_get("Is_Extended", False))
    sec_dist = _get("Sector_30W_Dist%", np.nan)
    sec_reg = str(_get("Sector_30W_Regime", "") or "")
    stk_dist = _get("Stock_30W_Dist%", np.nan)
    stk_atr_m = _get("Stock_30W_ATR_Mult", np.nan)
    sec_atr_m = _get("Sector_30W_ATR_Mult", np.nan)
    freshness = str(_get("Freshness_Tag", "") or "")
    weeks_cross = _get("Weeks_Since_30W_Cross", 0)
    atr_p = _get("ATR%_14D", np.nan)
    ud_r = _get("UD_Vol_Ratio_50D", np.nan)

    pills: List[Tuple[str, str, str, str, str]] = []  # (label, tooltip, text_color, bg, border)

    if w_status.startswith("UNCONFIRMED"):
        tip = str(warning_msg) if (warning_msg and str(warning_msg) not in ("None", "nan")) else "Mid-week cross not yet confirmed on Friday close (-10 Confluence Score)."
        pills.append((f"⚠️ Unconfirmed Cross (-10)", tip, "#FCD34D", "rgba(245, 158, 11, 0.16)", "#F59E0B"))
    elif w_status.startswith("CONFIRMED"):
        tip = f"Weekly confirmation locked: {w_status}"
        c_fg, c_bg, c_bd = ("#34D399", "rgba(16, 185, 129, 0.14)", "#10B981") if "BULL" in w_status else ("#FB7185", "rgba(244, 63, 94, 0.14)", "#F43F5E")
        pills.append((f"🔒 {w_status}", tip, c_fg, c_bg, c_bd))

    if pd.notna(size_cap) and float(size_cap) < 1.0:
        pills.append((
            f"⚖️ {int(round(float(size_cap) * 100))}% Pilot Size",
            "Position risk automatically throttled to 50% until Friday weekly confirmation lock.",
            "#93C5FD", "rgba(59, 130, 246, 0.16)", "#3B82F6",
        ))

    if is_chop:
        pills.append((
            "⚠️ Chop Zone",
            "Price is within ±1.5% of the 30W SMA or had ≥ 2 whipsaw flips in the last 4 completed weeks.",
            "#FDBA74", "rgba(249, 115, 22, 0.16)", "#F97316",
        ))

    if pd.notna(sec_dist) and abs(float(sec_dist)) >= 12.0:
        sec_tip = f"Sector 30W Regime: {sec_reg} | Distance: {float(sec_dist):+.2f}%"
        if pd.notna(sec_atr_m):
            sec_tip += f" ({float(sec_atr_m):+.2f}× ATR)"
        pills.append(("📡 Sector Extended", sec_tip, "#FDE047", "rgba(234, 179, 8, 0.14)", "#EAB308"))

    if is_ext or (pd.notna(stk_atr_m) and abs(float(stk_atr_m)) >= 2.0):
        stk_tip = f"Stock Distance from 30W SMA: {float(stk_dist):+.2f}%" if pd.notna(stk_dist) else "Extended from 30W SMA"
        if pd.notna(stk_atr_m):
            stk_tip += f" ({float(stk_atr_m):+.2f}× ATR)"
        lbl = f"🚀 Extended ({float(stk_atr_m):+.1f}× ATR)" if pd.notna(stk_atr_m) else "🚀 Stock Extended"
        pills.append((lbl, stk_tip, "#FDA4AF", "rgba(244, 63, 94, 0.15)", "#F43F5E"))

    if freshness and freshness not in ("N/A", "INSUFFICIENT_DATA", ""):
        wk_n = int(weeks_cross) if pd.notna(weeks_cross) else 0
        f_col = "#34D399" if freshness == "FRESH" else ("#CBD5E1" if freshness == "MID_STAGE" else "#FCD34D")
        pills.append((f"⏱️ Stage {wk_n}w ({freshness})", f"{wk_n} weeks since last 30W SMA cross.", f_col, "rgba(148, 163, 184, 0.12)", "#475569"))

    if pd.notna(atr_p):
        pills.append((f"📏 ATR {float(atr_p):.2f}%", "14-Day ATR% (Sweet-Spot: 1.5%–4.5%).", "#CBD5E1", "rgba(148, 163, 184, 0.10)", "#334155"))

    if pd.notna(ud_r):
        pills.append((f"📊 U/D Vol {float(ud_r):.2f}×", "50-Day Up-Volume / Down-Volume Accumulation Ratio.", "#CBD5E1", "rgba(148, 163, 184, 0.10)", "#334155"))

    if not pills:
        return

    badge_html = "".join(
        f'<span title="{html.escape(tip)}" style="display:inline-flex; align-items:center; gap:4px; '
        f'background:{bg}; color:{fg}; border:1px solid {bd}; border-radius:999px; '
        f'padding:3px 10px; font-size:0.78rem; font-weight:700; cursor:help; white-space:nowrap;">'
        f'{html.escape(lbl)}</span>'
        for lbl, tip, fg, bg, bd in pills
    )
    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin:4px 0 8px 0;">{badge_html}</div>',
        unsafe_allow_html=True,
    )


def render_stage0_deep_dive_warnings(row: Any) -> None:
    """Spec Sections 7.1 & 8 + Blueprint Sec 1: Compact guardrail pill strip keeping charts above the fold."""
    render_guardrail_pill_strip(row)


def build_rubber_band_gauge_figure(
    stock_atr_mult: Optional[float],
    sector_atr_mult: Optional[float] = None,
    stock_label: str = "Stock",
    sector_label: str = "Sector",
    stock_dist_pct: Optional[float] = None,
    sector_dist_pct: Optional[float] = None,
    compact: bool = False,
):
    """Screener V2 Blueprint Sec 1: Horizontal Rubber-Band Extension Gauge (-4.5x ATR to +4.5x ATR)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    zones = [
        (-4.5, -3.5, "rgba(239, 68, 68, 0.22)", "Cap" if compact else "Capitulation"),
        (-3.5, -2.0, "rgba(249, 115, 22, 0.16)", "Ext -" if compact else "Ext Down"),
        (-2.0, -0.5, "rgba(244, 63, 94, 0.12)", "Short" if compact else "Prime Short"),
        (-0.5, 0.5, "rgba(148, 163, 184, 0.22)", "Chop"),
        (0.5, 2.0, "rgba(16, 185, 129, 0.14)", "Long" if compact else "Prime Long"),
        (2.0, 3.5, "rgba(249, 115, 22, 0.16)", "Ext +" if compact else "Ext Up"),
        (3.5, 4.5, "rgba(239, 68, 68, 0.22)", "Climax"),
    ]
    for x0, x1, fill_c, z_lbl in zones:
        fig.add_vrect(
            x0=x0, x1=x1, fillcolor=fill_c, line_width=0, layer="below",
            annotation_text=z_lbl, annotation_position="top left",
            annotation_font=dict(size=8 if compact else 9, color="#94A3B8"),
        )
    fig.add_vline(x=0.0, line=dict(color="#64748B", width=1.2, dash="dot"))
    fig.add_trace(go.Scatter(
        x=[-4.5, 4.5], y=[0, 0], mode="lines",
        line=dict(color="#334155", width=2), hoverinfo="skip", showlegend=False,
    ))

    if sector_atr_mult is not None and pd.notna(sector_atr_mult):
        raw_sec = float(sector_atr_mult)
        plot_sec = max(-4.42, min(4.42, raw_sec))
        s_tip = f"{sector_label}: {raw_sec:+.2f}× ATR from 30W SMA"
        if sector_dist_pct is not None and pd.notna(sector_dist_pct):
            s_tip += f" ({float(sector_dist_pct):+.1f}%)"
        fig.add_trace(go.Scatter(
            x=[plot_sec], y=[0], mode="markers", name=f"{sector_label} ({raw_sec:+.2f}×)",
            marker=dict(symbol="diamond-open", size=13 if compact else 14, color="#38BDF8", line=dict(width=2.4, color="#38BDF8")),
            hovertext=[s_tip], hoverinfo="text",
        ))

    if stock_atr_mult is not None and pd.notna(stock_atr_mult):
        raw_stk = float(stock_atr_mult)
        plot_stk = max(-4.42, min(4.42, raw_stk))
        dot_c = "#10B981" if 0.5 <= raw_stk <= 2.0 else ("#FB7185" if -2.0 <= raw_stk <= -0.5 else ("#94A3B8" if abs(raw_stk) < 0.5 else "#F59E0B"))
        st_tip = f"{stock_label}: {raw_stk:+.2f}× ATR from 30W SMA"
        if stock_dist_pct is not None and pd.notna(stock_dist_pct):
            st_tip += f" ({float(stock_dist_pct):+.1f}%)"
        fig.add_trace(go.Scatter(
            x=[plot_stk], y=[0], mode="markers", name=f"{stock_label} ({raw_stk:+.2f}×)",
            marker=dict(symbol="circle", size=13 if compact else 14, color=dot_c, line=dict(width=1.8, color="#F8FAFC")),
            hovertext=[st_tip], hoverinfo="text",
        ))

    x_ticks = [-4.5, -2.0, 0.0, 2.0, 4.5] if compact else [-4.5, -3.5, -2.0, -0.5, 0.0, 0.5, 2.0, 3.5, 4.5]
    x_text = ["-4.5×", "-2×", "30W", "+2×", "+4.5×"] if compact else ["-4.5×", "-3.5×", "-2×", "-0.5×", "30W", "+0.5×", "+2×", "+3.5×", "+4.5×"]
    fig.update_layout(
        template="plotly_dark",
        height=105 if compact else 115,
        margin=dict(l=8 if compact else 14, r=8 if compact else 14, t=20, b=22),
        xaxis=dict(
            range=[-4.55, 4.55],
            tickvals=x_ticks,
            ticktext=x_text,
            tickfont=dict(size=9 if compact else 10),
            showgrid=False, zeroline=False, fixedrange=True,
        ),
        yaxis=dict(visible=False, range=[-1, 1], fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=-0.42 if compact else -0.38, xanchor="center", x=0.5, font=dict(size=9.5 if compact else 10)),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.20)",
    )
    return fig


def compute_daily_30w_sma_ribbon_df(
    df_daily: Optional[pd.DataFrame],
    ma_weeks: int = DEFAULT_MA_WEEKS,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    chop_band_pct: float = DEFAULT_CHOP_BAND_PCT,
) -> pd.DataFrame:
    """Compute Daily-aligned 30W SMA, 4-week % slope regime (`RISING`/`FALLING`/`FLAT`), and ±1.5% ribbon."""
    if df_daily is None or not isinstance(df_daily, pd.DataFrame) or df_daily.empty or "Close" not in df_daily.columns:
        return pd.DataFrame()
    closes = _ensure_datetime_series(df_daily["Close"])
    if closes.empty:
        return pd.DataFrame()

    weekly = closes.resample("W-FRI").last()
    sma_30w = weekly.rolling(window=int(ma_weeks)).mean()
    prior_w = sma_30w.shift(int(slope_lookback_weeks))
    slope_4w = ((sma_30w - prior_w) / prior_w.replace(0, np.nan)) * 100.0
    thr = float(slope_threshold_pct)
    slope_state = np.where(
        slope_4w >= thr, "RISING", np.where(slope_4w <= -thr, "FALLING", "FLAT")
    )
    w_frame = pd.DataFrame({
        "sma_30w": sma_30w,
        "slope_4w_pct": slope_4w,
        "slope_state": np.where(sma_30w.notna(), slope_state, None),
    })

    daily_idx = closes.index
    aligned = w_frame.reindex(daily_idx.union(w_frame.index)).sort_index().ffill().reindex(daily_idx)
    band = float(chop_band_pct) / 100.0
    aligned["chop_upper"] = aligned["sma_30w"] * (1.0 + band)
    aligned["chop_lower"] = aligned["sma_30w"] * (1.0 - band)
    return aligned


def add_slope_colored_30w_sma_ribbon(
    fig: Any,
    df_daily_full: Optional[pd.DataFrame],
    plot_index: Any,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    chop_band_pct: float = DEFAULT_CHOP_BAND_PCT,
    row: int = 1,
    col: int = 1,
) -> Any:
    """Screener V2 Blueprint Sec 1: Overlay Slope-Colored 30W SMA (Emerald/Coral/Grey) + ±1.5% Chop Ribbon."""
    import plotly.graph_objects as go

    ribbon_full = compute_daily_30w_sma_ribbon_df(
        df_daily_full,
        ma_weeks=ma_weeks,
        slope_lookback_weeks=slope_lookback_weeks,
        slope_threshold_pct=slope_threshold_pct,
        chop_band_pct=chop_band_pct,
    )
    if ribbon_full.empty:
        return fig

    try:
        idx_norm = pd.to_datetime(plot_index)
        if getattr(idx_norm, "tz", None) is not None:
            idx_norm = idx_norm.tz_localize(None)
        rib = ribbon_full.reindex(ribbon_full.index.union(idx_norm)).sort_index().ffill().reindex(idx_norm)
    except Exception:
        rib = ribbon_full.tail(len(plot_index))

    if rib["sma_30w"].dropna().empty:
        return fig

    trace_kw = (
        {"row": row, "col": col}
        if (row is not None and col is not None and getattr(fig, "_grid_ref", None) is not None)
        else {}
    )

    # Translucent grey ±1.5% Chop-Zone band around 30W SMA
    fig.add_trace(
        go.Scatter(
            x=plot_index, y=rib["chop_upper"], name=f"30W Chop Band (+{chop_band_pct:.1f}%)",
            mode="lines", line=dict(color="rgba(148, 163, 184, 0.30)", width=0.8, dash="dot"),
            showlegend=False, hoverinfo="skip",
        ),
        **trace_kw,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_index, y=rib["chop_lower"], name=f"30W Chop Band (±{chop_band_pct:.1f}%)",
            mode="lines", line=dict(color="rgba(148, 163, 184, 0.30)", width=0.8, dash="dot"),
            fill="tonexty", fillcolor="rgba(148, 163, 184, 0.14)", hoverinfo="skip",
        ),
        **trace_kw,
    )

    state_colors = {
        "RISING": ("30W SMA (RISING)", "#10B981"),
        "FALLING": ("30W SMA (FALLING)", "#FB7185"),
        "FLAT": (f"30W SMA (FLAT ±{slope_threshold_pct:.2f}%)", "#94A3B8"),
    }
    st_vals = rib["slope_state"].fillna("FLAT").astype(str)
    sma_vals = rib["sma_30w"]
    for st_key, (lbl, hex_c) in state_colors.items():
        # Include 1 adjacent point across regime transitions so line segments remain continuous
        mask = st_vals == st_key
        if not mask.any():
            continue
        adj_mask = mask | mask.shift(1, fill_value=False) | mask.shift(-1, fill_value=False)
        y_seg = sma_vals.where(adj_mask, np.nan)
        fig.add_trace(
            go.Scatter(
                x=plot_index, y=y_seg, name=lbl,
                mode="lines", line=dict(color=hex_c, width=2.4), connectgaps=False,
            ),
            **trace_kw,
        )
    return fig


def get_regime_direction_bias(primary_regime: str) -> str:
    """Return 'BULL', 'BEAR', or 'ALL' for the active Stage 0 Primary Regime choice."""
    mode = _normalize_primary_regime(primary_regime)
    return mode if mode in ("BULL", "BEAR") else "ALL"


def classify_setup_direction_text(text: Any) -> str:
    """Classify a setup/signal label into 'BULL', 'BEAR', or 'NEUTRAL' unambiguously."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "NEUTRAL"
    raw = str(text).strip()
    if not raw or raw in ("—", "-", "None", "N/A", "NEUTRAL", "Neutral", "OK"):
        return "NEUTRAL"
    up = raw.upper()

    if "SHORT COVERING" in up:
        return "BULL"
    if "SHORT BUILDUP" in up or "LONG UNWINDING" in up:
        return "BEAR"
    if any(tok in up for tok in (
        "BULL", "LONG", "BUY", "ABOVE_DAILY_R1", "ABOVE R1", "ABOVE_R1",
        "STACKED_UP", "RETEST_HOLD_LONG", "DARVAS_TRAP_LONG", "CROSS ABOVE",
        "S1 BOUNCE", "S1 SUPPORT", "S1 RECLAIM", "OVERSOLD", "ACCUMULATION",
        "ABSORPTION", "OUTPERFORM", "BLUE SKY", "WEEKLY S1",
    )) or "🟢" in raw or "🚀" in raw:
        return "BULL"
    if any(tok in up for tok in (
        "BEAR", "SHORT", "SELL", "BELOW_DAILY_S1", "BELOW S1", "BELOW_S1",
        "BELOW S2", "BELOW_S2", "STACKED_DOWN", "RETEST_HOLD_SHORT", "DARVAS_TRAP_SHORT",
        "CROSS BELOW", "R1 REJECTION", "MONTHLY R1 REJECTION", "OVERBOUGHT",
        "DISTRIBUTION", "SUPPLY", "UNDERPERFORM", "BREAKDOWN", "WEEKLY R1",
    )) or "🔴" in raw or "🔻" in raw:
        return "BEAR"
    if "BREAKOUT" in up:
        return "BULL"
    return "NEUTRAL"


def filter_df_by_regime_direction(
    df: Optional[pd.DataFrame],
    primary_regime: str,
    direction_cols: Optional[List[str]] = None,
    allow_neutral: bool = True,
    bull_flag_col: Optional[str] = None,
    bear_flag_col: Optional[str] = None,
) -> pd.DataFrame:
    """Hide opposite-direction setups when Stage 0 Primary Regime is strictly BULL or BEAR."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    bias = get_regime_direction_bias(primary_regime)
    if bias == "ALL":
        return df.copy()

    if bull_flag_col and bear_flag_col and bull_flag_col in df.columns and bear_flag_col in df.columns:
        flag_col = bull_flag_col if bias == "BULL" else bear_flag_col
        return df[df[flag_col] == True].copy().reset_index(drop=True)

    cols = [c for c in (direction_cols or []) if c in df.columns]
    if not cols:
        return df.copy()

    keep_mask = []
    for _, row in df.iterrows():
        row_dir = "NEUTRAL"
        for col in cols:
            d = classify_setup_direction_text(row.get(col))
            if d in ("BULL", "BEAR"):
                row_dir = d
                break
        keep_mask.append(row_dir == bias or (allow_neutral and row_dir == "NEUTRAL"))

    return df[pd.Series(keep_mask, index=df.index)].copy().reset_index(drop=True)


_OPPOSITE_SUPPRESS_SPEC: Dict[str, Dict[str, Any]] = {
    "BULL": {
        "opp_dir": "BEAR",
        "bool_cols": (
            "Bearish_Breakdown", "MTF_Bearish", "Opt_A_Bear", "Opt_B_Bear", "Opt_C_Bear",
            "Is_Golden_Pivot_Bearish", "Is_Camarilla_Trap_Bear", "Is_Prem_Disc_Overbought",
            "Is_Macro_Anchor_Bear", "Is_Inside_Week_GP_Bear", "Weekly_Fib_Exp_Bear",
            "Is_Bearish_High_Conviction", "Is_Short_Buildup_2D",
            "Sector_Bear_Pass", "Darvas_Any_Breakdown",
        ),
        "pair_flags": (
            ("Cluster_Bias", "Is_Cluster_Active"),
            ("Ext_Setup_Tag", "Is_Ext_Breakout"),
            ("Rejection_Tag", "Is_Fib_Rejection"),
            ("Golden_Pivot_Tag", "Is_Golden_Pivot_Bearish"),
            ("Camarilla_Trap_Tag", "Is_Camarilla_Trap_Bear"),
            ("Macro_Anchor_Tag", "Is_Macro_Anchor_Bear"),
        ),
        "opp_retest": "RETEST_HOLD_SHORT",
        "keep_fire": "BULL_SQUEEZE_FIRE",
        "opp_fire": "BEAR_SQUEEZE_FIRE",
    },
    "BEAR": {
        "opp_dir": "BULL",
        "bool_cols": (
            "Bullish_Breakout", "MTF_Bullish", "Opt_A_Bull", "Opt_B_Bull", "Opt_C_Bull",
            "Is_Golden_Pivot_Bullish", "Is_Camarilla_Trap_Bull", "Is_Prem_Disc_Oversold",
            "Is_Macro_Anchor_Bull", "Is_Inside_Week_GP_Bull", "Weekly_Fib_Exp_Bull",
            "Is_Bullish_High_Conviction", "Is_Long_Buildup_2D",
            "Sector_Bull_Pass", "Darvas_Any_Breakout",
        ),
        "pair_flags": (
            ("Cluster_Bias", "Is_Cluster_Active"),
            ("Ext_Setup_Tag", "Is_Ext_Breakout"),
            ("Rejection_Tag", "Is_Fib_Rejection"),
            ("Golden_Pivot_Tag", "Is_Golden_Pivot_Bullish"),
            ("Camarilla_Trap_Tag", "Is_Camarilla_Trap_Bull"),
            ("Macro_Anchor_Tag", "Is_Macro_Anchor_Bull"),
        ),
        "opp_retest": "RETEST_HOLD_LONG",
        "keep_fire": "BEAR_SQUEEZE_FIRE",
        "opp_fire": "BULL_SQUEEZE_FIRE",
    },
}


def suppress_opposite_direction_columns(
    df: Optional[pd.DataFrame],
    primary_regime: str,
    bypass_stage3_early_dist: bool = False,
) -> pd.DataFrame:
    """Zero out opposite-direction setup flags and text tags under strictly BULL or BEAR Stage 0."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    bias = get_regime_direction_bias(primary_regime)
    if bias not in _OPPOSITE_SUPPRESS_SPEC:
        return df.copy()

    out = df.copy()
    spec = _OPPOSITE_SUPPRESS_SPEC[bias]
    opp_dir = spec["opp_dir"]

    for col in spec["bool_cols"]:
        if col in out.columns:
            out[col] = False

    if bias == "BULL" and not bypass_stage3_early_dist:
        for col in ("Stage3_Active", "Stage3_Mode_A", "Stage3_Mode_B", "Stage3_Wait_Retest"):
            if col in out.columns:
                out[col] = False
        if "Stage3_Mode" in out.columns:
            out["Stage3_Mode"] = "NONE"

    for text_col, flag_col in spec["pair_flags"]:
        if text_col in out.columns:
            m_opp = out[text_col].map(classify_setup_direction_text) == opp_dir
            if m_opp.any():
                out.loc[m_opp, text_col] = "None"
                if flag_col in out.columns:
                    out.loc[m_opp, flag_col] = False

    for col, repl in (
        ("MTF_Signal", "Neutral / Mixed"),
        ("Prem_Disc_Status", "Neutral"),
        ("Inside_Week_GP_Status", "None"),
        ("Swing_Setup_Tag", "Neutral"),
        ("Darvas_Upgrade_Signal_D", "NONE"),
        ("Darvas_Upgrade_Signal_1H", "NONE"),
        ("Darvas_Upgrade_Signal_15m", "NONE"),
    ):
        if col in out.columns:
            m_opp = out[col].map(classify_setup_direction_text) == opp_dir
            if m_opp.any():
                out.loc[m_opp, col] = repl

    if "Darvas_Any_Retest" in out.columns:
        has_opp_rt = pd.Series(False, index=out.index)
        for col in ("Darvas_Upgrade_Signal_D", "Darvas_Upgrade_Signal_1H", "Darvas_Upgrade_Signal_15m"):
            if col in out.columns:
                has_opp_rt = has_opp_rt | (out[col].astype(str).str.upper() == spec["opp_retest"])
        out["Darvas_Any_Retest"] = out["Darvas_Any_Retest"] & ~has_opp_rt

    if "BB_KC_Fire_Any" in out.columns and "BB_KC_Alert_D" in out.columns:
        m_opp_fire = out["BB_KC_Alert_D"].astype(str) == spec["opp_fire"]
        m_keep_fire = (
            (out["BB_KC_Alert_D"].astype(str) == spec["keep_fire"])
            | (out.get("BB_KC_Alert_1H", pd.Series("", index=out.index)).astype(str) == spec["keep_fire"])
            | (out.get("BB_KC_Alert_15m", pd.Series("", index=out.index)).astype(str) == spec["keep_fire"])
        )
        out["BB_KC_Fire_Any"] = out["BB_KC_Fire_Any"] & (~m_opp_fire | m_keep_fire)

    return out


def classify_weinstein_4stage(
    closes: pd.Series,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    live_ltp: Optional[float] = None,
) -> str:
    """Classify a price series into Stan Weinstein Stage 1, Stage 2, Stage 3, or Stage 4 via 30W SMA & slope."""
    c_ser = _ensure_datetime_series(closes)
    if c_ser.empty:
        return "Insufficient (<30W)"
    weekly = c_ser.resample("W-FRI").last()
    sma_30w = weekly.rolling(window=int(ma_weeks)).mean().dropna()
    min_bars = int(slope_lookback_weeks) + 1
    if len(sma_30w) < min_bars:
        return "Insufficient (<30W)"

    curr_px = float(live_ltp) if (live_ltp is not None and pd.notna(live_ltp) and float(live_ltp) > 0) else float(c_ser.iloc[-1])
    curr_ma = float(sma_30w.iloc[-1])
    if curr_ma <= 0 or not np.isfinite(curr_ma):
        return "Insufficient (<30W)"

    ma_slope, _ = _classify_slope(sma_30w, slope_lookback_weeks, slope_threshold_pct)
    if curr_px > curr_ma and ma_slope == "RISING":
        return "Stage 2"
    if curr_px < curr_ma and ma_slope == "FALLING":
        return "Stage 4"
    if curr_px < curr_ma and ma_slope == "RISING":
        return "Stage 3"
    if curr_px > curr_ma and ma_slope == "FALLING":
        return "Stage 1"

    # FLAT 30W SMA: determine prior trend before flattening (after uptrend -> Stage 3 topping; else Stage 1 base)
    lb_idx = min(len(sma_30w), int(slope_lookback_weeks) + 9)
    prev_4w_ma = float(sma_30w.iloc[-(int(slope_lookback_weeks) + 1)])
    earlier_ma = float(sma_30w.iloc[-lb_idx])
    if earlier_ma > 0 and prev_4w_ma > earlier_ma * (1.0 + float(slope_threshold_pct) / 200.0):
        return "Stage 3"
    if len(weekly) >= 26:
        mid_rng = (float(weekly.tail(52).max()) + float(weekly.tail(52).min())) * 0.5
        if curr_px >= mid_rng and curr_px > prev_4w_ma:
            return "Stage 3"
    return "Stage 1"


def build_unfiltered_30w_slope_table(
    symbols: Iterable[str],
    df_1y: Optional[pd.DataFrame] = None,
    daily_map: Optional[Dict[str, pd.DataFrame]] = None,
    slope_lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    slope_threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    live_ltp_map: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Evaluate 30-Week SMA & 4-Week Slope across ANY list of symbols with ZERO Stage 0 or strategy filters."""
    from sector_rotation_engine import STOCK_SECTOR_MAP
    import screener_v2_engine

    clean_syms: List[str] = []
    seen = set()
    for s in (symbols or []):
        sym_u = str(s or "").replace(".NS", "").strip().upper()
        if sym_u and sym_u not in seen:
            seen.add(sym_u)
            clean_syms.append(sym_u)
    if not clean_syms:
        return pd.DataFrame()

    df_1y_is_single = bool(
        df_1y is not None
        and not df_1y.empty
        and not isinstance(df_1y.columns, pd.MultiIndex)
        and "Close" in df_1y.columns
    )
    d_map = daily_map or {}
    ltp_ovr = live_ltp_map or {}
    rows: List[Dict[str, Any]] = []

    for sym in clean_syms:
        df_d = d_map.get(sym)
        if (df_d is None or not isinstance(df_d, pd.DataFrame) or df_d.empty) and df_1y is not None and not df_1y.empty:
            yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
            df_d = screener_v2_engine._slice_ticker_frame(df_1y, yf_sym, single_ticker_universe=df_1y_is_single)
            if (df_d is None or df_d.empty) and sym in getattr(df_1y, "columns", []):
                df_d = screener_v2_engine._slice_ticker_frame(df_1y, sym, single_ticker_universe=df_1y_is_single)

        if df_d is None or not isinstance(df_d, pd.DataFrame) or df_d.empty or "Close" not in df_d.columns:
            continue

        closes = _ensure_datetime_series(df_d["Close"])
        if closes.empty:
            continue

        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        today_ist = now_ist.date()
        last_d_date = closes.index[-1].date() if hasattr(closes.index[-1], "date") else today_ist
        prefer_d1_eod = bool(
            (last_d_date == today_ist and (now_ist.hour, now_ist.minute) >= (15, 35))
            or (last_d_date < today_ist and now_ist.weekday() >= 5)
        )
        ltp_val = ltp_ovr.get(sym)
        if prefer_d1_eod:
            curr_px = float(closes.iloc[-1])
        else:
            curr_px = float(ltp_val) if (ltp_val is not None and pd.notna(ltp_val) and float(ltp_val) > 0) else float(closes.iloc[-1])
        prev_px = float(closes.iloc[-2]) if len(closes) >= 2 else curr_px
        chg_pct = round(((curr_px - prev_px) / prev_px) * 100.0, 2) if prev_px > 0 else 0.0

        gate = evaluate_30w_ma_gatekeeper(
            df_daily=df_d,
            ma_weeks=ma_weeks,
            require_slope=True,
            slope_lookback_weeks=slope_lookback_weeks,
            slope_threshold_pct=slope_threshold_pct,
            live_ltp=curr_px,
        )
        w_stage = classify_weinstein_4stage(
            closes=closes,
            ma_weeks=ma_weeks,
            slope_lookback_weeks=slope_lookback_weeks,
            slope_threshold_pct=slope_threshold_pct,
            live_ltp=curr_px,
        )
        sma_val = gate["stock_30w_sma"]
        if pd.notna(sma_val) and sma_val > 0:
            pos_30w = "Above 30W" if curr_px > float(sma_val) else ("Below 30W" if curr_px < float(sma_val) else "At 30W")
        else:
            pos_30w = "Insufficient (<30W)"

        rows.append({
            "Symbol": sym,
            "LTP": round(curr_px, 2),
            "Chg%": chg_pct,
            "30W Position": pos_30w,
            "Weinstein_Stage": w_stage,
            "Aligned_Regime": gate["aligned_regime"],
            "Stock_30W_Slope%": gate["stock_30w_slope_pct"],
            "Stock_30W_Slope": gate["slope"],
            "Stock_30W_SMA": gate["stock_30w_sma"],
            "Stock_30W_Dist%": gate["stock_30w_dist_pct"],
            "Parent_Sector": STOCK_SECTOR_MAP.get(sym, "NSE Equity"),
        })

    if not rows:
        return pd.DataFrame()

    out_df = pd.DataFrame(rows)
    return out_df.sort_values(by="Stock_30W_Slope%", ascending=False, na_position="last").reset_index(drop=True)
