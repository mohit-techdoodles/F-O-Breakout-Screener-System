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
    "Both",
    "Bullish > 30W SMA",
    "Bearish < 30W SMA",
    "Off (Show All Stocks)",
]


def _normalize_primary_regime(choice: str) -> str:
    txt = str(choice or "Both").strip().lower()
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


def _classify_slope(
    sma_series: pd.Series,
    lookback_weeks: int = DEFAULT_SLOPE_LOOKBACK_WEEKS,
    threshold_pct: float = DEFAULT_SLOPE_THRESHOLD_PCT,
) -> Tuple[str, float]:
    """Computes N-week percentage slope and classifies RISING, FALLING, or FLAT."""
    if sma_series is None or len(sma_series) < int(lookback_weeks) + 1:
        return "FLAT", np.nan
    curr_ma = float(sma_series.iloc[-1])
    prev_ma = float(sma_series.iloc[-(int(lookback_weeks) + 1)])
    if prev_ma <= 0 or not np.isfinite(curr_ma) or not np.isfinite(prev_ma):
        return "FLAT", np.nan
    slope_pct = ((curr_ma - prev_ma) / prev_ma) * 100.0
    thr = float(threshold_pct)
    if slope_pct >= thr:
        return "RISING", round(slope_pct, 2)
    if slope_pct <= -thr:
        return "FALLING", round(slope_pct, 2)
    return "FLAT", round(slope_pct, 2)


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
                "slope": "FLAT",
                "slope_pct": np.nan,
                "status_label": "N/A",
            }
            continue

        dist_pct = ((curr_price - curr_ma) / curr_ma) * 100.0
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
    primary_regime: str = "Both",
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
                "stage0_verdict": matrix["macro_verdict"],
                "regime": "SKIPPED_0A",
                "aligned_regime": "SKIPPED_0A",
                "stock_30w_sma": np.nan,
                "stock_30w_dist_pct": np.nan,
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
                "stage0_verdict": matrix["macro_verdict"],
                "regime": "SKIPPED_0A",
                "aligned_regime": "SKIPPED_0A",
                "stock_30w_sma": np.nan,
                "stock_30w_dist_pct": np.nan,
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
                "stage0_verdict": matrix["macro_verdict"],
                "regime": "SKIPPED_0A",
                "aligned_regime": "SKIPPED_0A",
                "stock_30w_sma": np.nan,
                "stock_30w_dist_pct": np.nan,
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

    return {
        "passed": bool(passed),
        "skip_stage": "NONE" if passed else "STAGE_0B",
        "parent_sector": parent_sec,
        "sector_30w_regime": sec_regime,
        "sector_30w_dist_pct": sec_dist,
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
    primary_regime: str = "Both",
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
        row_dict["Is_Extended"] = gate["is_extended"]
        row_dict["Extended_Flag"] = gate["extended_flag"]
        row_dict["Sector_30W_Regime"] = gate["sector_30w_regime"]
        row_dict["Sector_30W_Dist%"] = gate["sector_30w_dist_pct"]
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
    reg_src = "Aligned_Regime"

    s_reg = _resolve_30w_series(out, source_df, reg_src)
    s_sma = _resolve_30w_series(out, source_df, sma_src)
    s_dist = _resolve_30w_series(out, source_df, dist_src)
    if s_reg is None and s_sma is None and s_dist is None:
        return out

    sma_lbl = f"30W SMA ({currency})" if currency else "30W SMA"
    if preformatted:
        target_reg = "30W Regime"
        target_sma = sma_lbl
        target_dist = "30W Dist %"
        if s_reg is not None:
            out[target_reg] = s_reg.fillna("N/A").astype(str).values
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
        target_sma = lbl_map.get(sma_src, sma_src)
        target_dist = lbl_map.get(dist_src, dist_src)
        if s_reg is not None:
            out[target_reg] = s_reg.values
        if s_sma is not None:
            out[target_sma] = pd.to_numeric(s_sma, errors="coerce").values
        if s_dist is not None:
            out[target_dist] = pd.to_numeric(s_dist, errors="coerce").values
        if fmt_dict is not None:
            if target_sma in out.columns and target_sma not in fmt_dict:
                fmt_dict[target_sma] = f"{currency}{{:.2f}}" if currency else "{:,.2f}"
            if target_dist in out.columns and target_dist not in fmt_dict:
                fmt_dict[target_dist] = "{:+.2f}%"

    injected = [c for c in (target_reg, target_sma, target_dist) if c in out.columns]
    if not injected:
        return out

    remaining = [c for c in out.columns if c not in injected]
    ins_pos = _find_near_price_insert_pos(remaining)
    ordered = remaining[:ins_pos] + injected + remaining[ins_pos:]
    return out[ordered]


def evaluate_index_30w_row(
    df_daily: Optional[pd.DataFrame],
    live_ltp: Optional[float] = None,
    primary_regime: str = "Both",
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


def render_stage0_sidebar_controls(key_prefix: str = "stage0") -> Dict[str, Any]:
    """Shared Streamlit sidebar controls for Stage 0 Dual 30-Week SMA Gatekeeper across all screeners."""
    import streamlit as st

    st.sidebar.markdown("---")
    st.sidebar.subheader("🛡️ Stage 0: Dual 30-Week SMA Gatekeeper")
    primary_regime = st.sidebar.selectbox(
        "Primary Regime (30W SMA)",
        options=PRIMARY_REGIME_OPTIONS,
        index=0,
        key=f"{key_prefix}_primary_regime",
        help="Stage 0 Gatekeeper: enforces Stage 2 (Close > 30W SMA) / Stage 4 (Close < 30W SMA) before running secondary setups.",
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


def render_stage0_deep_dive_warnings(row: Any) -> None:
    """Spec Sections 7.1 & 8: Render Amber warning banner for UNCONFIRMED weekly crosses and CHOP_ZONE badge."""
    if row is None:
        return
    import streamlit as st

    warning_msg = row.get("Weekly_Confirm_Warning") if hasattr(row, "get") else None
    w_status = str(row.get("Weekly_Confirm_Status", "")) if hasattr(row, "get") else ""
    is_chop = bool(row.get("Is_Chop_Zone", False)) if hasattr(row, "get") else False
    freshness = str(row.get("Freshness_Tag", "")) if hasattr(row, "get") else ""
    weeks_cross = row.get("Weeks_Since_30W_Cross", 0) if hasattr(row, "get") else 0
    atr_p = row.get("ATR%_14D", np.nan) if hasattr(row, "get") else np.nan
    ud_r = row.get("UD_Vol_Ratio_50D", np.nan) if hasattr(row, "get") else np.nan

    badges: List[str] = []
    if w_status:
        badges.append(f"Weekly Lock: **{w_status}**")
    if is_chop:
        badges.append("`⚠️ CHOP_ZONE` (Whipsaw / within ±1.5% of 30W SMA)")
    if freshness and freshness not in ("N/A", "INSUFFICIENT_DATA", ""):
        badges.append(f"Stage Age: **{int(weeks_cross) if pd.notna(weeks_cross) else 0}w (`{freshness}`)**")
    if pd.notna(atr_p):
        badges.append(f"ATR%: **{float(atr_p):.2f}%**")
    if pd.notna(ud_r):
        badges.append(f"50D U/D Vol: **{float(ud_r):.2f}x**")

    if warning_msg and str(warning_msg) not in ("None", "nan"):
        st.warning(f"⚠️ **Mid-Week 30W Confirmation Warning ({w_status}):** {warning_msg}")
    if is_chop:
        st.warning("⚠️ **CHOP_ZONE:** Price is within ±1.5% of the 30W SMA or has ≥2 whipsaw flips in the last 4 completed weeks.")
    if badges:
        st.caption("🛡️ Stage 0 Telemetry: " + " | ".join(badges))
