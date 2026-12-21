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
DEFAULT_REQUIRE_SLOPE = False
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


def evaluate_sector_30w_gates(
    sector_closes: pd.DataFrame,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    is_backtest: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Stage 0A: Evaluates all NSE Sectoral Indices against their true Friday 30-Week SMA."""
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
    for sector in idx_df.columns:
        valid_px = pd.to_numeric(idx_df[sector], errors="coerce").dropna()
        valid_ma = pd.to_numeric(sma_30w[sector], errors="coerce").dropna()
        if len(valid_px) == 0 or len(valid_ma) < 2:
            sector_gates[sector] = {
                "regime": "INSUFFICIENT_DATA",
                "sma_30w": np.nan,
                "dist_pct": np.nan,
                "slope": "FLAT",
                "status_label": "Insufficient (<30W)",
            }
            continue

        curr_price = float(valid_px.iloc[-1])
        curr_ma = float(valid_ma.iloc[-1])
        prev_ma = float(valid_ma.iloc[-2])
        if curr_ma <= 0 or not np.isfinite(curr_ma):
            sector_gates[sector] = {
                "regime": "INSUFFICIENT_DATA",
                "sma_30w": np.nan,
                "dist_pct": np.nan,
                "slope": "FLAT",
                "status_label": "N/A",
            }
            continue

        dist_pct = ((curr_price - curr_ma) / curr_ma) * 100.0
        slope_up = curr_ma > prev_ma
        slope_dn = curr_ma < prev_ma

        if curr_price > curr_ma and (not require_slope or slope_up):
            regime = "BULL"
        elif curr_price < curr_ma and (not require_slope or slope_dn):
            regime = "BEAR"
        else:
            regime = "NEUTRAL"

        slope_lbl = "RISING" if slope_up else ("FALLING" if slope_dn else "FLAT")
        pos_lbl = "Above" if curr_price > curr_ma else ("Below" if curr_price < curr_ma else "At")
        sector_gates[sector] = {
            "regime": regime,
            "sma_30w": round(curr_ma, 2),
            "dist_pct": round(dist_pct, 2),
            "slope": slope_lbl,
            "status_label": f"{pos_lbl} ({dist_pct:+.1f}%)",
        }
    return sector_gates


def evaluate_30w_ma_gatekeeper(
    df_daily: Optional[pd.DataFrame],
    ma_weeks: int = DEFAULT_MA_WEEKS,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
    is_backtest: bool = False,
    live_ltp: Optional[float] = None,
) -> Dict[str, Any]:
    """Stage 0B: Evaluates an individual F&O stock against its true W-FRI 30-Week SMA."""
    default_res: Dict[str, Any] = {
        "regime": "INSUFFICIENT_DATA",
        "aligned_regime": "INSUFFICIENT_DATA",
        "stock_30w_sma": np.nan,
        "stock_30w_dist_pct": np.nan,
        "slope": "FLAT",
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
    if len(valid_ma) < 2:
        return default_res

    curr_price = float(live_ltp) if (live_ltp is not None and pd.notna(live_ltp) and float(live_ltp) > 0) else float(closes.iloc[-1])
    curr_ma = float(valid_ma.iloc[-1])
    prev_ma = float(valid_ma.iloc[-2])
    if curr_ma <= 0 or not np.isfinite(curr_ma):
        return default_res

    dist_pct = ((curr_price - curr_ma) / curr_ma) * 100.0
    slope_up = curr_ma > prev_ma
    slope_dn = curr_ma < prev_ma

    if curr_price > curr_ma and (not require_slope or slope_up):
        regime = "BULL"
        aligned_regime = "Stage 2"
    elif curr_price < curr_ma and (not require_slope or slope_dn):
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
        "slope": "RISING" if slope_up else ("FALLING" if slope_dn else "FLAT"),
        "is_extended": is_ext,
        "extended_flag": "⚠️ EXTENDED" if is_ext else "OK",
    }


def compute_30w_regime_series_for_backtest(
    df_daily: Optional[pd.DataFrame],
    ma_weeks: int = DEFAULT_MA_WEEKS,
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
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
    sma_slope_lag = sma_30w_lag > sma_30w_lag.shift(1)
    sma_fall_lag = sma_30w_lag < sma_30w_lag.shift(1)

    w_frame = pd.DataFrame({
        "sma_30w_lagged": sma_30w_lag,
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
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
    bypass_30w_early_dist: bool = DEFAULT_BYPASS_EARLY_DIST,
    ma_weeks: int = DEFAULT_MA_WEEKS,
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
                "is_extended": False,
                "extended_flag": "OK",
                "early_dist_override": False,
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
                "is_extended": False,
                "extended_flag": "OK",
                "early_dist_override": False,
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
                "is_extended": False,
                "extended_flag": "OK",
                "early_dist_override": False,
            }

    # Stage 0B: Stock 30-Week SMA check
    st_res = evaluate_30w_ma_gatekeeper(
        df_daily=df_daily,
        ma_weeks=ma_weeks,
        require_slope=require_slope,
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

    return {
        "passed": bool(passed),
        "skip_stage": "NONE" if passed else "STAGE_0B",
        "parent_sector": parent_sec,
        "sector_30w_regime": sec_regime,
        "sector_30w_dist_pct": sec_dist,
        "stage0_verdict": matrix["macro_verdict"],
        "early_dist_override": early_dist_override,
        **st_res,
    }


def save_sector_gates_parquet(
    sector_gates: Dict[str, Dict[str, Any]],
    benchmark_ticker: str = "^CRSLDX",
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    ma_weeks: int = DEFAULT_MA_WEEKS,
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
            "status_label": str(info.get("status_label", "N/A")),
            "_meta_cached_ist_date": now_ist.strftime("%Y-%m-%d"),
            "_meta_benchmark": str(benchmark_ticker),
            "_meta_require_slope": bool(require_slope),
            "_meta_ma_weeks": int(ma_weeks),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return path


def load_sector_gates_parquet(
    benchmark_ticker: str = "^CRSLDX",
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    ma_weeks: int = DEFAULT_MA_WEEKS,
    cache_path: Optional[Path] = None,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Load cached Stage 0A Sector 30W gates if fresh for today's IST session (and post-16:00 close)."""
    path = cache_path or SECTOR_GATES_PARQUET_PATH
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.empty or "_meta_cached_ist_date" not in df.columns:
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
        ):
            return None
        out: Dict[str, Dict[str, Any]] = {}
        for _, r in df.iterrows():
            out[str(r["Sector_Key"])] = {
                "regime": str(r["regime"]),
                "sma_30w": float(r["sma_30w"]) if pd.notna(r["sma_30w"]) else np.nan,
                "dist_pct": float(r["dist_pct"]) if pd.notna(r["dist_pct"]) else np.nan,
                "slope": str(r["slope"]),
                "status_label": str(r["status_label"]),
            }
        return out
    except Exception:
        return None


def get_or_compute_sector_30w_gates(
    require_slope: bool = DEFAULT_REQUIRE_SLOPE,
    ma_weeks: int = DEFAULT_MA_WEEKS,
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
        sector_closes, ma_weeks=ma_weeks, require_slope=require_slope, is_backtest=False
    )
    if use_parquet_cache and gates:
        try:
            save_sector_gates_parquet(
                gates,
                benchmark_ticker=benchmark_ticker,
                require_slope=require_slope,
                ma_weeks=ma_weeks,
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
        row_dict["Is_Extended"] = gate["is_extended"]
        row_dict["Extended_Flag"] = gate["extended_flag"]
        row_dict["Sector_30W_Regime"] = gate["sector_30w_regime"]
        row_dict["Sector_30W_Dist%"] = gate["sector_30w_dist_pct"]
        row_dict["Stage0_Matrix_Verdict"] = gate["stage0_verdict"]
        keep_rows.append(row_dict)

    stats["passed_count"] = len(keep_rows)
    if not keep_rows:
        out_empty = df.iloc[0:0].copy()
        for col in (
            "Aligned_Regime", "Stock_30W_SMA", "Stock_30W_Dist%", "Stock_30W_Slope",
            "Is_Extended", "Extended_Flag", "Sector_30W_Regime", "Sector_30W_Dist%",
            "Stage0_Matrix_Verdict",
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
    stage0_cols = ["Aligned_Regime", "Stock_30W_SMA", "Stock_30W_Dist%", "Extended_Flag"]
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
    overextended_pct: float = DEFAULT_OVEREXTENDED_PCT,
) -> Dict[str, Any]:
    """Evaluate a single NSE index against its 30W SMA and Stage 0 index regime filter."""
    mode = _normalize_primary_regime(primary_regime)
    gate = evaluate_30w_ma_gatekeeper(
        df_daily=df_daily,
        require_slope=require_slope,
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
        value=False,
        key=f"{key_prefix}_require_slope",
        help="Requires SMA_30W[w] > SMA_30W[w-1] for BULL or < prior week for BEAR to skip flat bases.",
    )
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
        "bypass_early_dist": bypass_early_dist,
    }
