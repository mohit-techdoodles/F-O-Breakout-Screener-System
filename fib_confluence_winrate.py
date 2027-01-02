"""
Module: fib_confluence_winrate.py
2-Year (730d) Historical Win-Rate & Target 1 / Target 2 (Option 1) Engine
for ALL 13 Categories in Fibonacci Watchlist (pages/2_Fibonacci_Watchlist.py)

Client-Confirmed Specification:
  1. 15m Categories (Cat 1, Cat 4, Cat 6) — Choice A:
     Backtest 1H (60m) candle equivalents over the full 730d (2-year) window
     so all 13 categories share uniform 2-year historical coverage.
  2. Category 11 (2D Rolling OI Buildup >= 5%):
     Uses the system's Price + Volume (RVOL) institutional activity proxy across
     730d+ daily bars, labeled "Price+Volume Proxy (730d)".
  3. Target 1 & Target 2 (Option 1 — Pure Fibonacci Extensions):
     Bullish: Target 1 = 1.272 extension, Target 2 = 1.618 extension
     Bearish: Target 1 = 1.272 extension, Target 2 = 1.618 extension
  4. Standard Watchlist Output Columns (Categories 1–13):
     Target 1 Hit Rate %, Target 2 Hit Rate %, Avg R:R (T1 & T2),
     Historical Setups, Target 1 (₹), Target 2 (₹) + Strategy Edge KPI Banner.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf

from fo_stocks import get_yf_symbol
from volume_profile import calculate_volume_profile
from fibonacci_screener_v2 import (
    get_fibonacci_array,
    calculate_vol_fib_confluence,
    calculate_golden_pivot_confluence,
    resolve_cluster_direction,
    project_option1_extension_targets,
)


CATEGORY_LABELS: Dict[int, str] = {
    1: "MTF Fibonacci Cluster (1H & Micro Swing Confluence)",
    2: "Fibonacci Extension Breakouts & Breakdowns (1.272 & 1.618)",
    3: "Volume Profile + Golden Pocket Confluence",
    4: "Fibonacci Rejection (1H Wick Scanner >= 60%)",
    5: "The 'Golden Pivot' Confluence (Fib + Pivots + Value Area)",
    6: "High Beta Camarilla Reversal Trap (L3/H3 Trap)",
    7: "Institutional Premium/Discount Oscillator (Extreme)",
    8: "The Macro Anchor (Monthly MPOC + Weekly Fib)",
    9: "Weekly CPR Squeeze & Fib Expansion",
    10: "Inside Week + Golden Pocket Compression",
    11: "2-Day Rolling Derivatives OI Buildup (>= 5% Proxy)",
    12: "14-Day Relative Strength Leaders (RS Alpha > 0%)",
    13: "Coiled Spring Volatility Squeeze (NR7 + 120D BB Squeeze)",
}

# Fallback baseline only used if live download fails or 0 setups triggered in sample window
BENCHMARK_STATS: Dict[str, Dict[str, Any]] = {
    f"cat{i}": {
        "t1_win_rate_pct": 45.0,
        "t2_win_rate_pct": 35.0,
        "avg_rr_t1": 1.75,
        "avg_rr_t2": 2.45,
        "sample_size": 0,
        "expectancy_r": 0.24,
        "lookback_label": "Fallback Baseline (No Historical Trigger)",
        "label": CATEGORY_LABELS[i],
    }
    for i in range(1, 14)
}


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
    df.columns = [
        c.capitalize() if str(c).lower() in ["open", "high", "low", "close", "volume"] else c
        for c in df.columns
    ]
    return df


# =====================================================================
# 1. PARALLEL 2-YEAR (730d 1H + 3Y DAILY) DATA INGESTION
# =====================================================================

def fetch_2y_data_for_symbols(
    symbols: List[str],
    max_workers: int = 8
) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Fetches 730d 1-hour (`60m`) and 3y daily (`1d`) bars in parallel for qualifying symbols.
    Returns Dict[symbol -> (df_1h, df_daily)].
    """
    unique_syms = sorted(list(set(str(s).replace(".NS", "").strip().upper() for s in symbols if s)))
    results: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    if not unique_syms:
        return results

    def _download_one(sym: str) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
        yf_sym = get_yf_symbol(sym)
        df_1h = pd.DataFrame()
        for p_win in ("730d", "700d", "365d"):
            try:
                cand_1h = standardize_columns(
                    yf.download(yf_sym, period=p_win, interval="60m", auto_adjust=True, progress=False)
                )
                if cand_1h is not None and not cand_1h.empty:
                    df_1h = cand_1h
                    break
            except Exception:
                continue
        try:
            df_d = yf.download(yf_sym, period="3y", interval="1d", auto_adjust=True, progress=False)
            df_d = standardize_columns(df_d)
        except Exception:
            df_d = pd.DataFrame()
        # Resilience fallback: derive daily OHLCV from 730d 1H bars if yfinance 1d download flakes transiently
        if (df_d is None or df_d.empty) and df_1h is not None and not df_1h.empty:
            try:
                tmp_h = df_1h.copy()
                if tmp_h.index.tz is not None:
                    tmp_h.index = tmp_h.index.tz_localize(None)
                df_d = tmp_h.resample("1D").agg({
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }).dropna(subset=["Close"])
            except Exception:
                pass
        return sym, df_1h, df_d

    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_syms))) as executor:
        futures = [executor.submit(_download_one, sym) for sym in unique_syms]
        for fut in as_completed(futures):
            try:
                sym, df_1h, df_d = fut.result()
                results[sym] = (df_1h, df_d)
            except Exception:
                pass

    return results


# =====================================================================
# 2. SHARED CAUSAL PRIMITIVES & SIMULATION HELPERS
# =====================================================================

def _fast_fractal_pivots(highs: np.ndarray, lows: np.ndarray) -> Tuple[float, float, str]:
    """
    Fast NumPy parity implementation of `fibonacci_screener_v2.calculate_fractal_pivots`
    for a backward-looking slice.
    """
    n = len(highs)
    if n < 5:
        return np.nan, np.nan, "Neutral"

    best_high = -np.inf
    high_pos = -1
    best_low = np.inf
    low_pos = -1

    for i in range(2, n - 2):
        h = highs[i]
        if h >= highs[i - 1] and h >= highs[i - 2] and h >= highs[i + 1] and h >= highs[i + 2]:
            if h > best_high:
                best_high = h
                high_pos = i

        l = lows[i]
        if l <= lows[i - 1] and l <= lows[i - 2] and l <= lows[i + 1] and l <= lows[i + 2]:
            if l < best_low:
                best_low = l
                low_pos = i

    if high_pos == -1:
        high_pos = int(np.argmax(highs))
        best_high = float(highs[high_pos])
    if low_pos == -1:
        low_pos = int(np.argmin(lows))
        best_low = float(lows[low_pos])

    swing_type = "Bullish" if low_pos < high_pos else ("Bearish" if high_pos < low_pos else "Neutral")
    return float(best_high), float(best_low), swing_type


def _build_prior_day_maps(
    df_1h: pd.DataFrame,
    df_d: Optional[pd.DataFrame] = None
) -> Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]:
    """
    Single-pass O(N) grouping building strictly prior completed trading day's:
      1) Volume Profile (`PD_POC`, `PD_VAH`, `PD_VAL`, `top_hvns`)
      2) Daily OHLC (`Prev_H`, `Prev_L`, `Prev_C`)
      3) Daily 14-period ATR (`ATR_14`) strictly prior to `trade_date`
    """
    vp_map: Dict[Any, Dict[str, Any]] = {}
    daily_ohlc_map: Dict[Any, Tuple[float, float, float]] = {}
    atr_map: Dict[Any, float] = {}

    if df_1h is not None and not df_1h.empty and hasattr(df_1h.index, "date"):
        grouped = list(df_1h.groupby(df_1h.index.date, sort=True))
        for idx_i in range(1, len(grouped)):
            td = grouped[idx_i][0]
            p_df = grouped[idx_i - 1][1]
            if len(p_df) >= 2:
                vp_map[td] = calculate_volume_profile(p_df, num_bins=35)
                daily_ohlc_map[td] = (
                    float(p_df["High"].max()),
                    float(p_df["Low"].min()),
                    float(p_df["Close"].iloc[-1]),
                )

    if df_d is not None and not df_d.empty and hasattr(df_d.index, "date"):
        df_d_clean = standardize_columns(df_d)
        d_dates = list(df_d_clean.index.date)
        d_highs = df_d_clean["High"].values.astype(float)
        d_lows = df_d_clean["Low"].values.astype(float)
        d_closes = df_d_clean["Close"].values.astype(float)

        # Calculate 14-day ATR series on daily bars
        n_d = len(df_d_clean)
        tr = np.zeros(n_d, dtype=float)
        for i in range(1, n_d):
            tr[i] = max(
                d_highs[i] - d_lows[i],
                abs(d_highs[i] - d_closes[i - 1]),
                abs(d_lows[i] - d_closes[i - 1]),
            )
        atr_s = pd.Series(tr).rolling(14).mean().values

        for idx_i in range(1, n_d):
            td = d_dates[idx_i]
            if d_dates[idx_i - 1] < td:
                daily_ohlc_map[td] = (
                    float(d_highs[idx_i - 1]),
                    float(d_lows[idx_i - 1]),
                    float(d_closes[idx_i - 1]),
                )
                if not np.isnan(atr_s[idx_i - 1]) and atr_s[idx_i - 1] > 0:
                    atr_map[td] = float(atr_s[idx_i - 1])

    return vp_map, daily_ohlc_map, atr_map


def _simulate_option1_trade(
    direction: int,
    entry_bar: int,
    entry_price: float,
    stop_lvl: float,
    t1_lvl: float,
    t2_lvl: float,
    highs: np.ndarray,
    lows: np.ndarray,
    horizon_bars: int = 70
) -> Optional[Dict[str, Any]]:
    """
    Simulates Option 1 trade outcomes forward from `entry_bar + 1` up to `horizon_bars`.
    Conservative intrabar ordering: Stop Loss checked before Target hits on any single bar.
    """
    risk = abs(entry_price - stop_lvl)
    if risk <= 0:
        return None
    if direction == 1 and (t1_lvl <= entry_price or stop_lvl >= entry_price):
        return None
    if direction == -1 and (t1_lvl >= entry_price or stop_lvl <= entry_price):
        return None

    n = len(highs)
    hit_t1 = False
    hit_t2 = False
    stopped = False

    for f in range(entry_bar + 1, min(entry_bar + horizon_bars, n)):
        if direction == 1:
            if lows[f] <= stop_lvl:
                stopped = True
                break
            if highs[f] >= t1_lvl:
                hit_t1 = True
            if highs[f] >= t2_lvl:
                hit_t2 = True
                break
        else:
            if highs[f] >= stop_lvl:
                stopped = True
                break
            if lows[f] <= t1_lvl:
                hit_t1 = True
            if lows[f] <= t2_lvl:
                hit_t2 = True
                break

    if not (stopped or hit_t1 or hit_t2):
        return None

    rr1 = min(abs(t1_lvl - entry_price) / risk, 6.0)
    rr2 = min(abs(t2_lvl - entry_price) / risk, 8.0)
    return {
        "t1_win": bool(hit_t1),
        "t2_win": bool(hit_t2),
        "rr1": float(rr1),
        "rr2": float(rr2),
    }


def _aggregate_trade_stats(trades: List[Dict[str, Any]], cat_num: int, lookback_label: str) -> Dict[str, Any]:
    bench_key = f"cat{cat_num}"
    if len(trades) < 3:
        fallback = BENCHMARK_STATS[bench_key].copy()
        fallback["sample_size"] = len(trades)
        if cat_num == 11:
            fallback["lookback_label"] = "Price+Volume Proxy (Fallback Baseline)"
        if len(trades) > 0:
            df_t = pd.DataFrame(trades)
            t1_wr = float(df_t["t1_win"].mean() * 100.0)
            t2_wr = float(df_t["t2_win"].mean() * 100.0)
            rr1 = float(df_t["rr1"].mean())
            rr2 = float(df_t["rr2"].mean())
            fallback["t1_win_rate_pct"] = round(t1_wr, 1)
            fallback["t2_win_rate_pct"] = round(t2_wr, 1)
            fallback["avg_rr_t1"] = round(rr1, 2)
            fallback["avg_rr_t2"] = round(rr2, 2)
            fallback["expectancy_r"] = round((t1_wr / 100.0 * rr1) - ((100.0 - t1_wr) / 100.0), 2)
            fallback["lookback_label"] = lookback_label
        return fallback

    df_res = pd.DataFrame(trades)
    t1_wr = float(df_res["t1_win"].mean() * 100.0)
    t2_wr = float(df_res["t2_win"].mean() * 100.0)
    rr1 = float(df_res["rr1"].mean())
    rr2 = float(df_res["rr2"].mean())
    ev_r = (t1_wr / 100.0 * rr1) - ((100.0 - t1_wr) / 100.0 * 1.0)

    return {
        "t1_win_rate_pct": round(t1_wr, 1),
        "t2_win_rate_pct": round(t2_wr, 1),
        "avg_rr_t1": round(rr1, 2),
        "avg_rr_t2": round(rr2, 2),
        "sample_size": len(df_res),
        "expectancy_r": round(ev_r, 2),
        "lookback_label": lookback_label,
        "label": CATEGORY_LABELS.get(cat_num, f"Category {cat_num}"),
    }


def _clean_daily_frame(df_d: Optional[pd.DataFrame], cols: Tuple[str, ...] = ("High", "Low", "Close")) -> pd.DataFrame:
    if df_d is None or df_d.empty:
        return pd.DataFrame()
    d = standardize_columns(df_d)
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    avail = [c for c in cols if c in d.columns]
    if not avail:
        return pd.DataFrame()
    return d.sort_index().dropna(subset=avail)


# =====================================================================
# 3. 2-YEAR BACKTEST EVALUATORS FOR CATEGORIES 1 - 13
# =====================================================================

def compute_category1_winrate_for_symbol(
    df_1h: pd.DataFrame,
    tolerance_pct: float = 0.005,
) -> Dict[str, Any]:
    """
    Category 1 (Choice A — 730d 1H Parity): MTF Fibonacci Cluster.
    Detects Macro (25-bar 1H) and Micro (12-bar 1H) Fib clusters within ±0.5%
    and evaluates Option 1 T1 (1.272) & T2 (1.618).
    """
    if df_1h is None or len(df_1h) < 40:
        return BENCHMARK_STATS["cat1"].copy()

    df_1h = standardize_columns(df_1h)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    n = len(df_1h)

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(25, n - 5):
        if i - last_bar < 10:
            continue

        sh_m, sl_m, st_m = _fast_fractal_pivots(highs[i - 25:i], lows[i - 25:i])
        sh_u, sl_u, st_u = _fast_fractal_pivots(highs[i - 12:i], lows[i - 12:i])
        if any(np.isnan([sh_m, sl_m, sh_u, sl_u])) or sh_m <= sl_m or sh_u <= sl_u or st_m == "Neutral":
            continue

        rng_m = sh_m - sl_m
        if rng_m / sl_m < 0.008:
            continue

        fib_m = get_fibonacci_array(sh_m, sl_m, st_m)
        fib_u = get_fibonacci_array(sh_u, sl_u, st_u)

        cluster_price = np.nan
        for k1 in ("0.382", "0.500", "0.618"):
            v1 = fib_m.get(k1, np.nan)
            if np.isnan(v1) or v1 <= 0:
                continue
            for k2 in ("0.382", "0.500", "0.618"):
                v2 = fib_u.get(k2, np.nan)
                if not np.isnan(v2) and v2 > 0 and abs(v1 - v2) / v1 <= tolerance_pct:
                    cluster_price = (v1 + v2) / 2.0
                    break
            if not np.isnan(cluster_price):
                break

        if np.isnan(cluster_price):
            continue

        if lows[i] <= cluster_price * 1.005 and highs[i] >= cluster_price * 0.995:
            # Option 1 (Cluster Hold / Break Rule): Close >= Cluster -> Bullish, < Cluster -> Bearish
            direction = 1 if resolve_cluster_direction(float(closes[i]), float(cluster_price), swing_type=st_m) else -1
            t1 = (sl_m + 1.272 * rng_m) if direction == 1 else (sh_m - 1.272 * rng_m)
            t2 = (sl_m + 1.618 * rng_m) if direction == 1 else (sh_m - 1.618 * rng_m)
            stop_lvl = (sl_m * 0.998) if direction == 1 else (sh_m * 1.002)

            sim = _simulate_option1_trade(direction, i, float(cluster_price), stop_lvl, t1, t2, highs, lows)
            if sim is not None:
                trades.append(sim)
                last_bar = i

    lbl = f"1H Proxy 2-Year (730d, {n} 1H bars)" if n >= 1000 else f"1H Proxy ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=1, lookback_label=lbl)


def compute_category2_winrate_for_symbol(df_1h: pd.DataFrame) -> Dict[str, Any]:
    """
    Category 2 (730d 1H): Fibonacci Extension Breakouts & Breakdowns (1.272 & 1.618).
    Triggers when Close breaks above 25-bar Swing High or below Swing Low with Volume > 20-bar Avg.
    """
    if df_1h is None or len(df_1h) < 40:
        return BENCHMARK_STATS["cat2"].copy()

    df_1h = standardize_columns(df_1h)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    vols = df_1h["Volume"].values.astype(float) if "Volume" in df_1h.columns else np.ones(len(df_1h))
    n = len(df_1h)

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(25, n - 5):
        if i - last_bar < 10:
            continue

        sh, sl_val, _ = _fast_fractal_pivots(highs[i - 25:i], lows[i - 25:i])
        if np.isnan(sh) or np.isnan(sl_val) or sh <= sl_val:
            continue
        rng = sh - sl_val
        if rng / sl_val < 0.008:
            continue

        avg_vol = float(np.mean(vols[i - 20:i]))
        vol_ok = True if avg_vol <= 0 else (vols[i] > avg_vol)
        if not vol_ok:
            continue

        mid = (sh + sl_val) / 2.0
        c = closes[i]

        if c > sh:
            direction = 1
            t1 = sl_val + 1.272 * rng
            t2 = sl_val + 1.618 * rng
            stop_lvl = mid
        elif c < sl_val:
            direction = -1
            t1 = sh - 1.272 * rng
            t2 = sh - 1.618 * rng
            stop_lvl = mid
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(c), stop_lvl, t1, t2, highs, lows)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    lbl = f"2-Year (730d, {n} 1H bars)" if n >= 1000 else f"Window ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=2, lookback_label=lbl)


def compute_category3_winrate_for_symbol(
    df_1h: pd.DataFrame,
    df_d: Optional[pd.DataFrame] = None,
    tolerance_pct: float = 0.005,
    window_bars: int = 25,
    _cached_maps: Optional[Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]] = None,
) -> Dict[str, Any]:
    """
    Category 3 (730d 1H + 1D): Volume Profile + Golden Pocket Confluence.
    """
    if df_1h is None or len(df_1h) < max(60, window_bars + 10):
        return BENCHMARK_STATS["cat3"].copy()

    df_1h = standardize_columns(df_1h)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    n = len(df_1h)

    if hasattr(df_1h.index, "date"):
        h_dates = df_1h.index.date
        vp_map, _, _ = _cached_maps if _cached_maps is not None else _build_prior_day_maps(df_1h, df_d)
        has_dates = len(vp_map) > 0
    else:
        h_dates = None
        vp_map = {}
        has_dates = False

    trades: List[Dict[str, Any]] = []
    last_trade_bar = -100

    for i in range(window_bars, n - 5):
        if i - last_trade_bar < 10:
            continue

        if has_dates:
            vp = vp_map.get(h_dates[i])
            if not vp:
                continue
        else:
            vp = None

        sh, sl_val, st_type = _fast_fractal_pivots(highs[i - window_bars:i], lows[i - window_bars:i])
        if np.isnan(sh) or np.isnan(sl_val) or sh <= sl_val or st_type == "Neutral":
            continue

        rng = sh - sl_val
        if rng / sl_val < 0.008:
            continue

        fibs = get_fibonacci_array(sh, sl_val, st_type)
        f618 = fibs["0.618"]
        direction = 1 if st_type == "Bullish" else -1
        t1 = (sl_val + 1.272 * rng) if direction == 1 else (sh - 1.272 * rng)
        t2 = (sl_val + 1.618 * rng) if direction == 1 else (sh - 1.618 * rng)
        stop_lvl = (sl_val * 0.998) if direction == 1 else (sh * 1.002)

        if lows[i] <= f618 * 1.005 and highs[i] >= f618 * 0.995:
            if vp is not None:
                is_c3, _, _ = calculate_vol_fib_confluence(
                    f618, vp.get("PD_POC", np.nan), vp.get("top_hvns", []), tolerance_pct=tolerance_pct
                )
            else:
                is_c3 = True

            if is_c3:
                sim = _simulate_option1_trade(direction, i, f618, stop_lvl, t1, t2, highs, lows)
                if sim is not None:
                    trades.append(sim)
                    last_trade_bar = i

    lbl = f"2-Year (730d, {n} 1H bars)" if n >= 1000 else f"Window ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=3, lookback_label=lbl)


def compute_category4_winrate_for_symbol(
    df_1h: pd.DataFrame,
    wick_ratio_threshold: float = 0.60,
) -> Dict[str, Any]:
    """
    Category 4 (Choice A — 730d 1H Parity): Fibonacci Rejection Wick Scanner (>= 60% Wick).
    Detects 1H candlesticks testing 0.500 or 0.618 with rejection wick >= 60% of candle range.
    """
    if df_1h is None or len(df_1h) < 40:
        return BENCHMARK_STATS["cat4"].copy()

    df_1h = standardize_columns(df_1h)
    opens = df_1h["Open"].values.astype(float)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    n = len(df_1h)

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(25, n - 5):
        if i - last_bar < 10:
            continue

        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        c_rng = h - l
        if c_rng <= 0:
            continue
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)

        sh, sl_val, st_type = _fast_fractal_pivots(highs[i - 25:i], lows[i - 25:i])
        if np.isnan(sh) or np.isnan(sl_val) or sh <= sl_val or st_type == "Neutral":
            continue
        rng = sh - sl_val
        if rng / sl_val < 0.008:
            continue

        fibs = get_fibonacci_array(sh, sl_val, st_type)
        targets = (fibs["0.618"], fibs["0.500"])

        bull_rej = any(l <= lvl * 1.002 and c > lvl for lvl in targets) and (lower_wick / c_rng >= wick_ratio_threshold)
        bear_rej = any(h >= lvl * 0.998 and c < lvl for lvl in targets) and (upper_wick / c_rng >= wick_ratio_threshold)

        if bull_rej:
            direction = 1
            t1 = sl_val + 1.272 * rng
            t2 = sl_val + 1.618 * rng
            stop_lvl = min(l, sl_val) * 0.998
        elif bear_rej:
            direction = -1
            t1 = sh - 1.272 * rng
            t2 = sh - 1.618 * rng
            stop_lvl = max(h, sh) * 1.002
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(c), stop_lvl, t1, t2, highs, lows)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    lbl = f"1H Proxy 2-Year (730d, {n} 1H bars)" if n >= 1000 else f"1H Proxy ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=4, lookback_label=lbl)


def compute_category5_winrate_for_symbol(
    df_1h: pd.DataFrame,
    df_d: Optional[pd.DataFrame] = None,
    tolerance_pct: float = 0.005,
    window_bars: int = 25,
    _cached_maps: Optional[Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]] = None,
) -> Dict[str, Any]:
    """
    Category 5 (730d 1H + 1D): The 'Golden Pivot' Confluence (Fib + Pivots + Value Area).
    """
    if df_1h is None or len(df_1h) < max(60, window_bars + 10):
        return BENCHMARK_STATS["cat5"].copy()

    df_1h = standardize_columns(df_1h)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    n = len(df_1h)

    if hasattr(df_1h.index, "date"):
        h_dates = df_1h.index.date
        vp_map, daily_ohlc_map, _ = _cached_maps if _cached_maps is not None else _build_prior_day_maps(df_1h, df_d)
        has_dates = len(vp_map) > 0 and len(daily_ohlc_map) > 0
    else:
        h_dates = None
        vp_map, daily_ohlc_map = {}, {}
        has_dates = False

    trades: List[Dict[str, Any]] = []
    last_trade_bar = -100

    for i in range(window_bars, n - 5):
        if i - last_trade_bar < 10:
            continue

        if has_dates:
            td = h_dates[i]
            vp = vp_map.get(td)
            piv_ohlc = daily_ohlc_map.get(td)
            if not vp or not piv_ohlc:
                continue
        else:
            vp, piv_ohlc = None, None

        sh, sl_val, st_type = _fast_fractal_pivots(highs[i - window_bars:i], lows[i - window_bars:i])
        if np.isnan(sh) or np.isnan(sl_val) or sh <= sl_val or st_type == "Neutral":
            continue

        rng = sh - sl_val
        if rng / sl_val < 0.008:
            continue

        fibs = get_fibonacci_array(sh, sl_val, st_type)
        f618, f500, f786 = fibs["0.618"], fibs["0.500"], fibs["0.786"]
        direction = 1 if st_type == "Bullish" else -1

        if vp is not None and piv_ohlc is not None:
            ph, pl, pc = piv_ohlc
            bar_close = float(closes[i])
            is_b, is_s, gp_zone = calculate_golden_pivot_confluence(
                f500, f618, f786, ph, pl, pc,
                vp.get("PD_VAL", np.nan), vp.get("PD_VAH", np.nan), vp.get("PD_POC", np.nan),
                tolerance_pct=tolerance_pct,
                ltp=bar_close,
            )
            if not (is_b or is_s) or np.isnan(gp_zone):
                continue
            dir5 = 1 if (is_b and not is_s) else (-1 if (is_s and not is_b) else direction)
            zone_lvl = float(gp_zone)
            entry_lvl = bar_close
        else:
            dir5 = direction
            zone_lvl = float((f500 + f618) / 2.0)
            entry_lvl = zone_lvl

        if lows[i] <= zone_lvl * 1.005 and highs[i] >= zone_lvl * 0.995:
            if dir5 == 1:
                t1_5 = sl_val + 1.272 * rng
                t2_5 = sl_val + 1.618 * rng
                if t1_5 <= entry_lvl:
                    t1_5 = entry_lvl + 0.272 * rng
                    t2_5 = entry_lvl + 0.618 * rng
                sl_5 = min(sl_val * 0.998, zone_lvl * 0.995)
            else:
                t1_5 = sh - 1.272 * rng
                t2_5 = sh - 1.618 * rng
                if t1_5 >= entry_lvl:
                    t1_5 = entry_lvl - 0.272 * rng
                    t2_5 = entry_lvl - 0.618 * rng
                sl_5 = max(sh * 1.002, zone_lvl * 1.005)

            sim = _simulate_option1_trade(dir5, i, entry_lvl, sl_5, t1_5, t2_5, highs, lows)
            if sim is not None:
                trades.append(sim)
                last_trade_bar = i

    lbl = f"2-Year (730d, {n} 1H bars)" if n >= 1000 else f"Window ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=5, lookback_label=lbl)


def compute_category6_winrate_for_symbol(
    df_1h: pd.DataFrame,
    df_d: Optional[pd.DataFrame] = None,
    tolerance_pct: float = 0.005,
    _cached_maps: Optional[Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]] = None,
) -> Dict[str, Any]:
    """
    Category 6 (Choice A — 730d 1H Parity): High Beta Camarilla Reversal Trap (L3 / H3 Trap).
    Detects 1H candles breaching Camarilla L3/H3 overlapping 1H Fib 0.618 / 1.272 and reclaiming inside.
    """
    if df_1h is None or len(df_1h) < 40:
        return BENCHMARK_STATS["cat6"].copy()

    df_1h = standardize_columns(df_1h)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    n = len(df_1h)

    if hasattr(df_1h.index, "date"):
        h_dates = df_1h.index.date
        _, daily_ohlc_map, _ = _cached_maps if _cached_maps is not None else _build_prior_day_maps(df_1h, df_d)
        has_dates = len(daily_ohlc_map) > 0
    else:
        h_dates = None
        daily_ohlc_map = {}
        has_dates = False

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(25, n - 5):
        if i - last_bar < 10:
            continue

        sh, sl_val, st_type = _fast_fractal_pivots(highs[i - 25:i], lows[i - 25:i])
        if np.isnan(sh) or np.isnan(sl_val) or sh <= sl_val or st_type == "Neutral":
            continue
        rng = sh - sl_val
        if rng / sl_val < 0.008:
            continue

        fibs = get_fibonacci_array(sh, sl_val, st_type)
        f618 = fibs["0.618"]
        ext_1272_up = sl_val + 1.272 * rng
        ext_1272_dn = sh - 1.272 * rng

        if has_dates:
            piv = daily_ohlc_map.get(h_dates[i])
            if not piv:
                continue
            ph, pl, pc = piv
            d_rng = ph - pl
            if d_rng <= 0:
                continue
            h3 = pc + d_rng * 1.1 / 4.0
            l3 = pc - d_rng * 1.1 / 4.0

            bull_trap = (abs(l3 - f618) / l3 <= tolerance_pct) and (lows[i] < l3) and (closes[i] > l3)
            bear_trap = (
                (abs(h3 - ext_1272_up) / h3 <= tolerance_pct or abs(h3 - f618) / h3 <= tolerance_pct)
                and (highs[i] > h3) and (closes[i] < h3)
            )
        else:
            bull_trap = (lows[i] < f618) and (closes[i] > f618)
            bear_trap = (highs[i] > f618) and (closes[i] < f618)

        c = closes[i]
        if bull_trap:
            direction = 1
            stop_lvl = lows[i] * 0.998
            t1 = max(sl_val + 1.272 * rng, c + 1.272 * (c - stop_lvl))
            t2 = max(sl_val + 1.618 * rng, c + 1.618 * (c - stop_lvl))
        elif bear_trap:
            direction = -1
            stop_lvl = highs[i] * 1.002
            t1 = min(ext_1272_dn, c - 1.272 * (stop_lvl - c))
            t2 = min(sh - 1.618 * rng, c - 1.618 * (stop_lvl - c))
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(c), stop_lvl, t1, t2, highs, lows)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    lbl = f"1H Proxy 2-Year (730d, {n} 1H bars)" if n >= 1000 else f"1H Proxy ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=6, lookback_label=lbl)


def compute_category7_winrate_for_symbol(
    df_1h: pd.DataFrame,
    df_d: Optional[pd.DataFrame] = None,
    _cached_maps: Optional[Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]] = None,
) -> Dict[str, Any]:
    """
    Category 7 (730d 1H + 1D): Institutional Premium/Discount Oscillator (> 2x ATR14 + S3/R3 + ±0.618 Ext).
    Evaluates mean-reversion rubber-band snaps targeting 1.272R / 1.618R against 1.0x ATR stop.
    """
    if df_1h is None or len(df_1h) < 60:
        return BENCHMARK_STATS["cat7"].copy()

    df_1h = standardize_columns(df_1h)
    highs = df_1h["High"].values.astype(float)
    lows = df_1h["Low"].values.astype(float)
    closes = df_1h["Close"].values.astype(float)
    n = len(df_1h)

    if hasattr(df_1h.index, "date"):
        h_dates = df_1h.index.date
        vp_map, daily_ohlc_map, atr_map = _cached_maps if _cached_maps is not None else _build_prior_day_maps(df_1h, df_d)
        has_dates = len(vp_map) > 0 and len(daily_ohlc_map) > 0 and len(atr_map) > 0
    else:
        h_dates = None
        vp_map, daily_ohlc_map, atr_map = {}, {}, {}
        has_dates = False

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(25, n - 5):
        if i - last_bar < 10:
            continue

        sh, sl_val, _ = _fast_fractal_pivots(highs[i - 25:i], lows[i - 25:i])
        if np.isnan(sh) or np.isnan(sl_val) or sh <= sl_val:
            continue
        rng = sh - sl_val
        c = closes[i]

        if has_dates:
            td = h_dates[i]
            vp = vp_map.get(td)
            piv = daily_ohlc_map.get(td)
            atr14 = atr_map.get(td)
            if not vp or not piv or not atr14 or atr14 <= 0:
                continue
            poc = vp.get("PD_POC", np.nan)
            if np.isnan(poc) or poc <= 0:
                continue

            if abs(c - poc) <= 2.0 * atr14:
                continue

            ph, pl, pc = piv
            p = (ph + pl + pc) / 3.0
            s3 = pl - 2.0 * (ph - p)
            r3 = ph + 2.0 * (p - pl)
            fib_dn = sl_val - 0.618 * rng
            fib_up = sl_val + 1.618 * rng

            is_ovs = (abs(c - s3) / s3 <= 0.01 or c <= s3 * 1.005) and (abs(c - fib_dn) / fib_dn <= 0.01 or c <= fib_dn * 1.005)
            is_ovb = (abs(c - r3) / r3 <= 0.01 or c >= r3 * 0.995) and (abs(c - fib_up) / fib_up <= 0.01 or c >= fib_up * 0.995)
            step = atr14
        else:
            step = rng * 0.5
            is_ovs = c <= sl_val
            is_ovb = c >= sh

        if is_ovs:
            direction = 1
            stop_lvl = c - 1.0 * step
            t1 = c + 1.272 * step
            t2 = c + 1.618 * step
        elif is_ovb:
            direction = -1
            stop_lvl = c + 1.0 * step
            t1 = c - 1.272 * step
            t2 = c - 1.618 * step
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(c), stop_lvl, t1, t2, highs, lows)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    lbl = f"2-Year (730d, {n} 1H bars)" if n >= 1000 else f"Window ({n} 1H bars)"
    return _aggregate_trade_stats(trades, cat_num=7, lookback_label=lbl)


def compute_category8_winrate_for_symbol(
    df_d: pd.DataFrame,
    macro_confluence_pct: float = 0.02,
) -> Dict[str, Any]:
    """
    Category 8 (730d+ Daily / Weekly / Monthly): The Macro Anchor (MPOC + Weekly Fib).
    """
    d = _clean_daily_frame(df_d)
    if len(d) < 120:
        return BENCHMARK_STATS["cat8"].copy()

    df_w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    df_m = d.resample("ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(df_w) < 16 or len(df_m) < 2:
        return BENCHMARK_STATS["cat8"].copy()

    opens = d["Open"].values.astype(float)
    highs = d["High"].values.astype(float)
    lows = d["Low"].values.astype(float)
    closes = d["Close"].values.astype(float)
    dates = d.index
    n = len(d)

    m_periods = df_m.index.to_period("M")
    trades: List[Dict[str, Any]] = []
    last_bar = -100

    start_idx = min(100, n // 3)
    for i in range(start_idx, n - 5):
        if i - last_bar < 10:
            continue

        dt = dates[i]
        curr_mp = dt.to_period("M")
        prior_m = df_m[m_periods < curr_mp]
        if prior_m.empty:
            continue
        pm = prior_m.iloc[-1]
        mh, ml, mc = float(pm["High"]), float(pm["Low"]), float(pm["Close"])
        mp = (mh + ml + mc) / 3.0
        ms1, ms2 = 2.0 * mp - mh, mp - (mh - ml)
        mr1, mr2 = 2.0 * mp - ml, mp + (mh - ml)

        prior_w = df_w[df_w.index < dt]
        if len(prior_w) < 15:
            continue
        w_lb = prior_w.iloc[-15:]
        w_h, w_l = float(w_lb["High"].max()), float(w_lb["Low"].min())
        w_rng = w_h - w_l
        if w_rng <= 0:
            continue
        w_618 = w_h - w_rng * 0.618
        w_786 = w_h - w_rng * 0.786

        d_o, d_h, d_l, d_c = opens[i], highs[i], lows[i], closes[i]
        p_o, p_c = opens[i - 1], closes[i - 1]
        body = abs(d_c - d_o)
        ls = min(d_o, d_c) - d_l
        us = d_h - max(d_o, d_c)

        bull_c = (d_c > d_o and d_l <= p_c) or (ls >= 1.5 * body and d_c >= d_o) or (p_c < p_o and d_c > d_o)
        bear_c = (d_c < d_o and d_h >= p_c) or (us >= 1.5 * body and d_c <= d_o) or (p_c > p_o and d_c < d_o)

        fib_hit = any(abs(d_c - wf) / wf <= macro_confluence_pct for wf in (w_618, w_786))
        if not fib_hit:
            continue

        is_bull = bull_c and any(abs(d_c - ms) / ms <= macro_confluence_pct for ms in (mp, ms1, ms2))
        is_bear = (not is_bull) and bear_c and any(abs(d_c - mr) / mr <= macro_confluence_pct for mr in (mp, mr1, mr2))

        if is_bull:
            direction = 1
            stop_lvl = float(np.min(lows[max(0, i - 14):i + 1])) * 0.995
            swing_rng_d = float(np.max(highs[max(0, i - 25):i + 1])) - stop_lvl
            t1 = max(d_c + 1.272 * (d_c - stop_lvl), stop_lvl + 1.272 * max(swing_rng_d, w_rng * 0.5))
            t2 = max(d_c + 1.618 * (d_c - stop_lvl), stop_lvl + 1.618 * max(swing_rng_d, w_rng * 0.5))
        elif is_bear:
            direction = -1
            stop_lvl = float(np.max(highs[max(0, i - 14):i + 1])) * 1.005
            swing_rng_d = stop_lvl - float(np.min(lows[max(0, i - 25):i + 1]))
            t1 = min(d_c - 1.272 * (stop_lvl - d_c), stop_lvl - 1.272 * max(swing_rng_d, w_rng * 0.5))
            t2 = min(d_c - 1.618 * (stop_lvl - d_c), stop_lvl - 1.618 * max(swing_rng_d, w_rng * 0.5))
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(d_c), stop_lvl, t1, t2, highs, lows, horizon_bars=45)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    return _aggregate_trade_stats(trades, cat_num=8, lookback_label=f"2-Year+ ({n} Daily bars)")


def compute_category9_winrate_for_symbol(df_d: pd.DataFrame) -> Dict[str, Any]:
    """
    Category 9 (730d+ Daily -> Weekly): Weekly CPR Squeeze (< 0.5% Width) & +1.272 / +1.618 Fib Expansion.
    """
    d = _clean_daily_frame(df_d)
    if len(d) < 40:
        return BENCHMARK_STATS["cat9"].copy()

    df_w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(df_w) < 4:
        return BENCHMARK_STATS["cat9"].copy()

    highs = d["High"].values.astype(float)
    lows = d["Low"].values.astype(float)
    closes = d["Close"].values.astype(float)
    dates = d.index
    n = len(d)

    trades: List[Dict[str, Any]] = []
    last_week_traded = None

    for i in range(10, n - 5):
        dt = dates[i]
        curr_wp = dt.to_period("W-FRI")
        if curr_wp == last_week_traded:
            continue

        prior_w = df_w[df_w.index.to_period("W-FRI") < curr_wp]
        if prior_w.empty:
            continue
        pw = prior_w.iloc[-1]
        pw_h, pw_l, pw_c = float(pw["High"]), float(pw["Low"]), float(pw["Close"])
        pw_rng = pw_h - pw_l
        if pw_rng <= 0:
            continue

        w_piv = (pw_h + pw_l + pw_c) / 3.0
        w_bc = (pw_h + pw_l) / 2.0
        w_tc = 2.0 * w_piv - w_bc
        cpr_top, cpr_bot = max(w_tc, w_bc), min(w_tc, w_bc)
        if cpr_bot <= 0 or abs(w_tc - w_bc) / cpr_bot >= 0.005:
            continue

        pw_vah = pw_c + pw_rng * 1.1 / 4.0
        pw_val = pw_c - pw_rng * 1.1 / 4.0
        c = closes[i]

        if c > pw_vah and c > cpr_top:
            direction = 1
            t1 = pw_l + pw_rng * 1.272
            t2 = pw_l + pw_rng * 1.618
            stop_lvl = min(w_piv, cpr_bot)
        elif c < pw_val and c < cpr_bot:
            direction = -1
            t1 = pw_h - pw_rng * 1.272
            t2 = pw_h - pw_rng * 1.618
            stop_lvl = max(w_piv, cpr_top)
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(c), stop_lvl, t1, t2, highs, lows, horizon_bars=25)
        if sim is not None:
            trades.append(sim)
            last_week_traded = curr_wp

    return _aggregate_trade_stats(trades, cat_num=9, lookback_label=f"2-Year+ ({n} Daily bars)")


def compute_category10_winrate_for_symbol(df_d: pd.DataFrame) -> Dict[str, Any]:
    """
    Category 10 (730d+ Daily -> Weekly): Inside Week + Golden Pocket Compression.
    """
    d = _clean_daily_frame(df_d)
    if len(d) < 80:
        return BENCHMARK_STATS["cat10"].copy()

    df_w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(df_w) < 18:
        return BENCHMARK_STATS["cat10"].copy()

    w_h = df_w["High"].values.astype(float)
    w_l = df_w["Low"].values.astype(float)
    w_c = df_w["Close"].values.astype(float)
    n_w = len(df_w)

    trades: List[Dict[str, Any]] = []
    for w_idx in range(15, n_w - 4):
        cw_h, cw_l, cw_c = w_h[w_idx], w_l[w_idx], w_c[w_idx]
        pw_h, pw_l = w_h[w_idx - 1], w_l[w_idx - 1]
        if not (cw_h < pw_h and cw_l > pw_l):
            continue

        # Macro 15-week swing up to prior completed week
        lb_h = float(np.max(w_h[w_idx - 15:w_idx]))
        lb_l = float(np.min(w_l[w_idx - 15:w_idx]))
        lb_rng = lb_h - lb_l
        if lb_rng <= 0:
            continue

        macro_levels = (
            lb_h - 0.618 * lb_rng,
            lb_h - 0.500 * lb_rng,
            lb_l + 0.618 * lb_rng,
        )
        if not any(abs(cw_c - lvl) / lvl <= 0.03 for lvl in macro_levels):
            continue

        cw_rng = cw_h - cw_l
        if cw_rng <= 0:
            continue
        w_poc = (cw_h + cw_l + cw_c) / 3.0

        pw_rng = max(cw_rng, pw_h - pw_l)
        if w_poc <= (cw_l + 0.45 * cw_rng):
            direction = 1
            stop_lvl = pw_l * 0.998
            t1 = pw_l + 1.272 * pw_rng
            t2 = pw_l + 1.618 * pw_rng
        else:
            direction = -1
            stop_lvl = pw_h * 1.002
            t1 = pw_h - 1.272 * pw_rng
            t2 = pw_h - 1.618 * pw_rng

        sim = _simulate_option1_trade(direction, w_idx, float(cw_c), stop_lvl, t1, t2, w_h, w_l, horizon_bars=12)
        if sim is not None:
            trades.append(sim)

    return _aggregate_trade_stats(trades, cat_num=10, lookback_label=f"2-Year+ ({n_w} Weekly bars)")


def compute_category11_winrate_for_symbol(df_d: pd.DataFrame) -> Dict[str, Any]:
    """
    Category 11 (730d+ Daily Price+Volume Proxy): 2-Day Rolling OI Buildup (>= 5% Threshold).
    Matches `swing_optimization_filters.calculate_derivatives_confluence` price+RVOL institutional proxy.
    """
    d = _clean_daily_frame(df_d)
    if len(d) < 60:
        return BENCHMARK_STATS["cat11"].copy()

    highs = d["High"].values.astype(float)
    lows = d["Low"].values.astype(float)
    closes = d["Close"].values.astype(float)
    vols = d["Volume"].values.astype(float) if "Volume" in d.columns else np.ones(len(d))
    n = len(d)

    vol_sma30 = pd.Series(vols).rolling(30).mean().shift(1).values
    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(32, n - 5):
        if i - last_bar < 8:
            continue

        base_c = closes[i - 2]
        if base_c <= 0 or np.isnan(vol_sma30[i]) or vol_sma30[i] <= 0:
            continue
        p_delta = (closes[i] - base_c) / base_c * 100.0
        rvol = vols[i] / vol_sma30[i]
        oi_proxy = p_delta * 0.85 + (rvol - 1.0) * 2.0

        sh_10 = float(np.max(highs[i - 10:i + 1]))
        sl_10 = float(np.min(lows[i - 10:i + 1]))
        rng_10 = sh_10 - sl_10
        if rng_10 <= 0:
            continue

        if p_delta > 0 and oi_proxy >= 5.0:
            direction = 1
            stop_lvl = sl_10 * 0.998
            t1 = max(sl_10 + 1.272 * rng_10, closes[i] + 1.272 * (closes[i] - stop_lvl))
            t2 = max(sl_10 + 1.618 * rng_10, closes[i] + 1.618 * (closes[i] - stop_lvl))
        elif p_delta < 0 and (-p_delta * 0.85 + (rvol - 1.0) * 2.0) >= 5.0 and rvol >= 1.5:
            direction = -1
            stop_lvl = sh_10 * 1.002
            t1 = min(sh_10 - 1.272 * rng_10, closes[i] - 1.272 * (stop_lvl - closes[i]))
            t2 = min(sh_10 - 1.618 * rng_10, closes[i] - 1.618 * (stop_lvl - closes[i]))
        else:
            continue

        sim = _simulate_option1_trade(direction, i, float(closes[i]), stop_lvl, t1, t2, highs, lows, horizon_bars=20)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    return _aggregate_trade_stats(trades, cat_num=11, lookback_label=f"Price+Volume Proxy (730d, {n} Daily bars)")


def compute_category12_winrate_for_symbol(
    df_d: pd.DataFrame,
    benchmark_daily: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Category 12 (730d+ Daily vs Index): 14-Day Relative Strength Leaders (RS Alpha > 0%).
    """
    d = _clean_daily_frame(df_d)
    if len(d) < 40:
        return BENCHMARK_STATS["cat12"].copy()

    highs = d["High"].values.astype(float)
    lows = d["Low"].values.astype(float)
    closes = d["Close"].values.astype(float)
    n = len(d)
    ema20 = pd.Series(closes).ewm(span=20, adjust=False).mean().values

    bench_ret_14 = np.zeros(n, dtype=float)
    if benchmark_daily is not None and not benchmark_daily.empty:
        b_clean = _clean_daily_frame(benchmark_daily, cols=("Close",))
        if not b_clean.empty and "Close" in b_clean.columns:
            b_aligned = b_clean["Close"].reindex(d.index).ffill().bfill()
            b_vals = b_aligned.values.astype(float)
            for idx_b in range(14, n):
                if b_vals[idx_b - 14] > 0:
                    bench_ret_14[idx_b] = (b_vals[idx_b] / b_vals[idx_b - 14] - 1.0) * 100.0

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(20, n - 5):
        if i - last_bar < 10:
            continue
        if closes[i - 14] <= 0 or closes[i] <= ema20[i]:
            continue

        ret_s_14 = (closes[i] / closes[i - 14] - 1.0) * 100.0
        alpha = ret_s_14 - bench_ret_14[i]
        if alpha <= 0.0:
            continue

        sh_14 = float(np.max(highs[i - 14:i + 1]))
        sl_14 = float(np.min(lows[i - 14:i + 1]))
        rng_14 = sh_14 - sl_14
        if rng_14 <= 0:
            continue

        stop_lvl = sl_14 * 0.998
        t1 = max(sl_14 + 1.272 * rng_14, closes[i] + 1.272 * (closes[i] - stop_lvl))
        t2 = max(sl_14 + 1.618 * rng_14, closes[i] + 1.618 * (closes[i] - stop_lvl))

        sim = _simulate_option1_trade(1, i, float(closes[i]), stop_lvl, t1, t2, highs, lows, horizon_bars=25)
        if sim is not None:
            trades.append(sim)
            last_bar = i

    return _aggregate_trade_stats(trades, cat_num=12, lookback_label=f"2-Year+ ({n} Daily bars)")


def compute_category13_winrate_for_symbol(df_d: pd.DataFrame) -> Dict[str, Any]:
    """
    Category 13 (730d+ Daily): Coiled Spring Volatility Squeeze (NR7 + 120D BB Squeeze).
    Triggers when squeezed bar breaks above High or below Low on the next trading day.
    """
    d = _clean_daily_frame(df_d)
    if len(d) < 140:
        return BENCHMARK_STATS["cat13"].copy()

    highs = d["High"].values.astype(float)
    lows = d["Low"].values.astype(float)
    closes = d["Close"].values.astype(float)
    n = len(d)

    tr = np.zeros(n, dtype=float)
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    tr_s = pd.Series(tr)
    is_nr7 = (tr_s < tr_s.shift(1).rolling(6).min()).values

    sma20 = pd.Series(closes).rolling(20).mean()
    std20 = pd.Series(closes).rolling(20).std()
    bb_width = (4.0 * std20) / sma20 * 100.0
    is_bb_sq = (bb_width < bb_width.rolling(120).mean().shift(1)).values

    trades: List[Dict[str, Any]] = []
    last_bar = -100

    for i in range(130, n - 6):
        if i - last_bar < 8:
            continue
        if not (bool(is_nr7[i]) or bool(is_bb_sq[i])):
            continue

        # Next-day breakout of coiled bar high / low
        sh_10 = float(np.max(highs[i - 10:i + 1]))
        sl_10 = float(np.min(lows[i - 10:i + 1]))
        rng_10 = sh_10 - sl_10
        if rng_10 <= 0:
            continue

        if highs[i + 1] > highs[i]:
            direction = 1
            entry_px = highs[i]
            stop_lvl = lows[i] * 0.998
            t1 = max(sl_10 + 1.272 * rng_10, entry_px + 1.272 * (entry_px - stop_lvl))
            t2 = max(sl_10 + 1.618 * rng_10, entry_px + 1.618 * (entry_px - stop_lvl))
        elif lows[i + 1] < lows[i]:
            direction = -1
            entry_px = lows[i]
            stop_lvl = highs[i] * 1.002
            t1 = min(sh_10 - 1.272 * rng_10, entry_px - 1.272 * (stop_lvl - entry_px))
            t2 = min(sh_10 - 1.618 * rng_10, entry_px - 1.618 * (stop_lvl - entry_px))
        else:
            continue

        sim = _simulate_option1_trade(direction, i + 1, float(entry_px), stop_lvl, t1, t2, highs, lows, horizon_bars=20)
        if sim is not None:
            trades.append(sim)
            last_bar = i + 1

    return _aggregate_trade_stats(trades, cat_num=13, lookback_label=f"2-Year+ ({n} Daily bars)")


# =====================================================================
# 4. LIVE OPTION 1 TARGET 1 (₹) & TARGET 2 (₹) + DATAFRAME ENRICHMENT
# =====================================================================

def compute_live_targets_option1(
    row: pd.Series,
    category_num: int,
    df_d: Optional[pd.DataFrame] = None,
) -> Tuple[float, float]:
    """
    Computes live actionable Option 1 Fibonacci Extension prices (1.272 and 1.618)
    tailored to each category (1–13).
    """
    sh = row.get("Swing_High_1H", np.nan)
    sl = row.get("Swing_Low_1H", np.nan)
    st_type = str(row.get("Swing_Type_1H", "Neutral"))
    ltp_raw = pd.to_numeric(row.get("LTP", np.nan), errors="coerce")
    ltp = float(ltp_raw) if pd.notna(ltp_raw) and float(ltp_raw) > 0 else np.nan
    chg = float(row.get("Chg%", 0.0)) if pd.notna(row.get("Chg%", 0.0)) else 0.0
    reg_u = str(row.get("Aligned_Regime", row.get("Stock_30W_Regime", "")) or "").upper()
    reg_is_bull = ("STAGE 2" in reg_u) or ("BULL" in reg_u)
    reg_is_bear = ("STAGE 4" in reg_u) or ("BEAR" in reg_u)

    def _apply_daily_swing_floor(t1_cur: float, t2_cur: float, is_bull: bool) -> Tuple[float, float]:
        """Ensure compressed weekly/intraday targets reflect meaningful Option 1 directional swing distance."""
        t1_out, t2_out = t1_cur, t2_cur
        min_step = 0.015 * ltp if pd.notna(ltp) else 0.0
        if df_d is not None and len(df_d) >= 15:
            d_clean = _clean_daily_frame(df_d)
            if len(d_clean) >= 14:
                d_sh = float(d_clean["High"].iloc[-14:].max())
                d_sl = float(d_clean["Low"].iloc[-14:].min())
                d_rng = d_sh - d_sl
                if d_rng > 0:
                    if is_bull:
                        d_t1 = max(d_sl + 1.272 * d_rng, (ltp + min_step) if pd.notna(ltp) else 0.0)
                        d_t2 = max(d_sl + 1.618 * d_rng, d_t1 * 1.01)
                        if pd.isna(t1_out) or (pd.notna(ltp) and (t1_out <= ltp or (t1_out - ltp) < min_step)):
                            t1_out, t2_out = d_t1, d_t2
                    else:
                        d_t1 = min(d_sh - 1.272 * d_rng, (ltp - min_step) if pd.notna(ltp) else 1e12)
                        d_t2 = min(d_sh - 1.618 * d_rng, d_t1 * 0.99)
                        if pd.isna(t1_out) or (pd.notna(ltp) and (t1_out >= ltp or (ltp - t1_out) < min_step)):
                            t1_out, t2_out = d_t1, d_t2
        if pd.notna(ltp) and pd.notna(t1_out):
            if is_bull and (t1_out <= ltp or (t1_out - ltp) < min_step):
                t1_out = ltp + min_step
                t2_out = max(t2_out if pd.notna(t2_out) else 0.0, t1_out * 1.015)
            elif (not is_bull) and (t1_out >= ltp or (ltp - t1_out) < min_step):
                t1_out = ltp - min_step
                t2_out = min(t2_out if pd.notna(t2_out) else 1e12, t1_out * 0.985)
        return round(float(t1_out), 2), round(float(t2_out), 2)

    # Category 2 & Category 9 already compute exact 1.272 / 1.618 extension columns
    if category_num == 2:
        t1 = row.get("Ext_Target_1", np.nan)
        t2 = row.get("Ext_Target_2", np.nan)
        if pd.notna(t1) and pd.notna(t2):
            t1_f, t2_f = float(t1), float(t2)
            if pd.notna(ltp):
                if reg_is_bull and t1_f <= ltp:
                    if pd.notna(sh) and pd.notna(sl) and float(sh) > float(sl):
                        return project_option1_extension_targets(float(sh), float(sl), ltp, True)
                    return _apply_daily_swing_floor(np.nan, np.nan, True)
                if reg_is_bear and t1_f >= ltp:
                    if pd.notna(sh) and pd.notna(sl) and float(sh) > float(sl):
                        return project_option1_extension_targets(float(sh), float(sl), ltp, False)
                    return _apply_daily_swing_floor(np.nan, np.nan, False)
            return round(t1_f, 2), round(t2_f, 2)

    if category_num == 9:
        t1 = row.get("Weekly_Fib_Target_1", np.nan)
        t2 = row.get("Weekly_Fib_Target_2", np.nan)
        if pd.notna(t1) and pd.notna(t2):
            t1_f, t2_f = float(t1), float(t2)
            if pd.isna(ltp):
                return round(t1_f, 2), round(t2_f, 2)
            w_bull = bool(row.get("Weekly_Fib_Exp_Bull", False))
            w_bear = bool(row.get("Weekly_Fib_Exp_Bear", False))
            if reg_is_bull and not w_bear:
                is_bull_9 = True
            elif reg_is_bear and not w_bull:
                is_bull_9 = False
            elif w_bull and not w_bear:
                is_bull_9 = True
            elif w_bear and not w_bull:
                is_bull_9 = False
            else:
                is_bull_9 = (chg >= 0.0) if chg != 0.0 else (t1_f >= ltp)
            return _apply_daily_swing_floor(t1_f, t2_f, is_bull_9)

    # Determine direction by category
    if category_num == 1:
        is_bull_dir = resolve_cluster_direction(
            ltp, row.get("Cluster_Level_Price", np.nan), swing_type=st_type, chg_pct=chg
        )
    elif category_num == 4:
        rej_tag_s = str(row.get("Rejection_Tag", ""))
        if "Bullish" in rej_tag_s:
            is_bull_dir = True
        elif "Bearish" in rej_tag_s:
            is_bull_dir = False
        else:
            is_bull_dir = (st_type != "Bearish")
    elif category_num == 5:
        is_b = bool(row.get("Is_Golden_Pivot_Bullish", False))
        is_s = bool(row.get("Is_Golden_Pivot_Bearish", False))
        is_bull_dir = True if (is_b and not is_s) else (False if (is_s and not is_b) else (st_type != "Bearish"))
    elif category_num == 6:
        is_b = bool(row.get("Is_Camarilla_Trap_Bull", False))
        is_s = bool(row.get("Is_Camarilla_Trap_Bear", False))
        is_bull_dir = True if (is_b and not is_s) else (False if (is_s and not is_b) else (st_type != "Bearish"))
    elif category_num == 7:
        # Mean-reversion: Oversold snaps UP, Overbought snaps DOWN
        is_bull_dir = bool(row.get("Is_Prem_Disc_Oversold", False)) or not bool(row.get("Is_Prem_Disc_Overbought", False))
    elif category_num == 8:
        is_bull_dir = bool(row.get("Is_Macro_Anchor_Bull", False)) or not bool(row.get("Is_Macro_Anchor_Bear", False))
    elif category_num == 10:
        is_bull_dir = bool(row.get("Is_Inside_Week_GP_Bull", False)) or not bool(row.get("Is_Inside_Week_GP_Bear", False))
    elif category_num == 11:
        is_bull_dir = bool(row.get("Is_Long_Buildup_2D", False)) or not bool(row.get("Is_Short_Buildup_2D", False))
    elif category_num == 12:
        # Cat 12 is 14-Day Relative Strength Leaders (RS Alpha > 0%): Bullish RS outperformers unless Stage 4 Bear
        rs_a = pd.to_numeric(row.get("RS_Alpha%", np.nan), errors="coerce")
        if reg_is_bear:
            is_bull_dir = False
        elif pd.notna(rs_a):
            is_bull_dir = float(rs_a) >= 0.0
        else:
            is_bull_dir = True
    elif category_num == 13:
        # Cat 13 Coiled Spring: respect Stage 2 / Stage 4 regime & Coiled_Spring_Tag before intraday Chg% tick
        cs_tag_s = str(row.get("Coiled_Spring_Tag", "") or "")
        if "Bull" in cs_tag_s or reg_is_bull:
            is_bull_dir = True
        elif "Bear" in cs_tag_s or reg_is_bear:
            is_bull_dir = False
        else:
            is_bull_dir = (chg >= 0.0) if chg != 0.0 else (st_type != "Bearish")
    else:
        is_bull_dir = True if reg_is_bull else (False if reg_is_bear else ((st_type == "Bullish") if st_type in ("Bullish", "Bearish") else (chg >= 0.0)))

    # Multi-day positional categories (8, 10, 11, 12, 13) use daily swing range when available
    if category_num in (8, 10, 11, 12, 13) and df_d is not None and len(df_d) >= 15:
        d_clean = _clean_daily_frame(df_d)
        lb = 60 if category_num in (8, 10) else 14
        if len(d_clean) >= lb:
            d_sh = float(d_clean["High"].iloc[-lb:].max())
            d_sl = float(d_clean["Low"].iloc[-lb:].min())
            d_rng = d_sh - d_sl
            if d_rng > 0:
                if is_bull_dir:
                    t1 = max(d_sl + 1.272 * d_rng, ltp + 0.015 * ltp) if pd.notna(ltp) else (d_sl + 1.272 * d_rng)
                    t2 = max(d_sl + 1.618 * d_rng, t1 * 1.01)
                else:
                    t1 = min(d_sh - 1.272 * d_rng, ltp - 0.015 * ltp) if pd.notna(ltp) else (d_sh - 1.272 * d_rng)
                    t2 = min(d_sh - 1.618 * d_rng, t1 * 0.99)
                return round(t1, 2), round(t2, 2)

    if pd.isna(sh) or pd.isna(sl) or sh <= sl:
        ext1 = row.get("Ext_Target_1", np.nan)
        ext2 = row.get("Ext_Target_2", np.nan)
        return (
            round(float(ext1), 2) if pd.notna(ext1) else np.nan,
            round(float(ext2), 2) if pd.notna(ext2) else np.nan,
        )

    return project_option1_extension_targets(float(sh), float(sl), ltp, is_bull_dir)


def compute_category_winrate_dispatch(
    category_num: int,
    df_1h: Optional[pd.DataFrame],
    df_d: Optional[pd.DataFrame] = None,
    benchmark_daily: Optional[pd.DataFrame] = None,
    _cached_maps: Optional[Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]] = None,
) -> Dict[str, Any]:
    """Dispatches category 1–13 backtest computation."""
    if category_num == 1:
        return compute_category1_winrate_for_symbol(df_1h)
    if category_num == 2:
        return compute_category2_winrate_for_symbol(df_1h)
    if category_num == 3:
        return compute_category3_winrate_for_symbol(df_1h, df_d=df_d, _cached_maps=_cached_maps)
    if category_num == 4:
        return compute_category4_winrate_for_symbol(df_1h)
    if category_num == 5:
        return compute_category5_winrate_for_symbol(df_1h, df_d=df_d, _cached_maps=_cached_maps)
    if category_num == 6:
        return compute_category6_winrate_for_symbol(df_1h, df_d=df_d, _cached_maps=_cached_maps)
    if category_num == 7:
        return compute_category7_winrate_for_symbol(df_1h, df_d=df_d, _cached_maps=_cached_maps)
    if category_num == 8:
        return compute_category8_winrate_for_symbol(df_d)
    if category_num == 9:
        return compute_category9_winrate_for_symbol(df_d)
    if category_num == 10:
        return compute_category10_winrate_for_symbol(df_d)
    if category_num == 11:
        return compute_category11_winrate_for_symbol(df_d)
    if category_num == 12:
        return compute_category12_winrate_for_symbol(df_d, benchmark_daily=benchmark_daily)
    if category_num == 13:
        return compute_category13_winrate_for_symbol(df_d)
    return BENCHMARK_STATS.get(f"cat{category_num}", BENCHMARK_STATS["cat3"]).copy()


def precompute_prior_day_maps_for_cache(
    hist_data_cache: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]]
) -> Dict[str, Tuple[Dict[Any, Dict[str, Any]], Dict[Any, Tuple[float, float, float]], Dict[Any, float]]]:
    """
    Precomputes prior-day VP, Pivots & ATR once per unique symbol across Categories 3, 5, 6, 7
    so repeated scans never recompute daily volume profiles.
    """
    maps_cache: Dict[str, Any] = {}
    if not hist_data_cache:
        return maps_cache

    def _build_one(item):
        sym, (df_1h, df_d) = item
        if df_1h is not None and not df_1h.empty and hasattr(df_1h.index, "date"):
            return sym, _build_prior_day_maps(standardize_columns(df_1h), df_d)
        return sym, ({}, {}, {})

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(hist_data_cache)))) as executor:
        for sym, mp in executor.map(_build_one, hist_data_cache.items()):
            maps_cache[sym] = mp
    return maps_cache


def enrich_category_dataframe_with_winrate(
    df: pd.DataFrame,
    category_num: int,
    hist_data_cache: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
    hourly_cache: Optional[Dict[str, pd.DataFrame]] = None,
    benchmark_daily: Optional[pd.DataFrame] = None,
    precomputed_maps: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Enriches ANY Category 1–13 DataFrame with 2-year per-stock backtest metrics
    and live Option 1 Target 1 (₹) / Target 2 (₹) levels:
      - Target 1 Hit Rate %
      - Target 2 Hit Rate %
      - Avg R:R (T1 & T2)
      - Historical Setups
      - Target 1 (₹)
      - Target 2 (₹)
    """
    bench_key = f"cat{category_num}"
    if df is None or df.empty:
        return df, BENCHMARK_STATS.get(bench_key, BENCHMARK_STATS["cat3"]).copy()

    df = df.copy()
    h_map = hist_data_cache if hist_data_cache is not None else {}
    legacy_h = hourly_cache if hourly_cache is not None else {}
    p_maps = precomputed_maps if precomputed_maps is not None else {}

    t1_wrs, t2_wrs = [], []
    rr_t1s, rr_t2s = [], []
    samples, ev_scores = [], []
    live_t1s, live_t2s = [], []
    lookbacks = []

    for _, row in df.iterrows():
        sym = str(row["Symbol"]).replace(".NS", "").strip().upper()
        if sym in h_map:
            df_1h, df_d = h_map[sym]
        else:
            df_1h, df_d = legacy_h.get(sym), None

        cached_m = p_maps.get(sym)
        stats = compute_category_winrate_dispatch(
            category_num=category_num,
            df_1h=df_1h,
            df_d=df_d,
            benchmark_daily=benchmark_daily,
            _cached_maps=cached_m,
        )

        t1_wrs.append(stats["t1_win_rate_pct"])
        t2_wrs.append(stats["t2_win_rate_pct"])
        rr_t1s.append(stats["avg_rr_t1"])
        rr_t2s.append(stats["avg_rr_t2"])
        samples.append(int(stats["sample_size"]))
        ev_scores.append(stats["expectancy_r"])
        lookbacks.append(stats.get("lookback_label", "2-Year (730d)"))

        t1_px, t2_px = compute_live_targets_option1(row, category_num, df_d=df_d)
        live_t1s.append(t1_px)
        live_t2s.append(t2_px)

    df["Target 1 Hit Rate %"] = [f"{w:.1f}%" for w in t1_wrs]
    df["Target 2 Hit Rate %"] = [f"{w:.1f}%" for w in t2_wrs]
    df["Avg R:R (T1 & T2)"] = [f"{r1:.2f}x / {r2:.2f}x" for r1, r2 in zip(rr_t1s, rr_t2s)]
    df["Historical Setups"] = samples
    df["Target 1 (₹)"] = live_t1s
    df["Target 2 (₹)"] = live_t2s
    if category_num == 1 and "Cluster_Level_Price" in df.columns and "LTP" in df.columns:
        df["Cluster Bias"] = [
            "🟢 Bullish (≥ Cluster)"
            if resolve_cluster_direction(
                r.get("LTP", np.nan),
                r.get("Cluster_Level_Price", np.nan),
                swing_type=str(r.get("Swing_Type_1H", "Neutral")),
                chg_pct=float(r.get("Chg%", 0.0) or 0.0) if pd.notna(r.get("Chg%", 0.0)) else 0.0,
            )
            else "🔴 Bearish (< Cluster)"
            for _, r in df.iterrows()
        ]

    aggregate_stats = {
        "t1_win_rate_pct": round(float(np.mean(t1_wrs)), 1),
        "t2_win_rate_pct": round(float(np.mean(t2_wrs)), 1),
        "avg_rr_t1": round(float(np.mean(rr_t1s)), 2),
        "avg_rr_t2": round(float(np.mean(rr_t2s)), 2),
        "sample_size": int(np.sum(samples)),
        "expectancy_r": round(float(np.mean(ev_scores)), 2),
        "lookback_label": lookbacks[0] if lookbacks else "2-Year (730d)",
        "label": CATEGORY_LABELS.get(category_num, f"Category {category_num}"),
    }

    return df, aggregate_stats
