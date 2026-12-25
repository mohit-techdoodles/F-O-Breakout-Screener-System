"""
Module: index_tracker_engine.py
Full Index & Sector Command Center Engine (Page 6: pages/6_Index_Tracker.py)

Covers verified NSE Broad Indices (9) and Sectoral Indices (14, with Bank & Fin Services
spanning both groups cleanly without duplicate rows, plus equal-weight F&O proxy for Media):
  - Multi-Horizon Returns: 1D%, 1W%, 1M%, 3M%, 1Y%, 52W High/Low Distance%
  - Moving Averages & Momentum: 20/50/100/200 EMAs, Trend Bias, RSI(14), ATR(14)%
  - Multi-Timeframe Pivots: Daily, Weekly, and Monthly Floor Pivots (PP, R1, R2, S1, S2)
    + optional Camarilla (H3, H4, L3, L4)
  - Fibonacci Retracements (0.382, 0.500, 0.618) & Option 1 Extensions (1.272, 1.618)
  - Intraday (15m / 1H) and Daily / Weekly Candlestick OHLC ingestion for deep-dive charts.
"""

import importlib
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf

import fibonacci_screener_v2
import monthly_pivot_engine
import sector_rotation_engine
import dual_30w_sma_gatekeeper_engine

importlib.reload(fibonacci_screener_v2)
importlib.reload(monthly_pivot_engine)
importlib.reload(sector_rotation_engine)
importlib.reload(dual_30w_sma_gatekeeper_engine)

from fibonacci_screener_v2 import calculate_fractal_pivots, get_fibonacci_array
from monthly_pivot_engine import _compute_floor_pivot_dict, calculate_monthly_pivots, standardize_columns
from sector_rotation_engine import MEDIA_PROXY_CONSTITUENTS


# =====================================================================
# 1. VERIFIED NSE INDEX & SECTOR UNIVERSE CONFIGURATION
# =====================================================================

INDEX_UNIVERSE_CONFIG: Dict[str, Dict[str, Any]] = {
    # Broad & Benchmark Market Indices
    "NIFTY_50": {
        "name": "Nifty 50",
        "feed_symbol": "^NSEI",
        "group": "Broad Market",
        "is_broad": True,
        "is_sector": False,
        "role": "Primary Large-Cap Indian Benchmark",
    },
    "NIFTY_BANK": {
        "name": "Bank Nifty",
        "feed_symbol": "^NSEBANK",
        "group": "Broad & Sectoral",
        "is_broad": True,
        "is_sector": True,
        "role": "High-Beta Banking Anchor",
    },
    "NIFTY_FIN_SERVICE": {
        "name": "FinNifty (Financial Services)",
        "feed_symbol": "NIFTY_FIN_SERVICE.NS",
        "group": "Broad & Sectoral",
        "is_broad": True,
        "is_sector": True,
        "role": "Banking, NBFC, Insurance & Capital Markets",
    },
    "NIFTY_NEXT_50": {
        "name": "Nifty Next 50",
        "feed_symbol": "^NSMIDCP",
        "group": "Broad Market",
        "is_broad": True,
        "is_sector": False,
        "role": "Large-Cap Growth / Next 50",
    },
    "NIFTY_100": {
        "name": "Nifty 100",
        "feed_symbol": "^CNX100",
        "group": "Broad Market",
        "is_broad": True,
        "is_sector": False,
        "role": "Top 100 Large-Cap Universe",
    },
    "NIFTY_500": {
        "name": "Nifty 500 (Broad Market)",
        "feed_symbol": "^CRSLDX",
        "group": "Broad Market",
        "is_broad": True,
        "is_sector": False,
        "role": "Broad Market Baseline (96% Market Cap)",
    },
    "NIFTY_MIDCAP_50": {
        "name": "Nifty Midcap 50",
        "feed_symbol": "^NSEMDCP50",
        "group": "Broad Market",
        "is_broad": True,
        "is_sector": False,
        "role": "Liquid F&O Midcap Benchmark",
    },
    "NIFTY_MIDCAP_150": {
        "name": "Nifty Midcap 150",
        "feed_symbol": "NIFTYMIDCAP150.NS",
        "group": "Broad Market",
        "is_broad": True,
        "is_sector": False,
        "role": "Broad Midcap Risk-Appetite Gauge",
    },
    "INDIA_VIX": {
        "name": "India VIX (Volatility)",
        "feed_symbol": "^INDIAVIX",
        "group": "Volatility Gauge",
        "is_broad": True,
        "is_sector": False,
        "role": "Implied Option Volatility & Fear Index",
    },
    # Dedicated Sectoral Indices (complementing NIFTY_BANK & NIFTY_FIN_SERVICE)
    "NIFTY_PSUBANK": {
        "name": "Nifty PSU Bank",
        "feed_symbol": "^CNXPSUBANK",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "State-Owned Banking Swings",
    },
    "NIFTY_IT": {
        "name": "Nifty IT",
        "feed_symbol": "^CNXIT",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Export / USD-Sensitive Tech",
    },
    "NIFTY_PHARMA": {
        "name": "Nifty Pharma",
        "feed_symbol": "^CNXPHARMA",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Healthcare & Defensive Pharmaceuticals",
    },
    "NIFTY_AUTO": {
        "name": "Nifty Auto",
        "feed_symbol": "^CNXAUTO",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Domestic Cyclical Automobiles",
    },
    "NIFTY_METAL": {
        "name": "Nifty Metal",
        "feed_symbol": "^CNXMETAL",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "High-Beta Commodities & Metals",
    },
    "NIFTY_REALTY": {
        "name": "Nifty Realty",
        "feed_symbol": "^CNXREALTY",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Rate-Sensitive Real Estate",
    },
    "NIFTY_ENERGY": {
        "name": "Nifty Energy",
        "feed_symbol": "^CNXENERGY",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Oil, Gas & Power Utilities",
    },
    "NIFTY_FMCG": {
        "name": "Nifty FMCG",
        "feed_symbol": "^CNXFMCG",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Consumer Staples & Defensives",
    },
    "NIFTY_INFRA": {
        "name": "Nifty Infra",
        "feed_symbol": "^CNXINFRA",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Capex, Cement, Defence & Telecom",
    },
    "NIFTY_CONSUMPTION": {
        "name": "Nifty Consumption",
        "feed_symbol": "^CNXCONSUM",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Consumer Discretionary & Retail",
    },
    "NIFTY_MNC": {
        "name": "Nifty MNC & Chemicals",
        "feed_symbol": "^CNXMNC",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "MNC Industrials & Specialty Chemicals",
    },
    "NIFTY_MEDIA": {
        "name": "Nifty Media (F&O Proxy)",
        "feed_symbol": "CUSTOM_EW_MEDIA",
        "group": "Sectoral",
        "is_broad": False,
        "is_sector": True,
        "role": "Equal-Weight Proxy (SUNTV, PVRINOX)",
    },
}


# =====================================================================
# 2. DATA EXTRACTION & EQUAL-WEIGHT OHLCV SYNTHESIS
# =====================================================================

def _slice_ticker_ohlc(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Slices single-ticker OHLCV DataFrame from a yfinance MultiIndex response."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1) if raw.columns.nlevels > 1 else []
        if ticker in lvl0:
            df = raw[ticker].copy()
        elif ticker in lvl1:
            df = raw.xs(ticker, axis=1, level=1).copy()
    else:
        df = raw.copy()

    df = standardize_columns(df)
    req_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    if len(req_cols) < 4:
        return pd.DataFrame()
    df = df.dropna(subset=req_cols).sort_index()
    return df


def synthesize_equal_weight_ohlc(
    constituent_dfs: Dict[str, pd.DataFrame],
    base_value: float = 1000.0
) -> pd.DataFrame:
    """
    Constructs an equal-weight normalized OHLC DataFrame (anchored at base_value)
    from active Media F&O constituents (`SUNTV`, `PVRINOX`).
    """
    valid: Dict[str, pd.DataFrame] = {}
    for sym, d in constituent_dfs.items():
        if d is not None and not d.empty and all(c in d.columns for c in ("Open", "High", "Low", "Close")):
            clean = d[["Open", "High", "Low", "Close"]].dropna().copy()
            if clean.index.tz is not None:
                clean.index = clean.index.tz_localize(None)
            clean = clean[~clean.index.duplicated(keep="last")].sort_index()
            if len(clean) >= 5 and float(clean["Close"].iloc[0]) > 0:
                base_c = float(clean["Close"].iloc[0])
                valid[sym] = clean / base_c * float(base_value)

    if not valid:
        return pd.DataFrame()

    common_idx = None
    for df_c in valid.values():
        common_idx = df_c.index if common_idx is None else common_idx.intersection(df_c.index)
    if common_idx is None or len(common_idx) < 5:
        return pd.DataFrame()

    common_idx = common_idx.sort_values()
    stacked = [df_c.loc[common_idx] for df_c in valid.values()]
    synth = sum(stacked) / float(len(stacked))
    # Enforce valid candlestick High >= max(Open, Close) & Low <= min(Open, Close)
    synth["High"] = np.maximum(synth["High"], np.maximum(synth["Open"], synth["Close"]))
    synth["Low"] = np.minimum(synth["Low"], np.minimum(synth["Open"], synth["Close"]))
    return synth


def fetch_all_indices_ohlcv(period: str = "2y") -> Dict[str, pd.DataFrame]:
    """
    Batch-downloads daily OHLC data for all configured Broad & Sectoral NSE Indices
    and synthesizes the equal-weight Media F&O proxy.
    """
    tickers = [
        meta["feed_symbol"]
        for meta in INDEX_UNIVERSE_CONFIG.values()
        if meta["feed_symbol"] != "CUSTOM_EW_MEDIA"
    ]
    media_tickers = [f"{s}.NS" for s in MEDIA_PROXY_CONSTITUENTS]
    all_tickers = list(dict.fromkeys(tickers + media_tickers))

    raw = yf.download(all_tickers, period=period, interval="1d", auto_adjust=True, progress=False, threads=True)

    ohlc_map: Dict[str, pd.DataFrame] = {}
    for key, meta in INDEX_UNIVERSE_CONFIG.items():
        if meta["feed_symbol"] == "CUSTOM_EW_MEDIA":
            continue
        sym = meta["feed_symbol"]
        df_idx = _slice_ticker_ohlc(raw, sym)
        # Retry individually if batch download transiently missed a ticker
        if df_idx.empty:
            try:
                raw_single = yf.download(sym, period=period, interval="1d", auto_adjust=True, progress=False)
                df_idx = _slice_ticker_ohlc(raw_single, sym)
            except Exception:
                df_idx = pd.DataFrame()
        if not df_idx.empty:
            if df_idx.index.tz is not None:
                df_idx.index = df_idx.index.tz_localize(None)
            ohlc_map[key] = df_idx

    # Synthesize NIFTY_MEDIA equal-weight OHLC
    media_parts = {
        s: _slice_ticker_ohlc(raw, f"{s}.NS")
        for s in MEDIA_PROXY_CONSTITUENTS
    }
    media_ohlc = synthesize_equal_weight_ohlc(media_parts, base_value=1000.0)
    if not media_ohlc.empty:
        ohlc_map["NIFTY_MEDIA"] = media_ohlc

    return ohlc_map


def fetch_index_chart_ohlc(index_key: str, timeframe_choice: str) -> pd.DataFrame:
    """
    Fetches OHLC candles for the interactive deep-dive chart across:
      - '15m (5 Days)'
      - '1H (1 Month)'
      - 'Daily (1 Year)'
      - 'Weekly (2 Years)'
    """
    meta = INDEX_UNIVERSE_CONFIG.get(index_key)
    if not meta:
        return pd.DataFrame()

    tf_map = {
        "15m (5 Days)": ("5d", "15m"),
        "1H (1 Month)": ("1mo", "60m"),
        "Daily (1 Year)": ("1y", "1d"),
        "Weekly (2 Years)": ("2y", "1d"),
    }
    period, interval = tf_map.get(timeframe_choice, ("1y", "1d"))
    feed_sym = meta["feed_symbol"]

    if feed_sym == "CUSTOM_EW_MEDIA":
        media_tickers = [f"{s}.NS" for s in MEDIA_PROXY_CONSTITUENTS]
        raw = yf.download(media_tickers, period=period, interval=interval, auto_adjust=True, progress=False, threads=True)
        parts = {s: _slice_ticker_ohlc(raw, f"{s}.NS") for s in MEDIA_PROXY_CONSTITUENTS}
        df = synthesize_equal_weight_ohlc(parts, base_value=1000.0)
    else:
        raw = yf.download(feed_sym, period=period, interval=interval, auto_adjust=True, progress=False)
        df = _slice_ticker_ohlc(raw, feed_sym)

    if df.empty:
        return pd.DataFrame()

    if timeframe_choice == "Weekly (2 Years)":
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df.resample("W-FRI").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
        }).dropna(subset=["Close"])

    return df


# =====================================================================
# 3. MULTI-TIMEFRAME INDICATORS, PIVOTS & FIBONACCI ENGINE
# =====================================================================

def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    """Wilder's smoothed 14-period RSI."""
    if closes is None or len(closes) < period + 2:
        return np.nan
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    last_loss = float(avg_loss.iloc[-1])
    last_gain = float(avg_gain.iloc[-1])
    if last_loss == 0:
        return 100.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 1)


def compute_atr(df_d: pd.DataFrame, period: int = 14) -> float:
    """14-day Average True Range."""
    if df_d is None or len(df_d) < period + 2:
        return np.nan
    h = df_d["High"].values.astype(float)
    l = df_d["Low"].values.astype(float)
    c = df_d["Close"].values.astype(float)
    tr = np.zeros(len(df_d), dtype=float)
    for i in range(1, len(df_d)):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    return round(float(pd.Series(tr).rolling(period).mean().iloc[-1]), 2)


def _calc_ret_pct(closes: pd.Series, offset: int) -> float:
    if len(closes) <= offset:
        return np.nan
    prev = float(closes.iloc[-(offset + 1)])
    curr = float(closes.iloc[-1])
    if prev <= 0:
        return np.nan
    return round(((curr - prev) / prev) * 100.0, 2)


def evaluate_single_index(
    index_key: str,
    df_d: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Computes full Command Center analytics for one Index or Sector:
      - Multi-timeframe returns (1D, 1W, 1M, 3M, 1Y, 52W High/Low Dist)
      - 20/50/100/200 EMAs + Trend Alignment + RSI(14) + ATR(14)%
      - Daily, Weekly, and Monthly Floor & Camarilla Pivots
      - 30-day Swing Fibonacci Retracements (0.382/0.500/0.618) & Extensions (1.272/1.618)
    """
    if df_d is None or df_d.empty or len(df_d) < 5:
        return None

    df = standardize_columns(df_d)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index().dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) < 5:
        return None

    info = meta or INDEX_UNIVERSE_CONFIG.get(index_key, {"name": index_key, "feed_symbol": index_key, "group": "Sectoral", "is_broad": False, "is_sector": True})
    closes = df["Close"]
    ltp = float(closes.iloc[-1])
    prev_c = float(closes.iloc[-2]) if len(df) >= 2 else ltp
    day_h = float(df["High"].iloc[-1])
    day_l = float(df["Low"].iloc[-1])
    day_rng_pos = round((ltp - day_l) / (day_h - day_l), 2) if day_h > day_l else 0.50

    # Multi-horizon returns
    ret_1d = _calc_ret_pct(closes, 1)
    ret_1w = _calc_ret_pct(closes, 5)
    ret_1m = _calc_ret_pct(closes, 21)
    ret_3m = _calc_ret_pct(closes, 63)
    ret_1y = _calc_ret_pct(closes, min(252, len(closes) - 1)) if len(closes) > 63 else np.nan

    # 52W Range
    lb_52w = df.iloc[-min(252, len(df)):]
    high_52w = float(lb_52w["High"].max())
    low_52w = float(lb_52w["Low"].min())
    dist_52w_h = round(((ltp - high_52w) / high_52w) * 100.0, 2) if high_52w > 0 else np.nan

    # 20 / 50 / 100 / 200 EMAs
    ema_20 = round(float(closes.ewm(span=20, adjust=False).mean().iloc[-1]), 2)
    ema_50 = round(float(closes.ewm(span=50, adjust=False).mean().iloc[-1]), 2)
    ema_100 = round(float(closes.ewm(span=100, adjust=False).mean().iloc[-1]), 2)
    ema_200 = round(float(closes.ewm(span=200, adjust=False).mean().iloc[-1]), 2)

    ema_score = int(ltp > ema_20) + int(ltp > ema_50) + int(ltp > ema_100) + int(ltp > ema_200)
    if ema_score == 4:
        trend_tag = "🚀 Strong Uptrend (4/4 EMAs)"
    elif ema_score == 3:
        trend_tag = "🟢 Bullish Bias (3/4 EMAs)"
    elif ema_score == 2:
        trend_tag = "⚖️ Neutral / Consolidation (2/4)"
    elif ema_score == 1:
        trend_tag = "🟠 Weak Bias (1/4 EMAs)"
    else:
        trend_tag = "🔴 Bearish Downtrend (0/4 EMAs)"

    rsi_14 = compute_rsi(closes, 14)
    atr_14 = compute_atr(df, 14)
    atr_pct = round((atr_14 / ltp) * 100.0, 2) if (pd.notna(atr_14) and ltp > 0) else np.nan

    # 1) Daily Floor Pivots (strictly from prior completed day bar)
    p_day = df.iloc[-2]
    d_piv = _compute_floor_pivot_dict(float(p_day["High"]), float(p_day["Low"]), float(p_day["Close"]))

    # 2) Weekly Floor Pivots (strictly from prior completed W-FRI week)
    curr_wp = df.index[-1].to_period("W-FRI")
    df_w = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    comp_w = df_w[df_w.index.to_period("W-FRI") < curr_wp]
    if not comp_w.empty:
        pw = comp_w.iloc[-1]
        w_piv = _compute_floor_pivot_dict(float(pw["High"]), float(pw["Low"]), float(pw["Close"]))
    else:
        w_piv = {k: np.nan for k in d_piv}

    # 3) Monthly Floor Pivots (reusing monthly_pivot_engine zero look-ahead)
    m_piv_full = calculate_monthly_pivots(df, target_date=df.index[-1]) or {}

    # 4) 30-Day Swing Fibonacci Levels & Option 1 Extensions
    sh, sl, st_type, _, _ = calculate_fractal_pivots(df, window_bars=30)
    fib_arr = get_fibonacci_array(sh, sl, st_type)
    rng = (sh - sl) if (pd.notna(sh) and pd.notna(sl) and sh > sl) else np.nan
    if pd.notna(rng):
        if st_type == "Bullish":
            ext_1272 = round(sl + 1.272 * rng, 2)
            ext_1618 = round(sl + 1.618 * rng, 2)
        else:
            ext_1272 = round(sh - 1.272 * rng, 2)
            ext_1618 = round(sh - 1.618 * rng, 2)
    else:
        ext_1272, ext_1618 = np.nan, np.nan

    idx_30w = dual_30w_sma_gatekeeper_engine.evaluate_index_30w_row(df_daily=df, live_ltp=ltp)

    return {
        "Index_Key": index_key,
        "Index_Name": info["name"],
        "Feed_Symbol": info["feed_symbol"],
        "Group": info["group"],
        "Is_Broad": bool(info.get("is_broad", False)),
        "Is_Sector": bool(info.get("is_sector", False)),
        "Role": info.get("role", ""),
        "LTP": round(ltp, 2),
        "Aligned_Regime": idx_30w["aligned_regime"],
        "Index_30W_SMA": idx_30w["index_30w_sma"],
        "Index_30W_Dist%": idx_30w["index_30w_dist_pct"],
        "Index_30W_Slope%": idx_30w["slope_pct"],
        "Prev_Close": round(prev_c, 2),
        "Day_High": round(day_h, 2),
        "Day_Low": round(day_l, 2),
        "Day_Range_Pos": day_rng_pos,
        "1D%": ret_1d,
        "1W%": ret_1w,
        "1M%": ret_1m,
        "3M%": ret_3m,
        "1Y%": ret_1y,
        "52W_High": round(high_52w, 2),
        "52W_Low": round(low_52w, 2),
        "Dist_52W_High%": dist_52w_h,
        "EMA_20": ema_20,
        "EMA_50": ema_50,
        "EMA_100": ema_100,
        "EMA_200": ema_200,
        "EMA_Score": f"{ema_score}/4",
        "Trend_Bias": trend_tag,
        "RSI_14": rsi_14,
        "ATR_14": atr_14,
        "ATR%": atr_pct,
        # Daily Pivots
        "D_PP": d_piv["PP"], "D_R1": d_piv["R1"], "D_R2": d_piv["R2"], "D_S1": d_piv["S1"], "D_S2": d_piv["S2"],
        "D_Cam_H3": d_piv["Cam_H3"], "D_Cam_H4": d_piv["Cam_H4"], "D_Cam_L3": d_piv["Cam_L3"], "D_Cam_L4": d_piv["Cam_L4"],
        # Weekly Pivots
        "W_PP": w_piv["PP"], "W_R1": w_piv["R1"], "W_R2": w_piv["R2"], "W_S1": w_piv["S1"], "W_S2": w_piv["S2"],
        "W_Cam_H3": w_piv["Cam_H3"], "W_Cam_H4": w_piv["Cam_H4"], "W_Cam_L3": w_piv["Cam_L3"], "W_Cam_L4": w_piv["Cam_L4"],
        # Monthly Pivots
        "M_PP": m_piv_full.get("Monthly_PP", np.nan),
        "M_R1": m_piv_full.get("Monthly_R1", np.nan),
        "M_R2": m_piv_full.get("Monthly_R2", np.nan),
        "M_S1": m_piv_full.get("Monthly_S1", np.nan),
        "M_S2": m_piv_full.get("Monthly_S2", np.nan),
        "M_Cam_H3": m_piv_full.get("Monthly_Cam_H3", np.nan),
        "M_Cam_H4": m_piv_full.get("Monthly_Cam_H4", np.nan),
        "M_Cam_L3": m_piv_full.get("Monthly_Cam_L3", np.nan),
        "M_Cam_L4": m_piv_full.get("Monthly_Cam_L4", np.nan),
        "Month_Label": m_piv_full.get("Month_Label", "N/A"),
        # 30-Day Swing Fibonacci
        "Swing_Type": st_type,
        "Swing_High": round(sh, 2) if pd.notna(sh) else np.nan,
        "Swing_Low": round(sl, 2) if pd.notna(sl) else np.nan,
        "Fib_0382": round(fib_arr.get("0.382", np.nan), 2) if "0.382" in fib_arr else np.nan,
        "Fib_0500": round(fib_arr.get("0.500", np.nan), 2) if "0.500" in fib_arr else np.nan,
        "Fib_0618": round(fib_arr.get("0.618", np.nan), 2) if "0.618" in fib_arr else np.nan,
        "Fib_Ext_1272": ext_1272,
        "Fib_Ext_1618": ext_1618,
        "Last_Session": df.index[-1].strftime("%Y-%m-%d"),
    }


def build_index_command_center_snapshot(ohlc_map: Optional[Dict[str, pd.DataFrame]] = None) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Computes the complete Index & Sector Matrix across all configured indices.
    Returns (summary_df, ohlc_map).
    """
    data_map = ohlc_map if ohlc_map is not None else fetch_all_indices_ohlcv(period="2y")
    rows = []
    for key, meta in INDEX_UNIVERSE_CONFIG.items():
        df_idx = data_map.get(key)
        if df_idx is None or df_idx.empty:
            continue
        rec = evaluate_single_index(key, df_idx, meta=meta)
        if rec:
            rows.append(rec)

    if not rows:
        return pd.DataFrame(), data_map

    out_df = pd.DataFrame(rows)
    return out_df, data_map
