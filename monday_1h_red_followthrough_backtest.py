"""
Monday 1st-Hour Red Candle & 3-Week Follow-Through Backtest Engine
File: monday_1h_red_followthrough_backtest.py

Implements decoupled intraday signal detection (1-Hour 09:15-10:15 AM IST)
with optional Weekly R1 rejection filtering, and evaluates multi-week short
follow-through (Week 1, Week 2, Week 3) on NSE F&O equities.
"""

from datetime import timedelta
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed

CONFIG = {
    "REQUIRE_R1_REJECTION": False,
    "R1_ZONE_TOLERANCE": 0.002,      # 0.2% proximity buffer below Prev_W_R1
    "ENFORCE_SL_INVALIDATION": False, # Invalidate W2/W3 if W1_High >= Monday_1H_High
    "SLIPPAGE_PCT": 0.0,             # Optional execution slippage factor (e.g. 0.001 = 0.1%)
    "MIN_SIGNALS": 5,                # Minimum historical Mondays for statistical scoring
    "TIMEZONE": "Asia/Kolkata",
    "HISTORICAL_PERIOD": "730d"      # Maximum 1-hour horizon allowed by yfinance
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flattens MultiIndex columns and standardizes OHLCV column names."""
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


def backtest_monday_1h_red_followthrough(
    df_1h: pd.DataFrame,
    df_daily: pd.DataFrame,
    require_r1_rejection: bool = False,
    r1_zone_tolerance: float = 0.002,
    enforce_sl_invalidation: bool = False,
    slippage_pct: float = 0.0,
    tz_target: str = "Asia/Kolkata"
) -> pd.DataFrame:
    """
    Backtests Monday 1st-hour red candle short follow-through across 3 forward weeks.

    Parameters:
        df_1h: 1-hour OHLCV DataFrame (ideally up to 730d).
        df_daily: Daily OHLCV DataFrame.
        require_r1_rejection: If True, requires High_1H >= Prev_W_R1 * (1 - tol) and Close_1H < Prev_W_R1.
        r1_zone_tolerance: Proximity buffer below Weekly R1 (default 0.002 = 0.2%).
        enforce_sl_invalidation: Invalidate W2/W3 if Week 1 High breached Monday's 1H High.
        slippage_pct: Execution slippage applied to short entry price.
        tz_target: Target timezone for intraday alignment.

    Returns:
        DataFrame of all triggered Monday signals with follow-through returns.
    """
    if df_1h is None or df_daily is None or df_1h.empty or df_daily.empty:
        return pd.DataFrame()

    df_1h = standardize_columns(df_1h.copy())
    df_daily = standardize_columns(df_daily.copy())

    # Ensure daily has timezone-naive DatetimeIndex for clean weekly resampling
    if df_daily.index.tz is not None:
        df_daily.index = df_daily.index.tz_convert(tz_target).tz_localize(None)

    # 1. Compute Weekly OHLC & Previous Week R1 (zero look-ahead)
    weekly = df_daily.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last"
    }).dropna()

    if len(weekly) < 3:
        return pd.DataFrame()

    weekly["W_P"] = (weekly["High"] + weekly["Low"] + weekly["Close"]) / 3.0
    weekly["W_R1"] = (2.0 * weekly["W_P"]) - weekly["Low"]
    weekly["Prev_W_R1"] = weekly["W_R1"].shift(1)

    # Forward-shift weekly closes, lows, and highs for Week 1 (same), Week 2, Week 3
    weekly["W1_Close"] = weekly["Close"]
    weekly["W1_Low"] = weekly["Low"]
    weekly["W1_High"] = weekly["High"]

    weekly["W2_Close"] = weekly["Close"].shift(-1)
    weekly["W2_Low"] = weekly["Low"].shift(-1)
    weekly["W2_High"] = weekly["High"].shift(-1)

    weekly["W3_Close"] = weekly["Close"].shift(-2)
    weekly["W3_Low"] = weekly["Low"].shift(-2)
    weekly["W3_High"] = weekly["High"].shift(-2)

    # 2. Isolate Monday 1st-Hour (09:15-10:15 IST) and anchor Entry at 10:15 Open
    if df_1h.index.tz is None:
        df_1h.index = df_1h.index.tz_localize("UTC").tz_convert(tz_target)
    else:
        df_1h.index = df_1h.index.tz_convert(tz_target)

    # Calculate next open on the full hourly series
    df_1h["next_open"] = df_1h["Open"].shift(-1)

    try:
        dow = df_1h.index.day_of_week
    except AttributeError:
        dow = df_1h.index.day_of_week

    # Monday 09:15-10:15 bar isolation
    is_monday = (dow == 0)
    is_first_hr = (df_1h.index.hour == 9)
    mon_1h = df_1h[is_monday & is_first_hr].copy()

    if mon_1h.empty:
        return pd.DataFrame()

    # Entry price is 10:15 bar's open (fallback to 09:15 close if next bar unavailable)
    mon_1h["entry_price"] = mon_1h["next_open"].fillna(mon_1h["Close"])
    if slippage_pct > 0:
        mon_1h["entry_price"] = mon_1h["entry_price"] * (1.0 - slippage_pct)

    # 3. Map each Monday to its Friday week-end date and join weekly stats
    mon_dates_naive = mon_1h.index.tz_localize(None)
    try:
        dow_naive = mon_dates_naive.day_of_week
    except AttributeError:
        dow_naive = mon_dates_naive.day_of_week

    mon_1h["week_end"] = (mon_dates_naive.normalize() + pd.to_timedelta(4 - dow_naive, unit="D"))
    mon_1h["monday_date"] = mon_1h.index.strftime("%Y-%m-%d")

    # Rename 1H columns to avoid collision with weekly columns
    mon_1h = mon_1h.rename(columns={
        "Open": "1H_Open",
        "High": "1H_High",
        "Low": "1H_Low",
        "Close": "1H_Close",
        "Volume": "1H_Volume"
    })

    merged = mon_1h.merge(weekly, left_on="week_end", right_index=True, how="inner")
    if merged.empty:
        return pd.DataFrame()

    # 4. Filter Evaluation: Monday 1st-Hour Red Candle (+ Optional Weekly R1 Rejection)
    cond = (merged["1H_Close"] < merged["1H_Open"])  # Red candle: Close < Open

    if require_r1_rejection:
        # High touches within r1_zone_tolerance and Close stays below Weekly R1
        cond &= (merged["1H_High"] >= merged["Prev_W_R1"] * (1.0 - r1_zone_tolerance))
        cond &= (merged["1H_Close"] < merged["Prev_W_R1"])

    signals = merged[cond].copy()
    if signals.empty:
        return pd.DataFrame()

    # 5. Calculate Short Follow-Through % (Positive = Profitable Short Drop)
    # Formula: ((entry_price - W{w}_Close) / entry_price) * 100
    for w in [1, 2, 3]:
        c_col = f"W{w}_Close"
        l_col = f"W{w}_Low"
        h_col = f"W{w}_High"

        # Percentage return from entry to Friday close
        signals[f"W{w}_Close_Ret_%"] = ((signals["entry_price"] - signals[c_col]) / signals["entry_price"]) * 100.0

        # Maximum Favorable Excursion (Maximum Drop %)
        signals[f"W{w}_Max_Drop_%"] = ((signals["entry_price"] - signals[l_col]) / signals["entry_price"]) * 100.0

        # Binary Bearish Outcome Flag (1 = Profitable Short, 0 = Loss)
        signals[f"W{w}_Bearish"] = signals[c_col] < signals["entry_price"]

        # Enforce SL invalidation if enabled:
        # If Week 1 High breaches Monday's 1st-Hour High, subsequent weeks are marked invalidated
        if enforce_sl_invalidation and w > 1:
            stopped_out = signals["W1_High"] >= signals["1H_High"]
            signals.loc[stopped_out, f"W{w}_Bearish"] = False
            signals.loc[stopped_out, f"W{w}_Close_Ret_%"] = signals.loc[stopped_out, "W1_Close_Ret_%"]

    # Filter out forward weeks that haven't occurred yet (NaN values in W2/W3)
    out_cols = [
        "monday_date", "1H_Open", "1H_High", "1H_Low", "1H_Close", "entry_price", "Prev_W_R1",
        "W1_Close", "W1_Close_Ret_%", "W1_Max_Drop_%", "W1_Bearish",
        "W2_Close", "W2_Close_Ret_%", "W2_Max_Drop_%", "W2_Bearish",
        "W3_Close", "W3_Close_Ret_%", "W3_Max_Drop_%", "W3_Bearish"
    ]
    avail_cols = [c for c in out_cols if c in signals.columns]
    signals = signals[avail_cols].sort_values(by="monday_date", ascending=False).reset_index(drop=True)
    return signals


def summarize_ticker_signals(ticker: str, signals: pd.DataFrame) -> Dict[str, Any]:
    """
    Aggregates a ticker's historical signal DataFrame into a summary scorecard.
    """
    if signals is None or signals.empty:
        return {
            "Ticker": ticker,
            "Total_Signals": 0,
            "W1_Win_Rate_%": 0.0,
            "W1_Avg_Ret_%": 0.0,
            "W1_Avg_Max_Drop_%": 0.0,
            "W2_Win_Rate_%": 0.0,
            "W2_Avg_Ret_%": 0.0,
            "W2_Continuation_%": 0.0,
            "W3_Win_Rate_%": 0.0,
            "W3_Avg_Ret_%": 0.0,
            "W3_Continuation_%": 0.0,
        }

    # Week 1 stats (all completed signals)
    w1_valid = signals.dropna(subset=["W1_Close_Ret_%"])
    w1_count = len(w1_valid)
    if w1_count == 0:
        return {"Ticker": ticker, "Total_Signals": 0}

    w1_red = w1_valid["W1_Bearish"].astype(bool)
    w1_win_rate = round(float(w1_red.mean()) * 100.0, 2)
    w1_avg_ret = round(float(w1_valid["W1_Close_Ret_%"].mean()), 2)
    w1_avg_max_drop = round(float(w1_valid["W1_Max_Drop_%"].mean()), 2)

    # Week 2 stats (signals that have completed week 2)
    w2_valid = signals.dropna(subset=["W2_Close_Ret_%"])
    if len(w2_valid) > 0:
        w2_red = w2_valid["W2_Bearish"].astype(bool)
        w2_win_rate = round(float(w2_red.mean()) * 100.0, 2)
        w2_avg_ret = round(float(w2_valid["W2_Close_Ret_%"].mean()), 2)
        w1_in_w2 = w2_valid["W1_Bearish"].astype(bool)
        w2_cont = round(float((w1_in_w2 & w2_red).sum() / w1_in_w2.sum()) * 100.0, 2) if w1_in_w2.sum() > 0 else 0.0
    else:
        w2_win_rate = 0.0
        w2_avg_ret = 0.0
        w2_cont = 0.0

    # Week 3 stats (signals that have completed week 3)
    w3_valid = signals.dropna(subset=["W3_Close_Ret_%"])
    if len(w3_valid) > 0:
        w3_red = w3_valid["W3_Bearish"].astype(bool)
        w3_win_rate = round(float(w3_red.mean()) * 100.0, 2)
        w3_avg_ret = round(float(w3_valid["W3_Close_Ret_%"].mean()), 2)
        w2_in_w3 = w3_valid["W2_Bearish"].astype(bool)
        w3_cont = round(float((w2_in_w3 & w3_red).sum() / w2_in_w3.sum()) * 100.0, 2) if w2_in_w3.sum() > 0 else 0.0
    else:
        w3_win_rate = 0.0
        w3_avg_ret = 0.0
        w3_cont = 0.0

    return {
        "Ticker": ticker,
        "Total_Signals": int(w1_count),
        "W1_Win_Rate_%": w1_win_rate,
        "W1_Avg_Ret_%": w1_avg_ret,
        "W1_Avg_Max_Drop_%": w1_avg_max_drop,
        "W2_Win_Rate_%": w2_win_rate,
        "W2_Avg_Ret_%": w2_avg_ret,
        "W2_Continuation_%": w2_cont,
        "W3_Win_Rate_%": w3_win_rate,
        "W3_Avg_Ret_%": w3_avg_ret,
        "W3_Continuation_%": w3_cont,
    }


def run_universe_backtest(
    symbols: List[str],
    hourly_cache: Optional[Dict[str, pd.DataFrame]] = None,
    daily_cache: Optional[Dict[str, pd.DataFrame]] = None,
    require_r1_rejection: bool = False,
    r1_zone_tolerance: float = 0.002,
    min_signals: int = 5,
    enforce_sl_invalidation: bool = False,
    max_workers: int = 8
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Executes the 3-week follow-through backtest across a universe of F&O tickers.

    Returns:
        Tuple of (Summary Leaderboard DataFrame, Dict of detailed signal DataFrames per symbol)
    """
    summaries = []
    signals_by_symbol = {}

    h_cache = hourly_cache if hourly_cache is not None else {}
    d_cache = daily_cache if daily_cache is not None else {}

    def _process_sym(sym: str):
        try:
            # 1. Obtain daily data (needs at least 25 daily bars for weekly pivots)
            df_d = d_cache.get(sym)
            if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 25:
                yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                df_d = yf.download(yf_sym, period="730d", interval="1d", auto_adjust=True, progress=False)
                if d_cache is not None:
                    d_cache[sym] = df_d

            # 2. Obtain hourly data (needs multi-month / 2-year horizon, at least 120 bars; 14d live cache only has ~70-80 bars)
            df_1h = h_cache.get(sym)
            if df_1h is None or not isinstance(df_1h, pd.DataFrame) or len(df_1h) < 120:
                yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                df_1h = pd.DataFrame()
                for p_win in ("730d", "700d", "365d"):
                    try:
                        cand_h = yf.download(yf_sym, period=p_win, interval="60m", auto_adjust=True, progress=False)
                        if cand_h is not None and not cand_h.empty:
                            df_1h = cand_h
                            break
                    except Exception:
                        continue
                if h_cache is not None and not df_1h.empty:
                    h_cache[sym] = df_1h

            if df_d.empty or df_1h.empty:
                return None, None, None

            sig_df = backtest_monday_1h_red_followthrough(
                df_1h=df_1h,
                df_daily=df_d,
                require_r1_rejection=require_r1_rejection,
                r1_zone_tolerance=r1_zone_tolerance,
                enforce_sl_invalidation=enforce_sl_invalidation
            )

            if sig_df.empty or len(sig_df) < min_signals:
                return None, None, None

            summary = summarize_ticker_signals(sym, sig_df)
            return sym, summary, sig_df
        except Exception:
            return None, None, None

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_sym, sym): sym for sym in symbols}
        for future in as_completed(futures):
            sym, summ, sig_df = future.result()
            if sym is not None and summ is not None and sig_df is not None:
                summaries.append(summ)
                signals_by_symbol[sym] = sig_df

    if not summaries:
        return pd.DataFrame(), {}

    leaderboard = pd.DataFrame(summaries)
    leaderboard = leaderboard.sort_values(
        by=["W1_Win_Rate_%", "W1_Avg_Ret_%", "Total_Signals"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return leaderboard, signals_by_symbol
