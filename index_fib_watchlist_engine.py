"""
Module: index_fib_watchlist_engine.py
Index & Sector Fibonacci Watchlist Engine (20 Directional NSE Indices — Excludes India VIX).

Reuses the core multi-timeframe, Fibonacci V2, Volume/TPO Profile, Swing Optimization,
and 2-Year (730d) Option 1 Backtest engines from:
  - screener_v2_engine.py
  - fibonacci_screener_v2.py
  - swing_optimization_filters.py
  - fib_confluence_winrate.py
  - index_tracker_engine.py
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
import io
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import requests
import yfinance as yf

import index_tracker_engine
import sector_rotation_engine
import screener_v2_engine
import fibonacci_screener_v2
import swing_optimization_filters
import fib_confluence_winrate
import volume_profile
import dual_30w_sma_gatekeeper_engine

importlib.reload(index_tracker_engine)
importlib.reload(sector_rotation_engine)
importlib.reload(screener_v2_engine)
importlib.reload(fibonacci_screener_v2)
importlib.reload(swing_optimization_filters)
importlib.reload(fib_confluence_winrate)
importlib.reload(volume_profile)
importlib.reload(dual_30w_sma_gatekeeper_engine)

from index_tracker_engine import INDEX_UNIVERSE_CONFIG, _slice_ticker_ohlc
from sector_rotation_engine import (
    MEDIA_PROXY_CONSTITUENTS,
    SECTOR_INDEX_CONFIG,
    STOCK_SECTOR_MAP,
)
from screener_v2_engine import (
    calculate_mtf_v2,
    calculate_volume_and_derivatives_v2,
    calculate_weekly_money_zone_v2,
    fetch_universe_data_v2,
)
from volume_profile import calculate_volume_profile
from fib_confluence_winrate import (
    BENCHMARK_STATS,
    standardize_columns,
    precompute_prior_day_maps_for_cache,
    enrich_category_dataframe_with_winrate,
    fetch_2y_data_for_symbols,
    compute_category_winrate_dispatch,
    compute_live_targets_option1,
)


# =====================================================================
# 1. DIRECTIONAL INDEX UNIVERSE (20 INDICES — INDIA VIX EXCLUDED)
# =====================================================================

INDEX_FIB_UNIVERSE: Dict[str, Dict[str, Any]] = {
    k: v for k, v in INDEX_UNIVERSE_CONFIG.items() if k != "INDIA_VIX"
}

BROAD_INDEX_KEYS: List[str] = [
    k for k, v in INDEX_FIB_UNIVERSE.items() if v.get("is_broad")
]

SECTOR_INDEX_KEYS: List[str] = [
    k for k, v in INDEX_FIB_UNIVERSE.items() if v.get("is_sector")
]


def get_index_fib_keys(scope_choice: str) -> List[str]:
    """Returns directional index keys matching the sidebar universe scope."""
    if scope_choice.startswith("Broad Market"):
        return list(BROAD_INDEX_KEYS)
    if scope_choice.startswith("Sectoral"):
        return list(SECTOR_INDEX_KEYS)
    return list(INDEX_FIB_UNIVERSE.keys())


# =====================================================================
# 2. EQUAL-WEIGHT MEDIA PROXY & MULTI-TIMEFRAME DATA INGESTION
# =====================================================================

def synthesize_equal_weight_ohlcv(
    constituent_dfs: Dict[str, pd.DataFrame],
    base_value: float = 1000.0
) -> pd.DataFrame:
    """
    Constructs an equal-weight normalized OHLCV DataFrame (anchored at base_value)
    from Media F&O constituents (`SUNTV`, `PVRINOX`), preserving combined Volume when available.
    """
    valid: Dict[str, pd.DataFrame] = {}
    for sym, d in constituent_dfs.items():
        if d is None or d.empty:
            continue
        std = standardize_columns(d)
        if not all(c in std.columns for c in ("Open", "High", "Low", "Close")):
            continue
        cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in std.columns else [])
        clean = std[cols].dropna(subset=["Open", "High", "Low", "Close"]).copy()
        if "Volume" not in clean.columns:
            clean["Volume"] = 0.0
        else:
            clean["Volume"] = clean["Volume"].fillna(0.0)
        if clean.index.tz is not None:
            clean.index = clean.index.tz_localize(None)
        clean = clean[~clean.index.duplicated(keep="last")].sort_index()
        if len(clean) >= 5 and float(clean["Close"].iloc[0]) > 0:
            base_c = float(clean["Close"].iloc[0])
            norm = pd.DataFrame(index=clean.index)
            for c in ("Open", "High", "Low", "Close"):
                norm[c] = clean[c].astype(float) / base_c * float(base_value)
            norm["Volume"] = clean["Volume"].astype(float)
            valid[sym] = norm

    if not valid:
        return pd.DataFrame()

    common_idx = None
    for df_c in valid.values():
        common_idx = df_c.index if common_idx is None else common_idx.intersection(df_c.index)
    if common_idx is None or len(common_idx) < 5:
        return pd.DataFrame()

    common_idx = common_idx.sort_values()
    n_parts = float(len(valid))
    ohlc_sum = sum(df_c.loc[common_idx, ["Open", "High", "Low", "Close"]] for df_c in valid.values()) / n_parts
    vol_sum = sum(df_c.loc[common_idx, "Volume"] for df_c in valid.values())

    synth = ohlc_sum.copy()
    synth["Volume"] = vol_sum
    synth["High"] = np.maximum(synth["High"], np.maximum(synth["Open"], synth["Close"]))
    synth["Low"] = np.minimum(synth["Low"], np.minimum(synth["Open"], synth["Close"]))
    return synth


def _slice_ohlcv_ticker(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Slices a 5-column OHLCV DataFrame for a single ticker from a batch download."""
    df = _slice_ticker_ohlc(raw, ticker)
    if df.empty:
        return df
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    else:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_index_live_data(
    index_keys: List[str],
    timeframe: str = "5m"
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Batch-downloads 5d intraday (`timeframe`) and 1y daily OHLCV DataFrames
    for the requested directional NSE Indices.
    Returns `(intra_map, daily_map)` keyed by `index_key`.
    """
    clean_keys = [k for k in index_keys if k in INDEX_FIB_UNIVERSE]
    if not clean_keys:
        return {}, {}

    tickers = [
        INDEX_FIB_UNIVERSE[k]["feed_symbol"]
        for k in clean_keys
        if INDEX_FIB_UNIVERSE[k]["feed_symbol"] != "CUSTOM_EW_MEDIA"
    ]
    needs_media = "NIFTY_MEDIA" in clean_keys
    media_tickers = [f"{s}.NS" for s in MEDIA_PROXY_CONSTITUENTS] if needs_media else []
    all_tickers = list(dict.fromkeys(tickers + media_tickers))

    intra_period = "5d" if timeframe in ("5m", "15m") else "1mo"

    try:
        raw_intra = yf.download(all_tickers, period=intra_period, interval=timeframe, auto_adjust=True, progress=False, threads=True)
    except Exception:
        raw_intra = pd.DataFrame()

    try:
        raw_daily = yf.download(all_tickers, period="1y", interval="1d", auto_adjust=True, progress=False, threads=True)
    except Exception:
        raw_daily = pd.DataFrame()

    intra_map: Dict[str, pd.DataFrame] = {}
    daily_map: Dict[str, pd.DataFrame] = {}

    for k in clean_keys:
        feed = INDEX_FIB_UNIVERSE[k]["feed_symbol"]
        if feed == "CUSTOM_EW_MEDIA":
            continue
        df_i = _slice_ohlcv_ticker(raw_intra, feed)
        if df_i.empty:
            try:
                df_i = _slice_ohlcv_ticker(
                    yf.download(feed, period=intra_period, interval=timeframe, auto_adjust=True, progress=False),
                    feed,
                )
            except Exception:
                df_i = pd.DataFrame()
        df_d = _slice_ohlcv_ticker(raw_daily, feed)
        if df_d.empty:
            try:
                df_d = _slice_ohlcv_ticker(
                    yf.download(feed, period="1y", interval="1d", auto_adjust=True, progress=False),
                    feed,
                )
            except Exception:
                df_d = pd.DataFrame()

        if not df_i.empty:
            intra_map[k] = df_i
        if not df_d.empty:
            daily_map[k] = df_d

    if needs_media:
        m_intra_parts = {s: _slice_ohlcv_ticker(raw_intra, f"{s}.NS") for s in MEDIA_PROXY_CONSTITUENTS}
        m_daily_parts = {s: _slice_ohlcv_ticker(raw_daily, f"{s}.NS") for s in MEDIA_PROXY_CONSTITUENTS}
        m_intra = synthesize_equal_weight_ohlcv(m_intra_parts, base_value=1000.0)
        m_daily = synthesize_equal_weight_ohlcv(m_daily_parts, base_value=1000.0)
        if not m_intra.empty:
            intra_map["NIFTY_MEDIA"] = m_intra
        if not m_daily.empty:
            daily_map["NIFTY_MEDIA"] = m_daily

    return intra_map, daily_map


def fetch_index_2y_data_for_winrate(
    index_keys: List[str],
    max_workers: int = 6
) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Fetches 730d 1-hour (`60m`) and 3y daily (`1d`) bars for qualifying NSE indices.
    Returns `Dict[index_key -> (df_1h, df_d)]`.
    """
    unique_keys = sorted(set(k for k in index_keys if k in INDEX_FIB_UNIVERSE))
    results: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    if not unique_keys:
        return results

    def _download_one(idx_key: str) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
        feed = INDEX_FIB_UNIVERSE[idx_key]["feed_symbol"]
        if feed == "CUSTOM_EW_MEDIA":
            m_tickers = [f"{s}.NS" for s in MEDIA_PROXY_CONSTITUENTS]
            try:
                raw_h = yf.download(m_tickers, period="730d", interval="60m", auto_adjust=True, progress=False, threads=True)
                df_1h = synthesize_equal_weight_ohlcv({s: _slice_ohlcv_ticker(raw_h, f"{s}.NS") for s in MEDIA_PROXY_CONSTITUENTS})
            except Exception:
                df_1h = pd.DataFrame()
            try:
                raw_d = yf.download(m_tickers, period="3y", interval="1d", auto_adjust=True, progress=False, threads=True)
                df_d = synthesize_equal_weight_ohlcv({s: _slice_ohlcv_ticker(raw_d, f"{s}.NS") for s in MEDIA_PROXY_CONSTITUENTS})
            except Exception:
                df_d = pd.DataFrame()
            return idx_key, df_1h, df_d

        try:
            df_1h = _slice_ohlcv_ticker(
                yf.download(feed, period="730d", interval="60m", auto_adjust=True, progress=False),
                feed,
            )
        except Exception:
            df_1h = pd.DataFrame()
        try:
            df_d = _slice_ohlcv_ticker(
                yf.download(feed, period="3y", interval="1d", auto_adjust=True, progress=False),
                feed,
            )
        except Exception:
            df_d = pd.DataFrame()

        if (df_d is None or df_d.empty) and df_1h is not None and not df_1h.empty:
            try:
                df_d = df_1h.resample("1D").agg({
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }).dropna(subset=["Close"])
            except Exception:
                pass
        return idx_key, df_1h, df_d

    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_keys))) as executor:
        futures = [executor.submit(_download_one, k) for k in unique_keys]
        for fut in as_completed(futures):
            try:
                k, df_1h, df_d = fut.result()
                results[k] = (df_1h, df_d)
            except Exception:
                pass

    return results


# =====================================================================
# 3. FULL 13-CATEGORY INDEX UNIVERSE EVALUATION
# =====================================================================

def evaluate_index_universe_v2(
    index_keys: List[str],
    timeframe: str = "5m",
    intra_map: Optional[Dict[str, pd.DataFrame]] = None,
    daily_map: Optional[Dict[str, pd.DataFrame]] = None,
    df_benchmark: Optional[pd.DataFrame] = None,
    benchmark_name: str = "NIFTY_TOTAL_MARKET",
    stage0_primary_regime: str = "Both",
    stage0_require_slope: bool = True,
    stage0_slope_threshold_pct: float = 0.25,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs the complete 13-category Fibonacci, Confluence & Swing Optimization pipeline
    across all directional NSE Indices & Sectors (excluding India VIX).
    Uses identical math/filters to `screener_v2_engine.fetch_universe_data_v2`,
    replacing equity futures fields with Index Category Group & Role.
    """
    clean_keys = [k for k in index_keys if k in INDEX_FIB_UNIVERSE]
    if not clean_keys:
        return pd.DataFrame(), {}

    if intra_map is None or daily_map is None:
        dl_intra, dl_daily = fetch_index_live_data(clean_keys, timeframe=timeframe)
        if intra_map is None:
            intra_map = dl_intra
        if daily_map is None:
            daily_map = dl_daily

    if df_benchmark is None or df_benchmark.empty:
        try:
            df_benchmark = swing_optimization_filters.fetch_benchmark_daily_data(benchmark_name)
        except Exception:
            df_benchmark = pd.DataFrame()

    records: List[Dict[str, Any]] = []
    live_date_str = "N/A"
    stage0_active = dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_primary_regime) != "OFF"
    stage0_skipped = 0

    for idx_key in clean_keys:
        meta_cfg = INDEX_FIB_UNIVERSE[idx_key]
        sub_intra = intra_map.get(idx_key, pd.DataFrame())
        sub_1y = daily_map.get(idx_key, pd.DataFrame())

        if sub_intra is None or sub_intra.empty or len(sub_intra) < 5:
            continue

        dates = sorted(list(set(sub_intra.index.date)))
        if len(dates) < 2:
            continue

        curr_date = dates[-1]
        prev_date = dates[-2]
        live_date_str = str(curr_date)

        prev_candles = sub_intra[sub_intra.index.date == prev_date]
        curr_candles = sub_intra[sub_intra.index.date == curr_date]
        if prev_candles.empty or curr_candles.empty:
            continue

        vp = calculate_volume_profile(prev_candles)
        if np.isnan(vp["PD_VAH"]) or np.isnan(vp["PD_VAL"]):
            continue

        ltp = round(float(curr_candles["Close"].iloc[-1]), 2)
        day_high = round(float(curr_candles["High"].max()), 2)
        day_low = round(float(curr_candles["Low"].min()), 2)
        prev_close = round(float(prev_candles["Close"].iloc[-1]), 2)
        chg_pct = ((ltp - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        # Stage 0: Index 30-Week SMA Primary Gatekeeper (short-circuits before Stage 1 computations)
        idx_30w = dual_30w_sma_gatekeeper_engine.evaluate_index_30w_row(
            df_daily=sub_1y,
            live_ltp=ltp,
            primary_regime=stage0_primary_regime,
            require_slope=stage0_require_slope,
            slope_threshold_pct=stage0_slope_threshold_pct,
        )
        if stage0_active and not idx_30w["passed"]:
            stage0_skipped += 1
            continue

        day_vol = float(curr_candles["Volume"].sum()) if "Volume" in curr_candles.columns else 0.0
        if day_vol <= 0 and sub_1y is not None and not sub_1y.empty and "Volume" in sub_1y.columns:
            day_vol = float(sub_1y["Volume"].iloc[-1])

        prev_h = float(prev_candles["High"].max())
        prev_l = float(prev_candles["Low"].min())
        mtf_info = calculate_mtf_v2(sub_intra, pdh_fallback=prev_h, pdl_fallback=prev_l)

        day_range = max(day_high - day_low, 1e-6)
        spot_range_pos = round((ltp - day_low) / day_range, 2) if day_high > day_low else 0.5

        df_w = None
        if sub_1y is not None and not sub_1y.empty and len(sub_1y) >= 15:
            try:
                df_w = sub_1y.resample("W-FRI").agg({
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }).dropna(subset=["Close"])
            except Exception:
                df_w = None

        vol_deriv = calculate_volume_and_derivatives_v2(sub_1y, curr_day_vol=day_vol, ltp=ltp, prev_close=prev_close)
        weekly_mz = calculate_weekly_money_zone_v2(sub_1y, ltp=ltp, df_w=df_w)

        try:
            fib_v2 = fibonacci_screener_v2.calculate_fibonacci_v2_enhancements(
                sub_intra=sub_intra,
                sub_1y=sub_1y,
                prev_candles=prev_candles,
                curr_candles=curr_candles,
                ltp=ltp,
                vp=vp,
                is_opt_c_breakin=mtf_info.get("opt_c_breakin", False),
                df_w=df_w,
                df_15m=mtf_info.get("df_15m_all"),
            )
        except TypeError:
            fib_v2 = fibonacci_screener_v2.calculate_fibonacci_v2_enhancements(
                sub_intra=sub_intra,
                sub_1y=sub_1y,
                prev_candles=prev_candles,
                curr_candles=curr_candles,
                ltp=ltp,
                vp=vp,
                is_opt_c_breakin=mtf_info.get("opt_c_breakin", False),
            )

        try:
            swing_opt = swing_optimization_filters.evaluate_swing_optimization(
                stock_df=sub_1y,
                benchmark_df=df_benchmark,
                fib_v2=fib_v2,
                weekly_mz=weekly_mz,
                ltp=ltp,
                prev_close=prev_close,
                rvol=vol_deriv.get("rvol", 1.0),
            )
        except Exception:
            swing_opt = {
                "is_long_buildup_2d": False, "is_short_buildup_2d": False,
                "oi_2d_change_pct": 0.0, "price_2d_delta_pct": 0.0, "oi_buildup_2d": "Neutral",
                "is_rs_outperforming": False, "is_rs_underperforming": False,
                "rs_alpha_pct": 0.0, "ret_stock_14d": 0.0, "ret_index_14d": 0.0, "rs_status": "Neutral",
                "is_nr7": False, "is_bb_squeeze": False, "is_coiled_spring": False,
                "bb_width_pct": 0.0, "bb_width_120_avg_pct": 0.0, "coiled_spring_tag": "Normal",
            }

        records.append({
            "Index_Key": idx_key,
            "Symbol": meta_cfg["name"],
            "Feed_Symbol": meta_cfg["feed_symbol"],
            "Category_Group": meta_cfg["group"],
            "Index_Role": meta_cfg["role"],
            "Is_Broad": bool(meta_cfg["is_broad"]),
            "Is_Sector": bool(meta_cfg["is_sector"]),
            "LTP": ltp,
            "Chg%": round(chg_pct, 2),
            "Aligned_Regime": idx_30w["aligned_regime"],
            "Index_30W_SMA": idx_30w["index_30w_sma"],
            "Index_30W_Dist%": idx_30w["index_30w_dist_pct"],
            "Index_30W_Slope": idx_30w["slope"],
            "Index_30W_Slope%": idx_30w["slope_pct"],
            "Extended_Flag": idx_30w["extended_flag"],
            "Spot_Close": ltp,
            "Spot_Range_Pos": spot_range_pos,
            "Day_High": day_high,
            "Day_Low": day_low,
            "PD_VAH": round(float(vp["PD_VAH"]), 2),
            "PD_VAL": round(float(vp["PD_VAL"]), 2),
            "PD_POC": round(float(vp["PD_POC"]), 2),
            "RVOL": vol_deriv["rvol"],
            "RVOL_Tag": f"🔥 {vol_deriv['rvol']}x" if vol_deriv["is_rvol_valid"] else f"{vol_deriv['rvol']}x",
            "Is_Cluster_Active": fib_v2["is_cluster_active"],
            "Cluster_Level_Price": fib_v2["cluster_level_price"],
            "Cluster_Labels": fib_v2["cluster_labels"],
            "Cluster_Bias": fib_v2.get("cluster_bias", "None"),
            "Cluster_Target_1": fib_v2.get("cluster_target_1", np.nan),
            "Cluster_Target_2": fib_v2.get("cluster_target_2", np.nan),
            "Is_Ext_Breakout": fib_v2["is_ext_breakout"],
            "Ext_Target_1": fib_v2["ext_target_1"],
            "Ext_Target_2": fib_v2["ext_target_2"],
            "Dist_To_Ext_1%": fib_v2["dist_to_ext_1_pct"],
            "Ext_Setup_Tag": fib_v2["ext_setup_tag"],
            "Vol_Fib_Confluence_Flag": fib_v2["vol_fib_confluence_flag"],
            "Confluence_Node_Type": fib_v2["confluence_node_type"],
            "Confluence_Node_Price": fib_v2["confluence_node_price"],
            "Is_Fib_Rejection": fib_v2["is_fib_rejection"],
            "Rejection_Level": fib_v2["rejection_level"],
            "Rejection_Wick%": fib_v2["rejection_wick_pct"],
            "Rejection_Tag": fib_v2["rejection_tag"],
            "Is_Golden_Pivot_Bullish": fib_v2["is_golden_pivot_bullish"],
            "Is_Golden_Pivot_Bearish": fib_v2["is_golden_pivot_bearish"],
            "Golden_Pivot_Zone": fib_v2["golden_pivot_zone"],
            "Golden_Pivot_Tag": fib_v2.get("golden_pivot_tag", "None"),
            "Is_Camarilla_Trap_Bull": fib_v2["is_camarilla_trap_bull"],
            "Is_Camarilla_Trap_Bear": fib_v2["is_camarilla_trap_bear"],
            "Camarilla_Trap_Level": fib_v2["camarilla_trap_level"],
            "Camarilla_Trap_Tag": fib_v2["camarilla_trap_tag"],
            "Is_Prem_Disc_Oversold": fib_v2["is_prem_disc_oversold"],
            "Is_Prem_Disc_Overbought": fib_v2["is_prem_disc_overbought"],
            "Prem_Disc_Status": fib_v2["prem_disc_status"],
            "Dist_From_POC_ATR": fib_v2["dist_from_poc_atr"],
            "Is_Macro_Anchor_Bull": fib_v2["is_macro_anchor_bull"],
            "Is_Macro_Anchor_Bear": fib_v2["is_macro_anchor_bear"],
            "Macro_Anchor_Zone": fib_v2["macro_anchor_zone"],
            "Macro_Anchor_Tag": fib_v2["macro_anchor_tag"],
            "Weekly_CPR_Squeeze_Active": fib_v2["weekly_cpr_squeeze_active"],
            "Weekly_Fib_Target_1": fib_v2["weekly_fib_target_1"],
            "Weekly_Fib_Target_2": fib_v2["weekly_fib_target_2"],
            "Weekly_CPR_Width%": weekly_mz["next_w_cpr_width_pct"],
            "Is_Inside_Week_GP_Bull": fib_v2["is_inside_week_gp_bull"],
            "Is_Inside_Week_GP_Bear": fib_v2["is_inside_week_gp_bear"],
            "Inside_Week_GP_Status": fib_v2["inside_week_gp_status"],
            "Swing_High_1H": fib_v2["swing_high_1h"],
            "Swing_Low_1H": fib_v2["swing_low_1h"],
            "Swing_Type_1H": fib_v2["swing_type_1h"],
            "Fib_0618_1H": fib_v2["fib_0618_1h"],
            "Fib_0500_1H": fib_v2["fib_0500_1h"],
            "RS_Alpha%": swing_opt["rs_alpha_pct"],
            "Is_RS_Outperforming": swing_opt["is_rs_outperforming"],
            "Ret_Index_Cand_14D%": swing_opt["ret_stock_14d"],
            "Ret_Bench_14D%": swing_opt["ret_index_14d"],
            "RS_Status": swing_opt["rs_status"],
            "OI_2D_Change%": swing_opt["oi_2d_change_pct"],
            "Price_2D_Delta%": swing_opt["price_2d_delta_pct"],
            "Is_Long_Buildup_2D": swing_opt["is_long_buildup_2d"],
            "Is_Short_Buildup_2D": swing_opt["is_short_buildup_2d"],
            "Momentum_2D_Label": swing_opt["oi_buildup_2d"],
            "Is_NR7": swing_opt["is_nr7"],
            "Is_BB_Squeeze": swing_opt["is_bb_squeeze"],
            "Is_Coiled_Spring": swing_opt["is_coiled_spring"],
            "BB_Width%": swing_opt["bb_width_pct"],
            "BB_Width_120_Avg%": swing_opt["bb_width_120_avg_pct"],
            "Coiled_Spring_Tag": swing_opt["coiled_spring_tag"],
        })

    if not records:
        return pd.DataFrame(), {
            "live_date": live_date_str,
            "total_scanned": 0,
            "stage0_active": stage0_active,
            "stage0_skipped": stage0_skipped,
        }

    return pd.DataFrame(records), {
        "live_date": live_date_str,
        "total_scanned": len(records),
        "stage0_active": stage0_active,
        "stage0_skipped": stage0_skipped,
    }


# =====================================================================
# 4. 2-YEAR BACKTEST ENRICHMENT IN INDEX POINTS
# =====================================================================

def precompute_index_prior_day_maps(
    hist_2y_cache: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]]
) -> Dict[str, Any]:
    """Precomputes prior-day VP, Pivots & ATR once per unique Index."""
    return precompute_prior_day_maps_for_cache(hist_2y_cache)


def enrich_index_category_dataframe(
    df_cat: pd.DataFrame,
    category_num: int,
    hist_2y_cache: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
    benchmark_daily: Optional[pd.DataFrame] = None,
    precomputed_maps: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs the shared 730d Option 1 backtest enrichment on an Index category DataFrame,
    converting Target 1 / Target 2 columns into Index Points (no `₹`) and labeling
    Category 11 as `Daily RVOL Proxy (730d)`.
    """
    if df_cat is None or df_cat.empty:
        stats = BENCHMARK_STATS.get(f"cat{category_num}", BENCHMARK_STATS["cat3"]).copy()
        if category_num == 11:
            stats["lookback_label"] = "Daily RVOL Proxy (Fallback Baseline)"
        return df_cat, stats

    # Map Symbol (display name) -> Index_Key so shared enrich_category_dataframe_with_winrate
    # looks up history by key transparently without modifying fib_confluence_winrate.py.
    keyed_df = df_cat.copy()
    orig_symbols = keyed_df["Symbol"].tolist()
    if "Index_Key" in keyed_df.columns:
        keyed_df["Symbol"] = keyed_df["Index_Key"]

    enriched_df, stats = enrich_category_dataframe_with_winrate(
        keyed_df,
        category_num=category_num,
        hist_data_cache=hist_2y_cache,
        benchmark_daily=benchmark_daily,
        precomputed_maps=precomputed_maps,
    )

    enriched_df["Symbol"] = orig_symbols
    if "Target 1 (₹)" in enriched_df.columns:
        enriched_df = enriched_df.rename(columns={"Target 1 (₹)": "Target 1", "Target 2 (₹)": "Target 2"})

    if category_num == 11 and "lookback_label" in stats:
        stats["lookback_label"] = str(stats["lookback_label"]).replace("Price+Volume Proxy", "Daily RVOL Proxy")

    return enriched_df, stats


# =====================================================================
# 5. SECTOR TOP 3 HIGHEST-WEIGHTED STOCKS (OPTION A: LIVE FREE-FLOAT MCAP)
# =====================================================================

NIFTY_SECTOR_CONSTITUENT_URLS: Dict[str, str] = {
    "NIFTY_BANK": "https://www.niftyindices.com/IndexConstituent/ind_niftybanklist.csv",
    "NIFTY_PSUBANK": "https://www.niftyindices.com/IndexConstituent/ind_niftypsubanklist.csv",
    "NIFTY_FIN_SERVICE": "https://www.niftyindices.com/IndexConstituent/ind_niftyfinancelist.csv",
    "NIFTY_IT": "https://www.niftyindices.com/IndexConstituent/ind_niftyitlist.csv",
    "NIFTY_PHARMA": "https://www.niftyindices.com/IndexConstituent/ind_niftypharmalist.csv",
    "NIFTY_AUTO": "https://www.niftyindices.com/IndexConstituent/ind_niftyautolist.csv",
    "NIFTY_METAL": "https://www.niftyindices.com/IndexConstituent/ind_niftymetallist.csv",
    "NIFTY_REALTY": "https://www.niftyindices.com/IndexConstituent/ind_niftyrealtylist.csv",
    "NIFTY_ENERGY": "https://www.niftyindices.com/IndexConstituent/ind_niftyenergylist.csv",
    "NIFTY_FMCG": "https://www.niftyindices.com/IndexConstituent/ind_niftyfmcglist.csv",
    "NIFTY_INFRA": "https://www.niftyindices.com/IndexConstituent/ind_niftyinfralist.csv",
    "NIFTY_CONSUMPTION": "https://www.niftyindices.com/IndexConstituent/ind_niftyconsumptionlist.csv",
    "NIFTY_MNC": "https://www.niftyindices.com/IndexConstituent/ind_niftymnclist.csv",
    "NIFTY_MEDIA": "https://www.niftyindices.com/IndexConstituent/ind_niftymedialist.csv",
}


def _fallback_sector_constituents() -> Dict[str, List[str]]:
    """Builds fallback sector constituents from `STOCK_SECTOR_MAP`."""
    mapping: Dict[str, List[str]] = {k: [] for k in SECTOR_INDEX_CONFIG}
    for sym, sec in STOCK_SECTOR_MAP.items():
        if sec in mapping:
            mapping[sec].append(sym)
    return mapping


def fetch_sector_constituents_map(
    sector_keys: Optional[List[str]] = None,
    timeout: float = 6.0,
) -> Dict[str, List[str]]:
    """
    Fetches official NSE constituent stock lists from `niftyindices.com` for each
    Sectoral Index, falling back gracefully to `STOCK_SECTOR_MAP` if offline.
    """
    target_keys = sector_keys if sector_keys is not None else list(SECTOR_INDEX_CONFIG.keys())
    fallback_map = _fallback_sector_constituents()
    hdrs = {"User-Agent": "Mozilla/5.0"}

    def _download_one(sec_key: str) -> Tuple[str, List[str]]:
        url = NIFTY_SECTOR_CONSTITUENT_URLS.get(sec_key)
        if not url:
            return sec_key, fallback_map.get(sec_key, [])
        try:
            resp = requests.get(url, headers=hdrs, timeout=timeout)
            if resp.status_code == 200 and "Symbol" in resp.text:
                df_csv = pd.read_csv(io.StringIO(resp.text))
                if "Symbol" in df_csv.columns:
                    if "Series" in df_csv.columns:
                        df_csv = df_csv[df_csv["Series"].astype(str).str.upper() == "EQ"]
                    syms = [
                        str(s).strip().upper()
                        for s in df_csv["Symbol"].dropna().tolist()
                        if str(s).strip() and not str(s).strip().startswith("DUMMY")
                    ]
                    if syms:
                        return sec_key, list(dict.fromkeys(syms))
        except Exception:
            pass
        return sec_key, fallback_map.get(sec_key, [])

    results: Dict[str, List[str]] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(target_keys)))) as executor:
        for sec_key, syms in executor.map(_download_one, target_keys):
            results[sec_key] = syms
    return results


def fetch_stock_free_float_mcaps(
    symbols: List[str],
    max_workers: int = 12,
) -> Dict[str, Dict[str, Any]]:
    """
    Fetches live Free-Float Market Cap (`floatShares * currentPrice`, with fallback to
    `marketCap` / `fast_info.market_cap`) from Yahoo Finance for deduplicated symbols.
    """
    unique_syms = sorted(set(str(s).replace(".NS", "").strip().upper() for s in symbols if s))
    out: Dict[str, Dict[str, Any]] = {}
    if not unique_syms:
        return out

    def _fetch_one(sym: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        try:
            tk = yf.Ticker(f"{sym}.NS")
            info = tk.info or {}
            px = info.get("currentPrice") or info.get("regularMarketPrice")
            if not px:
                try:
                    px = getattr(tk.fast_info, "last_price", None)
                except Exception:
                    px = None
            total_mc = info.get("marketCap")
            if not total_mc:
                try:
                    total_mc = getattr(tk.fast_info, "market_cap", None)
                except Exception:
                    total_mc = None
            float_shares = info.get("floatShares")

            if float_shares and px and float(float_shares) > 0 and float(px) > 0:
                ff_mc = float(float_shares) * float(px)
                basis = "Free-Float MCap"
            elif total_mc and float(total_mc) > 0:
                ff_mc = float(total_mc)
                basis = "Total MCap (Fallback)"
            else:
                return sym, None

            return sym, {
                "float_mcap": ff_mc,
                "total_mcap": float(total_mc) if total_mc else ff_mc,
                "price": float(px) if px else np.nan,
                "weight_basis": basis,
            }
        except Exception:
            return sym, None

    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_syms))) as executor:
        for sym, rec in executor.map(_fetch_one, unique_syms):
            if rec is not None:
                out[sym] = rec
    return out


def compute_sector_top3_heavyweights(
    constituents_map: Dict[str, List[str]],
    mcap_map: Dict[str, Dict[str, Any]],
    top_n: int = 3,
) -> pd.DataFrame:
    """
    Ranks constituents inside each Sectoral Index by Free-Float Market Cap,
    computes estimated index share (`Est_Weight%`), and returns Top `top_n` per sector.
    """
    rows: List[Dict[str, Any]] = []
    for sec_key, sec_meta in SECTOR_INDEX_CONFIG.items():
        syms = constituents_map.get(sec_key, [])
        scored: List[Tuple[str, float, str]] = []
        for s in syms:
            m_rec = mcap_map.get(s)
            if m_rec and m_rec.get("float_mcap", 0.0) > 0:
                scored.append((s, float(m_rec["float_mcap"]), str(m_rec.get("weight_basis", "Free-Float MCap"))))

        total_sector_ff = sum(x[1] for x in scored)
        if total_sector_ff <= 0:
            continue

        scored.sort(key=lambda x: x[1], reverse=True)
        for rank_idx, (sym, ff_val, basis) in enumerate(scored[:top_n], start=1):
            est_w = round((ff_val / total_sector_ff) * 100.0, 2)
            rows.append({
                "Sector_Key": sec_key,
                "Sector_Name": sec_meta["name"],
                "Rank": rank_idx,
                "Symbol": sym,
                "Est_Weight%": est_w,
                "Float_MCap_Cr": round(ff_val / 1e7, 0),
                "Weight_Basis": basis,
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _summarize_stock_fib_status(row: pd.Series) -> Tuple[int, str, str]:
    """
    Inspects Screener V2 flags on a heavyweight stock and returns:
      `(primary_cat_num_for_backtest, active_fib_status, category_tag)`.
    """
    checks = [
        (5, bool(row.get("Is_Golden_Pivot_Bullish", False) or row.get("Is_Golden_Pivot_Bearish", False)), "⭐ Golden Pivot"),
        (3, bool(row.get("Vol_Fib_Confluence_Flag", False)), "📊 POC + Golden Pocket"),
        (1, bool(row.get("Is_Cluster_Active", False)), "🎯 MTF Fib Cluster"),
        (2, bool(row.get("Is_Ext_Breakout", False)), "🚀 Fib Ext Breakout"),
        (4, bool(row.get("Is_Fib_Rejection", False)), "🕯️ Fib Rejection"),
        (6, bool(row.get("Is_Camarilla_Trap_Bull", False) or row.get("Is_Camarilla_Trap_Bear", False)), "⚡ Camarilla Trap"),
        (8, bool(row.get("Is_Macro_Anchor_Bull", False) or row.get("Is_Macro_Anchor_Bear", False)), "⚓ Macro Anchor"),
        (9, bool(row.get("Weekly_CPR_Squeeze_Active", False)), "📐 Weekly CPR Squeeze"),
        (10, bool(row.get("Is_Inside_Week_GP_Bull", False) or row.get("Is_Inside_Week_GP_Bear", False)), "📦 Inside Week + GP"),
        (7, bool(row.get("Is_Prem_Disc_Oversold", False) or row.get("Is_Prem_Disc_Overbought", False)), "🌊 Prem/Disc Extreme"),
        (11, bool(row.get("Is_Long_Buildup_2D", False) or row.get("Is_Short_Buildup_2D", False)), "📈 2D OI Buildup"),
        (13, bool(row.get("Is_Coiled_Spring", False)), "🌀 Coiled Spring"),
        (12, bool(row.get("Is_RS_Outperforming", False)), "🦁 RS Alpha Leader"),
    ]
    active_tags = [lbl for _, flag, lbl in checks if flag]
    primary_cat = next((c_num for c_num, flag, _ in checks if flag), 2)

    if active_tags:
        return primary_cat, " | ".join(active_tags[:3]), f"Cat #{primary_cat}"

    sw_type = str(row.get("Swing_Type_1H", "Neutral"))
    f618 = row.get("Fib_0618_1H", np.nan)
    if pd.notna(f618) and float(f618) > 0:
        return 2, f"📐 {sw_type} Swing (0.618: ₹{float(f618):,.2f})", "1H Option 1 Swing (Cat #2)"
    return 2, "⚪ Monitoring", "1H Option 1 Swing (Cat #2)"


def enrich_top3_heavyweights_with_fib_and_winrate(
    top3_df: pd.DataFrame,
    timeframe: str = "5m",
    benchmark_name: str = "NIFTY_TOTAL_MARKET",
    df_benchmark: Optional[pd.DataFrame] = None,
    raw_v2_df: Optional[pd.DataFrame] = None,
    hist_2y_cache: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
    precomputed_maps: Optional[Dict[str, Any]] = None,
    stage0_primary_regime: str = "Off",
    stage0_strict_align: bool = True,
    stage0_require_slope: bool = True,
    stage0_slope_threshold_pct: float = 0.25,
    stage0_bypass_early_dist: bool = False,
) -> pd.DataFrame:
    """
    Enriches the Sector Top 3 Heavyweights table with live `LTP`, `Chg %`,
    `Fib Status`, and 2-Year (730d) Option 1 `Target 1 (₹)`, `Target 2 (₹)`,
    `Target 1 Hit Rate %`, `Target 2 Hit Rate %`, `Avg R:R (T1 & T2)`, and `Historical Setups`.
    """
    if top3_df is None or top3_df.empty:
        return pd.DataFrame()

    unique_syms = sorted(set(top3_df["Symbol"].astype(str).tolist()))

    if raw_v2_df is None:
        try:
            raw_v2_df, _ = fetch_universe_data_v2(
                unique_syms,
                timeframe=timeframe,
                df_benchmark=df_benchmark,
                benchmark_name=benchmark_name,
            )
        except Exception:
            raw_v2_df = pd.DataFrame()

    if hist_2y_cache is None:
        try:
            hist_2y_cache = fetch_2y_data_for_symbols(unique_syms)
        except Exception:
            hist_2y_cache = {}

    if precomputed_maps is None and hist_2y_cache:
        precomputed_maps = precompute_prior_day_maps_for_cache(hist_2y_cache)
    p_maps = precomputed_maps if precomputed_maps is not None else {}

    v2_lookup: Dict[str, pd.Series] = {}
    if raw_v2_df is not None and not raw_v2_df.empty and "Symbol" in raw_v2_df.columns:
        for _, r in raw_v2_df.iterrows():
            v2_lookup[str(r["Symbol"]).strip().upper()] = r

    sector_gates = dual_30w_sma_gatekeeper_engine.get_or_compute_sector_30w_gates(
        require_slope=stage0_require_slope,
        slope_threshold_pct=stage0_slope_threshold_pct,
    ) if dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_primary_regime) != "OFF" else {}
    s0_active_t3 = dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_primary_regime) != "OFF"

    # Compute per-unique-stock metrics once so overlapping heavyweights reuse cached stats
    stock_metrics: Dict[str, Dict[str, Any]] = {}
    for sym in unique_syms:
        row_v2 = v2_lookup.get(sym)
        df_1h, df_d = hist_2y_cache.get(sym, (None, None))

        if row_v2 is not None:
            p_cat, fib_status, cat_tag = _summarize_stock_fib_status(row_v2)
            ltp_val = float(row_v2.get("LTP", np.nan))
            chg_val = float(row_v2.get("Chg%", np.nan))
            t1_px, t2_px = compute_live_targets_option1(row_v2, p_cat, df_d=df_d)
        else:
            p_cat, fib_status, cat_tag = 2, "⚪ Pending Intraday Feed", "Option 1 Swing (Cat #2)"
            ltp_val = float(df_d["Close"].iloc[-1]) if (df_d is not None and not df_d.empty) else np.nan
            chg_val = (
                round((float(df_d["Close"].iloc[-1]) / float(df_d["Close"].iloc[-2]) - 1.0) * 100.0, 2)
                if (df_d is not None and len(df_d) >= 2 and float(df_d["Close"].iloc[-2]) > 0)
                else np.nan
            )
            t1_px, t2_px = np.nan, np.nan

        wr_stats = compute_category_winrate_dispatch(
            category_num=p_cat,
            df_1h=df_1h,
            df_d=df_d,
            benchmark_daily=df_benchmark,
            _cached_maps=p_maps.get(sym),
        )

        s0_gate = dual_30w_sma_gatekeeper_engine.check_stage0_stock_gate(
            symbol=sym,
            df_daily=df_d,
            sector_gates=sector_gates,
            primary_regime=stage0_primary_regime if s0_active_t3 else "Bullish > 30W SMA",
            strict_sector_stock_align=stage0_strict_align,
            require_slope=stage0_require_slope,
            slope_threshold_pct=stage0_slope_threshold_pct,
            bypass_30w_early_dist=stage0_bypass_early_dist,
            live_ltp=ltp_val,
        )

        stock_metrics[sym] = {
            "LTP": ltp_val,
            "Chg%": chg_val,
            "Stage0_Passed": bool(s0_gate["passed"]) if s0_active_t3 else True,
            "Aligned_Regime": s0_gate["aligned_regime"],
            "Stock_30W_SMA": s0_gate["stock_30w_sma"],
            "Stock_30W_Dist%": s0_gate["stock_30w_dist_pct"],
            "Stock_30W_Slope%": s0_gate["stock_30w_slope_pct"],
            "Extended_Flag": s0_gate["extended_flag"],
            "Fib_Status": fib_status,
            "Primary_Setup": cat_tag,
            "Target 1 Hit Rate %": f"{wr_stats['t1_win_rate_pct']:.1f}%",
            "Target 2 Hit Rate %": f"{wr_stats['t2_win_rate_pct']:.1f}%",
            "Avg R:R (T1 & T2)": f"{wr_stats['avg_rr_t1']:.2f}x / {wr_stats['avg_rr_t2']:.2f}x",
            "Historical Setups": int(wr_stats["sample_size"]),
            "Target 1 (₹)": t1_px,
            "Target 2 (₹)": t2_px,
        }

    out = top3_df.copy()
    for col_name in [
        "LTP", "Chg%", "Stage0_Passed", "Aligned_Regime", "Stock_30W_SMA", "Stock_30W_Dist%", "Stock_30W_Slope%", "Extended_Flag",
        "Fib_Status", "Primary_Setup",
        "Target 1 Hit Rate %", "Target 2 Hit Rate %", "Avg R:R (T1 & T2)",
        "Historical Setups", "Target 1 (₹)", "Target 2 (₹)"
    ]:
        out[col_name] = [stock_metrics[str(s).strip().upper()][col_name] for s in out["Symbol"]]

    if s0_active_t3 and "Stage0_Passed" in out.columns:
        out = out[out["Stage0_Passed"] == True].reset_index(drop=True)

    return out
