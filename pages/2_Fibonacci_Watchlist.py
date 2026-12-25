"""
Multi-Page Screener Module: Category Watchlist (13 Setups)
File: pages/2_Category_Watchlist.py

Displays a dedicated screen showcasing the list of stocks qualified across all
thirteen institutional setup categories:
  Part I: Advanced Fibonacci Setups (Points 1 - 4)
    1. MTF Fibonacci Clusters (1H & 15m)
    2. Fibonacci Extension Breakouts & Downside Breakdowns (1.272 & 1.618 Targets)
    3. Volume Profile + Golden Pocket Confluence (POC & HVNs)
    4. Fibonacci 15m Rejection Wick Scanner (>= 60% Wick)
  Part II: High Beta F&O Confluences (Points 5 - 10)
    5. The 'Golden Pivot' Confluence (Fib + S1/S2/R1/R2 + Value Area)
    6. High Beta Camarilla Reversal Trap (L3/H3 Trap)
    7. Institutional Premium/Discount Oscillator (Extreme ATR Distance)
    8. The Macro Anchor (Monthly MPOC + Weekly Fib)
    9. Weekly CPR Squeeze & Fib Expansion (+1.272/+1.618 or -0.272/-0.618)
    10. Inside Week + Golden Pocket Compression (Close ≈ 0.618 & POC in 30%)
  Part III: High-Conviction Swing Trade Optimizations (Points 11 - 13)
    11. 2-Day Rolling Derivatives OI Buildup (>= 5% Threshold)
    12. 14-Day Relative Strength Leaders (RS Alpha Outperforming vs Index)
    13. Coiled Spring Volatility Compression (NR7 Range Contraction + 120D BB Squeeze)

This page runs completely independently and leaves existing screener pages (app.py and pages/1_Screener_V2.py) untouched.
"""

import datetime
import importlib
from zoneinfo import ZoneInfo
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import streamlit as st

from fo_stocks import TOP_30_LIQUID, NIFTY_50, BANK_NIFTY, get_fo_universe
import screener_v2_engine
import swing_optimization_filters
import fib_confluence_winrate

importlib.reload(screener_v2_engine)
importlib.reload(swing_optimization_filters)
importlib.reload(fib_confluence_winrate)

from screener_v2_engine import (
    fetch_universe_data_v2,
    fetch_daily_1y_data_v2,
    fetch_intraday_data_v2
)
from fib_confluence_winrate import (
    fetch_2y_data_for_symbols,
    precompute_prior_day_maps_for_cache,
    enrich_category_dataframe_with_winrate,
    BENCHMARK_STATS
)
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme
import dual_30w_sma_gatekeeper_engine
importlib.reload(dual_30w_sma_gatekeeper_engine)

# ----------------- Streamlit Page Configuration -----------------
st.set_page_config(
    page_title="Fibonacci Watchlist (13 Setups) | F&O Screener",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_pwa_headers()

# ----------------- Custom Styling -----------------
st.markdown("""
<style>
    .reportview-container {
        background-color: #0E1117;
    }
    .metric-card {
        background: linear-gradient(135deg, #1A1F2C 0%, #11141E 100%);
        border: 1px solid #2D3748;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        margin-bottom: 10px;
    }
    .metric-lbl {
        font-size: 0.72rem;
        color: #9E9E9E;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .metric-val {
        font-size: 1.45rem;
        font-weight: 800;
        margin-top: 3px;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
    }
    .category-header-card {
        background: linear-gradient(90deg, #161B26 0%, #1C2433 100%);
        border-left: 5px solid #3B82F6;
        border-top: 1px solid #2A3447;
        border-right: 1px solid #2A3447;
        border-bottom: 1px solid #2A3447;
        border-radius: 8px;
        padding: 12px 18px;
        margin-top: 14px;
        margin-bottom: 8px;
    }
    .category-badge-active {
        background-color: rgba(16, 185, 129, 0.18);
        color: #10B981;
        border: 1px solid #10B981;
        padding: 3px 10px;
        border-radius: 14px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .category-badge-empty {
        background-color: rgba(148, 163, 184, 0.12);
        color: #94A3B8;
        border: 1px solid #475569;
        padding: 3px 10px;
        border-radius: 14px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    /* ========================================================================= */
    /* ENHANCED TABLE SCROLLBARS: BOTH HORIZONTAL & VERTICAL VISIBLE ON HOVER   */
    /* ========================================================================= */
    .stDataFrame,
    [data-testid="stDataFrame"],
    [data-testid="stDataFrameResizable"],
    .stDataFrameGlideDataEditor {
        border-radius: 8px;
        overflow: visible !important;
    }

    /* WebKit / Blink (Chrome, Edge, Safari) */
    ::-webkit-scrollbar {
        -webkit-appearance: none !important;
        width: 11px !important;
        height: 11px !important;
        display: block !important;
    }
    ::-webkit-scrollbar-track {
        background: #0F172A !important;
        border-radius: 5px !important;
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(59, 130, 246, 0.5) !important;
        border-radius: 5px !important;
        border: 1px solid rgba(15, 23, 42, 0.8) !important;
        min-width: 25px !important;
        min-height: 25px !important;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #60A5FA !important;
        box-shadow: 0 0 10px rgba(96, 165, 250, 0.9) !important;
    }
    ::-webkit-scrollbar-corner {
        background: #0F172A !important;
    }

    /* High-contrast vibrant scrollbars inside all Streamlit tables */
    [data-testid="stDataFrame"] ::-webkit-scrollbar,
    .stDataFrame ::-webkit-scrollbar,
    .dvn-scroller::-webkit-scrollbar {
        -webkit-appearance: none !important;
        width: 11px !important;
        height: 11px !important;
        display: block !important;
    }
    [data-testid="stDataFrame"] ::-webkit-scrollbar-track,
    .stDataFrame ::-webkit-scrollbar-track,
    .dvn-scroller::-webkit-scrollbar-track {
        background: #0B1120 !important;
        border-radius: 5px !important;
    }
    [data-testid="stDataFrame"] ::-webkit-scrollbar-thumb,
    .stDataFrame ::-webkit-scrollbar-thumb,
    .dvn-scroller::-webkit-scrollbar-thumb {
        background: #3B82F6 !important;
        border-radius: 5px !important;
        border: 1.5px solid #0F172A !important;
    }
    [data-testid="stDataFrame"] ::-webkit-scrollbar-thumb:hover,
    .stDataFrame ::-webkit-scrollbar-thumb:hover,
    .dvn-scroller::-webkit-scrollbar-thumb:hover {
        background: #93C5FD !important;
        box-shadow: 0 0 12px rgba(147, 197, 253, 0.95) !important;
    }

    /* Firefox standard */
    * {
        scrollbar-color: #3B82F6 #0F172A !important;
        scrollbar-width: thin !important;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# SIDEBAR CONTROLS & DATA INGESTION
# =====================================================================
st.sidebar.title("📐 Fibonacci Watchlist")
st.sidebar.caption("Page 3: Institutional Fibonacci, Confluence & Swing Setup Watchlists")

# Navigation links to other pages
with st.sidebar.expander("🧭 Quick Page Navigation", expanded=False):
    st.markdown("""
    * 🏛️ **[Classic Screener V1](/)**
    * ⚙️ **[Screener V2.0](/Screener_V2)**
    * 📐 **[Fibonacci Watchlist (Current)](/Fibonacci_Watchlist)**
    * 🔮 **[Money Zone Watchlist](/Money_Zone_Watchlist)**
    * 🏛️ **[Sector Relative Strength](/Sector_Relative_Strength)**
    * 🎯 **[Monthly Pivot Watchlist](/Monthly_Pivot_Watchlist)**
    * 📈 **[Index Command Center](/Index_Tracker)**
    * 🧭 **[Index Fib Watchlist](/Index_Fibonacci_Watchlist)**
    """)

# Stock Universe Presets
st.sidebar.subheader("📋 Stock Universe")
universe_choice = st.sidebar.selectbox(
    "Select Universe Preset",
    ["Top 30 Liquid F&O", "Nifty 50", "Bank Nifty", "Full F&O Universe (180+)", "Custom Selection"],
    index=0,
    help="Select the pool of F&O contracts to scan across all 13 categories."
)

all_fo = get_fo_universe()
if universe_choice == "Top 30 Liquid F&O":
    selected_symbols = TOP_30_LIQUID
elif universe_choice == "Nifty 50":
    selected_symbols = NIFTY_50
elif universe_choice == "Bank Nifty":
    selected_symbols = BANK_NIFTY
elif universe_choice == "Full F&O Universe (180+)":
    selected_symbols = all_fo
else:
    selected_symbols = st.sidebar.multiselect(
        "Choose Stocks",
        options=all_fo,
        default=TOP_30_LIQUID[:10]
    )

# Intraday Timeframe
timeframe = st.sidebar.selectbox(
    "Intraday Timeframe",
    ["5m", "15m", "1h"],
    index=0,
    help="Underlying candle timeframe used for intraday swing and VWAP computations."
)

stage0_cfg_fib = dual_30w_sma_gatekeeper_engine.render_stage0_sidebar_controls(key_prefix="fib_stage0")
p2_fast_live_only = st.sidebar.toggle(
    "⚡ Fast Live Mode (Skip 730d Backtest)",
    value=False,
    key="p2_fast_live_only",
    help="Instant progressive load: skips 2-year 1H Option 1 backtest download when you only need live Fib watchlists.",
)

# Benchmark Index for Relative Strength
benchmark_choice = st.sidebar.selectbox(
    "Benchmark Index (RS Alpha)",
    [
        "Nifty Total Market (Broad 750 / 500)",
        "Nifty 50 (^NSEI)",
        "Bank Nifty (^NSEBANK)"
    ],
    index=0,
    help="Benchmark index for 14-day Relative Strength Alpha (Ret_Stock - Ret_Index)."
)
bench_map = {
    "Nifty Total Market (Broad 750 / 500)": "NIFTY_TOTAL_MARKET",
    "Nifty 50 (^NSEI)": "NIFTY50",
    "Bank Nifty (^NSEBANK)": "BANKNIFTY"
}
bench_key = bench_map[benchmark_choice]

# Cached Data Ingestion (Shared with Screener V2 for zero-latency instant loading)
@st.cache_data(ttl=7200, show_spinner=False)
def get_daily_1y_data_cached(syms):
    return fetch_daily_1y_data_v2(syms)

@st.cache_data(ttl=120, show_spinner=False)
def get_intraday_data_cached(syms, tf):
    return fetch_intraday_data_v2(syms, timeframe=tf)

@st.cache_data(ttl=7200, show_spinner=False)
def get_benchmark_data_cached(b_key):
    return swing_optimization_filters.fetch_benchmark_daily_data(b_key)

@st.cache_data(ttl=7200, show_spinner=False)
def get_benchmark_3y_data_cached(b_key):
    return swing_optimization_filters.fetch_benchmark_daily_data(b_key, period="3y")

@st.cache_data(ttl=3600, show_spinner=False)
def get_2y_hist_for_winrate_cached(syms_tuple):
    return fetch_2y_data_for_symbols(list(syms_tuple))

@st.cache_data(ttl=120, show_spinner=False)
def get_v2_data(syms, tf, b_key, s0_regime="Bullish > 30W SMA", s0_strict=True, s0_slope=True, s0_slope_thr=0.25, s0_bypass=False):
    d_1y = get_daily_1y_data_cached(syms)
    d_intra = get_intraday_data_cached(syms, tf)
    d_bench = get_benchmark_data_cached(b_key)
    s0_gates = dual_30w_sma_gatekeeper_engine.get_or_compute_sector_30w_gates(
        require_slope=s0_slope,
        slope_threshold_pct=s0_slope_thr,
    ) if dual_30w_sma_gatekeeper_engine._normalize_primary_regime(s0_regime) != "OFF" else {}
    return fetch_universe_data_v2(
        syms,
        timeframe=tf,
        df_1y=d_1y,
        df_intraday=d_intra,
        df_benchmark=d_bench,
        benchmark_name=b_key,
        stage0_primary_regime=s0_regime,
        stage0_strict_align=s0_strict,
        stage0_require_slope=s0_slope,
        stage0_slope_threshold_pct=s0_slope_thr,
        stage0_bypass_early_dist=s0_bypass,
        stage0_sector_gates=s0_gates,
    )

# Refresh Buttons
c_ref1, c_ref2 = st.sidebar.columns([3, 1])
with c_ref1:
    if st.button("🔄 Refresh Data", width="stretch"):
        get_intraday_data_cached.clear()
        get_v2_data.clear()
        get_2y_hist_for_winrate_cached.clear()
with c_ref2:
    if st.button("⚡ Reset", help="Clear all market caches"):
        st.cache_data.clear()

# ----------------- Data Loading -----------------
ui_theme.render_top_anchor("p2-top-anchor")
_p2_skel = st.empty()
with _p2_skel.container():
    ui_theme.render_skeleton_cards(
        count=6,
        cols=3,
        height_px=84,
        caption=f"Loading market data for {len(selected_symbols)} F&O symbols (Stage 0 30W Gate + 13 Categories)...",
    )
raw_df, base_meta = get_v2_data(
    selected_symbols,
    timeframe,
    bench_key,
    s0_regime=stage0_cfg_fib["primary_regime"],
    s0_strict=stage0_cfg_fib["strict_align"],
    s0_slope=stage0_cfg_fib["require_slope"],
    s0_slope_thr=stage0_cfg_fib["slope_threshold_pct"],
    s0_bypass=stage0_cfg_fib["bypass_early_dist"],
)
_p2_skel.empty()

if raw_df.empty:
    if base_meta.get("stage0_active") and (base_meta.get("stage0_skipped_0a", 0) + base_meta.get("stage0_skipped_0b", 0)) > 0:
        st.warning(
            f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_fib['primary_regime']}):** "
            f"Filtered out all **{len(selected_symbols)}** symbols before Fibonacci scans. "
            "Switch **Primary Regime (30W SMA)** to `Off (Show All Stocks)` in the sidebar to view unfiltered stocks."
        )
    else:
        st.warning("⚠️ No data was returned. Please verify internet connectivity or symbol list.")
    st.stop()

if base_meta.get("stage0_active"):
    st.info(
        f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_fib['primary_regime']}):** "
        f"**{len(raw_df)}** stocks passed 30W alignment "
        f"(Sector skips: `{base_meta.get('stage0_skipped_0a', 0)}`, Stock skips: `{base_meta.get('stage0_skipped_0b', 0)}`)."
    )


# =====================================================================
# FILTERING ENGINE: BUILD ALL 13 CATEGORY DATAFRAMES + 730d BACKTEST
# =====================================================================
categories_data: Dict[int, Dict[str, Any]] = {}

_p2_dir_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_cfg_fib["primary_regime"])
raw_df = dual_30w_sma_gatekeeper_engine.suppress_opposite_direction_columns(
    raw_df,
    stage0_cfg_fib["primary_regime"],
    bypass_stage3_early_dist=stage0_cfg_fib["bypass_early_dist"],
)

# Pre-filter all 13 categories so we fetch 730d 1H + 3Y 1D data ONCE across unique qualifying symbols
raw_masks = {
    1: raw_df.get("Is_Cluster_Active", False) == True,
    2: raw_df.get("Is_Ext_Breakout", False) == True,
    3: raw_df.get("Vol_Fib_Confluence_Flag", False) == True,
    4: raw_df.get("Is_Fib_Rejection", False) == True,
    5: (raw_df.get("Is_Golden_Pivot_Bullish", False) == True) | (raw_df.get("Is_Golden_Pivot_Bearish", False) == True),
    6: (raw_df.get("Is_Camarilla_Trap_Bull", False) == True) | (raw_df.get("Is_Camarilla_Trap_Bear", False) == True),
    7: (raw_df.get("Is_Prem_Disc_Oversold", False) == True) | (raw_df.get("Is_Prem_Disc_Overbought", False) == True),
    8: (raw_df.get("Is_Macro_Anchor_Bull", False) == True) | (raw_df.get("Is_Macro_Anchor_Bear", False) == True),
    9: raw_df.get("Weekly_CPR_Squeeze_Active", False) == True,
    10: (raw_df.get("Is_Inside_Week_GP_Bull", False) == True) | (raw_df.get("Is_Inside_Week_GP_Bear", False) == True),
    11: (raw_df.get("Is_Long_Buildup_2D", False) == True) | (raw_df.get("Is_Short_Buildup_2D", False) == True),
    12: (raw_df.get("Is_RS_Outperforming", False) == True) if _p2_dir_bias != "BEAR" else pd.Series(False, index=raw_df.index),
    13: raw_df.get("Is_Coiled_Spring", False) == True,
}

raw_cat_dfs: Dict[int, pd.DataFrame] = {}
all_qual_syms_set = set()
for c_num, c_mask in raw_masks.items():
    sub = raw_df[c_mask].copy()
    if c_num == 12 and "RS_Alpha%" in sub.columns:
        sub = sub.sort_values(by="RS_Alpha%", ascending=False).reset_index(drop=True)
    else:
        sub = sub.sort_values(by="Symbol").reset_index(drop=True)
    raw_cat_dfs[c_num] = sub
    if not sub.empty:
        all_qual_syms_set.update(sub["Symbol"].tolist())

qual_syms_all = tuple(sorted(all_qual_syms_set))
if qual_syms_all and not p2_fast_live_only:
    _p2_bt_skel = st.empty()
    with _p2_bt_skel.container():
        ui_theme.render_skeleton_cards(
            count=4,
            cols=2,
            height_px=76,
            caption=f"Running 2-Year (730d 1H + Daily) Option 1 backtest across {len(qual_syms_all)} unique qualified F&O stocks...",
        )
    hist_2y_cache = get_2y_hist_for_winrate_cached(qual_syms_all)
    precomputed_maps = precompute_prior_day_maps_for_cache(hist_2y_cache)
    bench_3y_df = get_benchmark_3y_data_cached(bench_key)
    _p2_bt_skel.empty()
else:
    hist_2y_cache = {}
    precomputed_maps = {}
    bench_3y_df = pd.DataFrame()
    if p2_fast_live_only and qual_syms_all:
        st.caption("⚡ **Fast Live Mode Active:** 730d 1H Backtest skipped for instant load (benchmark fallback shown).")

_COMMON_WINRATE_COLS = [
    "Target 1 Hit Rate %", "Target 2 Hit Rate %", "Avg R:R (T1 & T2)",
    "Historical Setups", "Target 1 (₹)", "Target 2 (₹)"
]
_COMMON_WINRATE_FMT = {
    "Target 1 (₹)": "₹{:.2f}",
    "Target 2 (₹)": "₹{:.2f}",
}

def _enrich(cat_idx: int):
    return enrich_category_dataframe_with_winrate(
        raw_cat_dfs[cat_idx],
        category_num=cat_idx,
        hist_data_cache=hist_2y_cache,
        benchmark_daily=bench_3y_df,
        precomputed_maps=precomputed_maps,
    )

# 1. MTF Fibonacci Cluster (1H & 15m -> Choice A 730d 1H Proxy)
df_cat1, cat1_stats = _enrich(1)
categories_data[1] = {
    "num": 1,
    "icon": "🎯",
    "name": "MTF Fibonacci Cluster (1H & 15m Confluence)",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Institutional support/resistance zones where Macro (1H) and Micro (15m) Fibonacci retracements align within ±0.5%. Option 1 Rule: LTP >= Cluster Price -> Bullish 1.272/1.618 targets; LTP < Cluster Price -> Bearish targets. Backtested via 1H Proxy across 730d.",
    "df": df_cat1,
    "winrate_stats": cat1_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", "Cluster Bias", *_COMMON_WINRATE_COLS,
        "Cluster_Level_Price", "Cluster_Labels", "Swing_Type_1H", "Spot_Close", "Fut_Close", "Spot_Range_Pos"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT, "Cluster_Level_Price": "₹{:.2f}",
        "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}", "Spot_Range_Pos": "{:.2f}"
    }
}

# 2. Fibonacci Extension Breakouts & Downside Breakdowns (1.272 & 1.618)
df_cat2, cat2_stats = _enrich(2)
categories_data[2] = {
    "num": 2,
    "icon": "🚀",
    "name": "Fibonacci Extension Breakouts & Breakdowns (1.272 & 1.618 Targets)",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Projects 1st (1.272) and 2nd (1.618) profit-booking targets for both upside Blue Sky breakouts (> 1.0) and downside breakdown trends (< 0.0) with volume confirmation.",
    "df": df_cat2,
    "winrate_stats": cat2_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Swing_Type_1H", "Fib_0618_1H", "Dist_To_Ext_1%", "Ext_Setup_Tag", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT, "Fib_0618_1H": "₹{:.2f}",
        "Dist_To_Ext_1%": "{:+.2f}%", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 3. Volume Profile + Golden Pocket Confluence
df_cat3, cat3_stats = _enrich(3)
categories_data[3] = {
    "num": 3,
    "icon": "📊",
    "name": "Volume Profile + Golden Pocket Confluence",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Flags 0.618 Golden Pocket alignment with Volume Profile Point of Control (POC) or Top 3 High Volume Nodes (HVNs) within ±0.5%. Includes live 2-Year (730d) Target 1 (1.272) & Target 2 (1.618) backtest win rates.",
    "df": df_cat3,
    "winrate_stats": cat3_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Fib_0618_1H", "Confluence_Node_Type", "Confluence_Node_Price", "PD_POC", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Fib_0618_1H": "₹{:.2f}", "Confluence_Node_Price": "₹{:.2f}",
        "PD_POC": "₹{:.2f}", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 4. Fibonacci 15m Rejection Wick Scanner (>= 60% -> Choice A 730d 1H Proxy)
df_cat4, cat4_stats = _enrich(4)
categories_data[4] = {
    "num": 4,
    "icon": "🕯️",
    "name": "Fibonacci Rejection (15m Wick Scanner >= 60%)",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Candlestick anatomy detecting institutional absorption at 0.500 or 0.618 with rejection wick >= 60% of candle range. Backtested via 1H Proxy across 730d.",
    "df": df_cat4,
    "winrate_stats": cat4_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Rejection_Tag", "Rejection_Level", "Rejection_Wick%", "Spot_Close", "Fut_Close", "Spot_Range_Pos"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Rejection_Level": "₹{:.2f}", "Rejection_Wick%": "{:.1f}%",
        "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}", "Spot_Range_Pos": "{:.2f}"
    }
}

# 5. Golden Pivot Confluence (Fib + S1/S2/R1/R2 + Value Area)
df_cat5, cat5_stats = _enrich(5)
categories_data[5] = {
    "num": 5,
    "icon": "⭐",
    "name": "The 'Golden Pivot' Confluence (Fib + Pivots + Value Area)",
    "group": "Part II: High Beta Confluences",
    "desc": "Breakout & reversal confluence where 1H Fib aligns within ±0.5% of Daily Support/Resistance Pivots AND Previous Day Value Area (VAL/VAH/POC). Crossing above Resistance GP flips Bullish; breaking below Support GP flips Bearish. Includes live 2-Year (730d) Target 1 (1.272) & Target 2 (1.618) backtest win rates.",
    "df": df_cat5,
    "winrate_stats": cat5_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Golden_Pivot_Zone", "Golden_Pivot_Tag", "Is_Golden_Pivot_Bullish", "Is_Golden_Pivot_Bearish", "PD_VAL", "PD_VAH", "Spot_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Golden_Pivot_Zone": "₹{:.2f}", "PD_VAL": "₹{:.2f}", "PD_VAH": "₹{:.2f}", "Spot_Close": "₹{:.2f}"
    }
}

# 6. High Beta Camarilla Reversal Trap (L3/H3 Trap -> Choice A 730d 1H Proxy)
df_cat6, cat6_stats = _enrich(6)
categories_data[6] = {
    "num": 6,
    "icon": "⚡",
    "name": "High Beta Camarilla Reversal Trap (L3/H3 Trap)",
    "group": "Part II: High Beta Confluences",
    "desc": "Captures institutional stop hunts: candle breaches Camarilla L3/H3 overlapping with 1H Fib 0.618 / 1.272, then closes back inside the Money Zone. Backtested via 1H Proxy across 730d.",
    "df": df_cat6,
    "winrate_stats": cat6_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Camarilla_Trap_Tag", "Camarilla_Trap_Level", "Is_Camarilla_Trap_Bull", "Is_Camarilla_Trap_Bear", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Camarilla_Trap_Level": "₹{:.2f}", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 7. Institutional Premium/Discount Oscillator (Extreme ATR overextension)
df_cat7, cat7_stats = _enrich(7)
categories_data[7] = {
    "num": 7,
    "icon": "🌊",
    "name": "Institutional Premium/Discount Oscillator (Extreme)",
    "group": "Part II: High Beta Confluences",
    "desc": "Detects 'rubber band' overextensions where price distance from Daily POC exceeds 2x ATR14 combined with S3/R3 and Fib -0.618 / 1.618 extensions.",
    "df": df_cat7,
    "winrate_stats": cat7_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Prem_Disc_Status", "Dist_From_POC_ATR", "PD_POC", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Dist_From_POC_ATR": "{:.2f}x", "PD_POC": "₹{:.2f}", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 8. The Macro Anchor (Monthly MPOC + Weekly Fib)
df_cat8, cat8_stats = _enrich(8)
categories_data[8] = {
    "num": 8,
    "icon": "⚓",
    "name": "The Macro Anchor (Monthly MPOC + Weekly Fib)",
    "group": "Part II: High Beta Confluences",
    "desc": "Designed for 3-15 day swing holds: deep structural pullbacks into heavy institutional liquidity established at Previous Month POC (MPOC) and Weekly Fib 0.618.",
    "df": df_cat8,
    "winrate_stats": cat8_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Macro_Anchor_Tag", "Macro_Anchor_Zone", "Is_Macro_Anchor_Bull", "Is_Macro_Anchor_Bear", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Macro_Anchor_Zone": "₹{:.2f}", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 9. Weekly CPR Squeeze & Fib Expansion
df_cat9, cat9_stats = _enrich(9)
categories_data[9] = {
    "num": 9,
    "icon": "📐",
    "name": "Weekly CPR Squeeze & Fib Expansion",
    "group": "Part II: High Beta Confluences",
    "desc": "Extreme weekly volatility compression (Weekly CPR < 0.5% width) projecting targets +1.272 / +1.618 on upside breakout, or -0.272 / -0.618 on downside breakdown.",
    "df": df_cat9,
    "winrate_stats": cat9_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Fib_0618_1H", "Weekly_CPR_Width%", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Fib_0618_1H": "₹{:.2f}", "Weekly_CPR_Width%": "{:.3f}%",
        "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 10. Inside Week + Golden Pocket Compression
df_cat10, cat10_stats = _enrich(10)
categories_data[10] = {
    "num": 10,
    "icon": "📦",
    "name": "Inside Week + Golden Pocket Compression",
    "group": "Part II: High Beta Confluences",
    "desc": "Geometric pause setup: Inside Week candle with Close within ±1% of Macro 0.618 Fib, and Weekly POC in the bottom 30% (Accumulation) or top 30% (Distribution).",
    "df": df_cat10,
    "winrate_stats": cat10_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Inside_Week_GP_Status", "Is_Inside_Week_GP_Bull", "Is_Inside_Week_GP_Bear", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT, "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 11. 2-Day Rolling Derivatives OI Buildup (>= 5% -> Price+Volume Proxy 730d)
df_cat11, cat11_stats = _enrich(11)
categories_data[11] = {
    "num": 11,
    "icon": "📈",
    "name": "2-Day Rolling Derivatives OI Buildup (>= 5%)",
    "group": "Part III: Swing Trade Optimizations",
    "desc": "Filters for genuine institutional commitments where Open Interest expanded by >= 5.0% over a 2-day rolling window with price confirmation. Backtested via Price+Volume Proxy (730d).",
    "df": df_cat11,
    "winrate_stats": cat11_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "OI_2D_Change%", "OI_Buildup_2D", "OI_Change%", "PCR", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "OI_2D_Change%": "{:+.2f}%", "OI_Change%": "{:+.2f}%",
        "PCR": "{:.2f}", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 12. 14-Day Relative Strength Leaders (RS Alpha Outperforming vs Index)
df_cat12, cat12_stats = _enrich(12)
categories_data[12] = {
    "num": 12,
    "icon": "🦁",
    "name": "14-Day Relative Strength Leaders (RS Alpha > 0% vs Index)",
    "group": "Part III: Swing Trade Optimizations",
    "desc": "Isolates market leaders demonstrating true momentum outperformance: 14-Day Stock Return exceeds Benchmark Return (Alpha > 0%).",
    "df": df_cat12,
    "winrate_stats": cat12_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "RS_Alpha%", "Ret_Stock_14D%", "Ret_Index_14D%", "RS_Status", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "RS_Alpha%": "{:+.2f}%", "Ret_Stock_14D%": "{:+.2f}%",
        "Ret_Index_14D%": "{:+.2f}%", "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}

# 13. Coiled Spring Volatility Compression (NR7 + 120D BB Squeeze)
df_cat13, cat13_stats = _enrich(13)
categories_data[13] = {
    "num": 13,
    "icon": "🌀",
    "name": "Coiled Spring Volatility Squeeze (NR7 + 120D BB Squeeze)",
    "group": "Part III: Swing Trade Optimizations",
    "desc": "Extreme volatility contraction directly at key levels: True Range is narrowest of past 7 days (NR7) OR Bollinger Band Width is below its 120-day historical average.",
    "df": df_cat13,
    "winrate_stats": cat13_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Coiled_Spring_Tag", "Is_NR7", "Is_BB_Squeeze", "BB_Width%", "BB_Width_120_Avg%", "Spot_Close", "Fut_Close"
    ],
    "fmt": {
        "LTP": "₹{:.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "BB_Width%": "{:.2f}%", "BB_Width_120_Avg%": "{:.2f}%",
        "Spot_Close": "₹{:.2f}", "Fut_Close": "₹{:.2f}"
    }
}


# =====================================================================
# MAIN PAGE HEADER & CONTROLS
# =====================================================================
ui_theme.render_page_header(
    "📐 Fibonacci & Swing Watchlist Monitor",
    subtitle="Stocks classified across 13 Fibonacci, Confluence & Swing optimization categories",
    meta_badge=f"{len(raw_df)} Stocks Scanned",
)

# Top Bar: Symbol Search, Category Jump, View Mode & Expand All
c_search, c_jump, c_mode, c_view_toggle = st.columns([1.7, 1.8, 1.2, 0.9])
with c_search:
    search_sym = st.text_input("🔍 Search Stock Symbol (e.g., RELIANCE, TCS)", "").strip().upper()

with c_jump:
    jump_options = ["Show All 13 Categories"] + [f"{k}. {v['name']}" for k, v in categories_data.items()]
    selected_jump = st.selectbox("🎯 Category View Focus", jump_options, index=0)

with c_mode:
    p2_view_mode = st.selectbox(
        "Table / Mobile View",
        options=["📊 Full Table", "📋 Compact (6 Cols)", "📱 Signal Cards"],
        index=0,
        key="p2_view_mode",
    )

with c_view_toggle:
    st.write("")
    st.write("")
    expand_all = st.checkbox("Expand All", value=True)

# If user is searching for a specific stock, show an instant qualification badge summary!
if search_sym:
    st.markdown(f"#### 🔎 Qualification Report for **{search_sym}**:")
    matched_cats = []
    for k, v in categories_data.items():
        if not v["df"].empty and search_sym in v["df"]["Symbol"].values:
            matched_cats.append((k, v["name"], v["group"]))
    
    if matched_cats:
        st.success(f"✅ **{search_sym}** qualifies in **{len(matched_cats)} of 13** setup categories:")
        cols_qual = st.columns(min(len(matched_cats), 4))
        for idx, (c_num, c_name, c_grp) in enumerate(matched_cats):
            with cols_qual[idx % len(cols_qual)]:
                st.markdown(f"""
                <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid #10B981; border-radius: 8px; padding: 10px; margin-bottom: 8px;">
                    <div style="font-size: 0.75rem; color: #94A3B8;">{c_grp}</div>
                    <div style="font-weight: 700; color: #10B981; font-size: 0.92rem;">#{c_num}. {c_name}</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info(f"ℹ️ **{search_sym}** was scanned but did not trigger any of the 13 strict setup criteria today.")


# =====================================================================
# TOP KPI RIBBON (ALL 13 CATEGORY COUNTS AT A GLANCE)
# =====================================================================
with st.expander("📊 Category Counts Overview (13 Categories)", expanded=False):
    ui_theme.render_bento_kpi_grid(
        [
            {
                "label": f"#{categories_data[i]['num']} {categories_data[i]['icon']}",
                "value": len(categories_data[i]["df"]),
                "sub": categories_data[i]["name"],
                "color": "#10B981" if len(categories_data[i]["df"]) > 0 else "#94A3B8",
                "tooltip": categories_data[i]["name"],
            }
            for i in range(1, 8)
        ],
        desktop_cols=7,
        mobile_cols=2,
        margin_bottom="8px",
    )
    ui_theme.render_bento_kpi_grid(
        [
            {
                "label": f"#{categories_data[i]['num']} {categories_data[i]['icon']}",
                "value": len(categories_data[i]["df"]),
                "sub": categories_data[i]["name"],
                "color": "#10B981" if len(categories_data[i]["df"]) > 0 else "#94A3B8",
                "tooltip": categories_data[i]["name"],
            }
            for i in range(8, 14)
        ],
        desktop_cols=6,
        mobile_cols=2,
        margin_bottom="4px",
    )

st.markdown("---")


# =====================================================================
# DISPLAY THE 13 CATEGORY WATCHLISTS
# =====================================================================
categories_to_display = []
if selected_jump == "Show All 13 Categories":
    categories_to_display = list(categories_data.keys())
else:
    chosen_num = int(selected_jump.split(".")[0])
    categories_to_display = [chosen_num]

for cat_num in categories_to_display:
    c_info = categories_data[cat_num]
    df_cat = c_info["df"]
    
    # Filter by search symbol if provided
    if search_sym:
        df_cat = df_cat[df_cat["Symbol"].str.contains(search_sym)] if not df_cat.empty else df_cat

    stock_count = len(df_cat)
    badge_html = (
        f'<span class="category-badge-active">✅ {stock_count} Stocks Qualified</span>'
        if stock_count > 0 else
        f'<span class="category-badge-empty">⚪ 0 Stocks</span>'
    )

    # Category Section Container
    st.markdown(f"""
    <div class="category-header-card">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span style="font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; font-weight: 600;">{c_info['group']}</span>
                <div style="font-size: 1.15rem; font-weight: 800; color: #FFFFFF; margin-top: 2px;">
                    {c_info['icon']} Category {c_info['num']}: {c_info['name']}
                </div>
            </div>
            <div>
                {badge_html}
            </div>
        </div>
        <div style="color: #94A3B8; font-size: 0.85rem; margin-top: 6px;">
            {c_info['desc']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander(
        f"📋 View Stock List for Category {c_info['num']} ({stock_count} Stocks)",
        expanded=(expand_all and stock_count > 0)
    ):
        if "winrate_stats" in c_info:
            ws = c_info["winrate_stats"]
            ev_sign = "+" if ws.get("expectancy_r", 0.0) >= 0 else ""
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(38, 166, 154, 0.12) 0%, rgba(41, 98, 255, 0.10) 100%); border: 1px solid #2962FF; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <span style="font-size: 0.72rem; color: #848E9C; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">Option 1 Backtest Edge ({ws.get('lookback_label', '2-Year 730d')}) | T1 = 1.272 & T2 = 1.618</span>
                        <div style="font-size: 0.98rem; font-weight: 700; color: #EAECEF; margin-top: 2px;">
                            🎯 T1 Hit Rate: <span style="color: #10B981;">{ws.get('t1_win_rate_pct', 0.0):.1f}%</span> &nbsp;|&nbsp;
                            🚀 T2 Hit Rate: <span style="color: #00E5FF;">{ws.get('t2_win_rate_pct', 0.0):.1f}%</span> &nbsp;|&nbsp;
                            ⚖️ Avg R:R (T1 / T2): <span style="color: #64B5F6;">{ws.get('avg_rr_t1', 0.0):.2f}x / {ws.get('avg_rr_t2', 0.0):.2f}x</span> &nbsp;|&nbsp;
                            📈 EV: <span style="color: #F59E0B;">{ev_sign}{ws.get('expectancy_r', 0.0):.2f}R</span> &nbsp;|&nbsp;
                            📦 Historical Setups: <span style="color: #94A3B8;">{ws.get('sample_size', 0)}</span>
                        </div>
                    </div>
                    <div style="font-size: 0.75rem; background: rgba(59, 130, 246, 0.2); padding: 3px 8px; border-radius: 4px; border: 1px solid #3B82F6; color: #93C5FD; font-weight: 600;">
                        730d Live Backtest
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        if df_cat.empty:
            st.info(f"⚪ No F&O stocks currently qualify under **Category {c_info['num']}: {c_info['name']}** in the active session.")
        else:
            # Pick available display columns
            avail_cols = [col for col in c_info["display_cols"] if col in df_cat.columns]
            if p2_view_mode == "📱 Signal Cards":
                ui_theme.render_signal_cards_grid(df_cat, max_cards=25)
                view_sub_df = df_cat[avail_cols].copy()
            else:
                disp_cols = (
                    ui_theme.get_compact_table_columns("watchlist_cat", avail_cols)
                    if p2_view_mode == "📋 Compact (6 Cols)"
                    else avail_cols
                )
                view_sub_df = df_cat[disp_cols].copy()
                fmt = {k: v for k, v in c_info["fmt"].items() if k in view_sub_df.columns}
                view_sub_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    view_sub_df,
                    source_df=df_cat,
                    currency="₹",
                    fmt_dict=fmt,
                )
                h_cat = min(420, max(260, 55 + len(view_sub_df) * 36))
                st.dataframe(
                    view_sub_df.style.format(fmt, na_rep="—"),
                    width="stretch",
                    height=h_cat
                )

            # Export button per category
            cat_csv = view_sub_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"📥 Export Category {c_info['num']} CSV",
                data=cat_csv,
                file_name=f"category_{c_info['num']}_{datetime.date.today()}.csv",
                mime="text/csv",
                key=f"dl_cat_{c_info['num']}"
            )

st.markdown("---")

# =====================================================================
# COMBINED EXPORT ALL 13 CATEGORIES
# =====================================================================
st.markdown("### 📥 Combined 13-Category Master Export")
st.caption("Download a single unified spreadsheet containing all qualified stocks mapped with their respective category tags.")

master_records = []
for k, v in categories_data.items():
    if not v["df"].empty:
        for _, row in v["df"].iterrows():
            master_records.append({
                "Category_Number": k,
                "Category_Name": v["name"],
                "Category_Group": v["group"],
                "Symbol": row.get("Symbol", ""),
                "LTP": row.get("LTP", np.nan),
                "Chg%": row.get("Chg%", np.nan),
                "Aligned_Regime": row.get("Aligned_Regime", "N/A"),
                "Stock_30W_Slope%": row.get("Stock_30W_Slope%", np.nan),
                "Stock_30W_SMA": row.get("Stock_30W_SMA", np.nan),
                "Stock_30W_Dist%": row.get("Stock_30W_Dist%", np.nan),
                "Target 1 Hit Rate %": row.get("Target 1 Hit Rate %", ""),
                "Target 2 Hit Rate %": row.get("Target 2 Hit Rate %", ""),
                "Avg R:R (T1 & T2)": row.get("Avg R:R (T1 & T2)", ""),
                "Historical Setups": row.get("Historical Setups", 0),
                "Target 1 (₹)": row.get("Target 1 (₹)", np.nan),
                "Target 2 (₹)": row.get("Target 2 (₹)", np.nan),
                "Spot_Close": row.get("Spot_Close", np.nan),
                "Fut_Close": row.get("Fut_Close", np.nan),
                "Spot_Range_Pos": row.get("Spot_Range_Pos", np.nan),
                "Days_To_Expiry": row.get("Days_To_Expiry", np.nan)
            })

if master_records:
    master_df = pd.DataFrame(master_records)
    c_m1, c_m2 = st.columns([2, 4])
    with c_m1:
        st.download_button(
            label="📥 Download Combined All-Categories CSV",
            data=master_df.to_csv(index=False).encode("utf-8"),
            file_name=f"all_13_categories_watchlist_{datetime.date.today()}.csv",
            mime="text/csv",
            width="stretch"
        )
    with c_m2:
        st.write(f"Total qualified instances across all 13 categories: **{len(master_df)} records** across **{master_df['Symbol'].nunique()} unique stocks**.")
else:
    st.info("No stocks qualified across any category to export.")

ui_theme.render_mobile_back_to_top_fab("p2-top-anchor", label="↑ Top")
