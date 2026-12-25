"""
Multi-Page Screener Module: Index & Sector Fibonacci Watchlist (Page 7)
File: pages/7_Index_Fibonacci_Watchlist.py

Displays all 13 Fibonacci, Confluence & Swing Optimization Categories across
the 20 Directional NSE Equity Indices & Sectors (excluding India VIX), complete
with 2-Year (730d) Option 1 Backtest Edge KPIs and Target 1 / Target 2 in Index Points.
"""

import datetime
import importlib
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import streamlit as st

import index_fib_watchlist_engine
import swing_optimization_filters
import dual_30w_sma_gatekeeper_engine

importlib.reload(index_fib_watchlist_engine)
importlib.reload(swing_optimization_filters)
importlib.reload(dual_30w_sma_gatekeeper_engine)

from index_fib_watchlist_engine import (
    get_index_fib_keys,
    fetch_index_live_data,
    fetch_index_2y_data_for_winrate,
    evaluate_index_universe_v2,
    precompute_index_prior_day_maps,
    enrich_index_category_dataframe,
    fetch_sector_constituents_map,
    fetch_stock_free_float_mcaps,
    compute_sector_top3_heavyweights,
    enrich_top3_heavyweights_with_fib_and_winrate,
)
from fib_confluence_winrate import fetch_2y_data_for_symbols, precompute_prior_day_maps_for_cache
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme


# ----------------- Page Config -----------------
st.set_page_config(
    page_title="Index Fibonacci Watchlist | F&O Screener",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_pwa_headers()


# ----------------- Custom Styling (Parity with Stock Fibonacci Watchlist) -----------------
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1E222D 0%, #171B26 100%);
        border: 1px solid #2A2E39;
        border-radius: 10px;
        padding: 14px 12px;
        margin-bottom: 14px;
        min-height: 110px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.25);
        text-align: center;
    }
    .metric-lbl {
        font-size: 0.78rem;
        color: #848E9C;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .metric-sub-lbl {
        font-size: 0.66rem;
        color: #94A3B8;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-top: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .metric-val {
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: 4px;
        line-height: 1.2;
        color: #EAECEF;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 46px;
        white-space: pre-wrap;
        background-color: #161A25;
        border-radius: 6px 6px 0px 0px;
        padding: 8px 16px;
        color: #B2B5BE;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2962FF !important;
        color: #FFFFFF !important;
    }
    .category-header-card {
        background: linear-gradient(90deg, #1A1F2C 0%, #131722 100%);
        border-left: 4px solid #2962FF;
        border-top: 1px solid #2A2E39;
        border-right: 1px solid #2A2E39;
        border-bottom: 1px solid #2A2E39;
        border-radius: 6px;
        padding: 12px 18px;
        margin-top: 14px;
        margin-bottom: 8px;
    }
    .category-badge-active {
        background-color: #26A69A;
        color: #FFFFFF;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .category-badge-empty {
        background-color: #363C4E;
        color: #9CA3AF;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    /* Custom High-Contrast Scrollbar */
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
    }
    [data-testid="stDataFrame"] ::-webkit-scrollbar,
    .stDataFrame ::-webkit-scrollbar,
    .dvn-scroller::-webkit-scrollbar {
        -webkit-appearance: none !important;
        width: 11px !important;
        height: 11px !important;
        display: block !important;
    }
    [data-testid="stDataFrame"] ::-webkit-scrollbar-thumb,
    .stDataFrame ::-webkit-scrollbar-thumb,
    .dvn-scroller::-webkit-scrollbar-thumb {
        background: #3B82F6 !important;
        border-radius: 5px !important;
        border: 1.5px solid #0F172A !important;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# SIDEBAR CONTROLS & CACHED DATA INGESTION
# =====================================================================
st.sidebar.title("📐 Index Fib Watchlist")
st.sidebar.caption("Page 7: Directional NSE Broad & Sectoral Index Watchlists (India VIX Excluded)")
render_app_launcher_sidebar()

with st.sidebar.expander("🧭 Quick Page Navigation", expanded=False):
    st.markdown("""
    * 🏛️ **[Classic Screener V1](/)**
    * ⚙️ **[Screener V2.0](/Screener_V2)**
    * 📐 **[Stock Fibonacci Watchlist](/Fibonacci_Watchlist)**
    * 🔮 **[Money Zone Watchlist](/Money_Zone_Watchlist)**
    * 🏛️ **[Sector Relative Strength](/Sector_Relative_Strength)**
    * 🎯 **[Monthly Pivot Watchlist](/Monthly_Pivot_Watchlist)**
    * 📈 **[Index Command Center](/Index_Tracker)**
    * 📐 **[Index Fib Watchlist (Current)](/Index_Fibonacci_Watchlist)**
    """)

st.sidebar.subheader("📋 Index Universe Scope")
scope_choice = st.sidebar.selectbox(
    "Filter Index Scope",
    ["All Indices (20)", "Broad Market (8)", "Sectoral Only (14)"],
    index=0,
    help="Scans directional NSE Broad & Sectoral Indices (India VIX excluded from Fib Buy/Sell & Target signals)."
)
selected_index_keys = get_index_fib_keys(scope_choice)

timeframe = st.sidebar.selectbox(
    "Intraday Timeframe",
    ["5m", "15m", "1h"],
    index=0,
    help="Underlying candle timeframe used for intraday swing and Fibonacci computations."
)

benchmark_choice = st.sidebar.selectbox(
    "Benchmark Index (RS Alpha)",
    [
        "Nifty Total Market (Broad 750 / 500 Proxy: ^CRSLDX)",
        "Nifty 50 (^NSEI)",
        "Bank Nifty (^NSEBANK)"
    ],
    index=0,
    help="Default benchmark for 14-Day Relative Strength Alpha (uses ^CRSLDX Broad 750/500 proxy as Yahoo Finance provides full multi-year history)."
)
bench_map = {
    "Nifty Total Market (Broad 750 / 500 Proxy: ^CRSLDX)": "NIFTY_TOTAL_MARKET",
    "Nifty 50 (^NSEI)": "NIFTY50",
    "Bank Nifty (^NSEBANK)": "BANKNIFTY"
}
bench_key = bench_map[benchmark_choice]
stage0_cfg = dual_30w_sma_gatekeeper_engine.render_stage0_sidebar_controls(key_prefix="p7_stage0")
p7_fast_live_only = st.sidebar.toggle(
    "⚡ Fast Live Mode (Skip 730d Backtest)",
    value=False,
    key="p7_fast_live_only",
    help="Instant progressive load: skips 2-year 1H Option 1 backtest download when you only need live index Fib levels.",
)


@st.cache_data(ttl=180, show_spinner=False)
def get_index_live_cached(keys_tuple: tuple, tf: str):
    return fetch_index_live_data(list(keys_tuple), timeframe=tf)


@st.cache_data(ttl=7200, show_spinner=False)
def get_benchmark_1y_cached(b_key: str):
    return swing_optimization_filters.fetch_benchmark_daily_data(b_key, period="1y")


@st.cache_data(ttl=7200, show_spinner=False)
def get_benchmark_3y_cached(b_key: str):
    return swing_optimization_filters.fetch_benchmark_daily_data(b_key, period="3y")


@st.cache_data(ttl=3600, show_spinner=False)
def get_index_2y_hist_cached(keys_tuple: tuple):
    return fetch_index_2y_data_for_winrate(list(keys_tuple))


@st.cache_data(ttl=180, show_spinner=False)
def get_evaluated_indices_cached(
    keys_tuple: tuple,
    tf: str,
    b_key: str,
    s0_regime: str = "Bullish > 30W SMA",
    s0_slope: bool = True,
    s0_slope_thr: float = 0.25,
):
    intra_map, daily_map = get_index_live_cached(keys_tuple, tf)
    bench_1y = get_benchmark_1y_cached(b_key)
    return evaluate_index_universe_v2(
        list(keys_tuple),
        timeframe=tf,
        intra_map=intra_map,
        daily_map=daily_map,
        df_benchmark=bench_1y,
        benchmark_name=b_key,
        stage0_primary_regime=s0_regime,
        stage0_require_slope=s0_slope,
        stage0_slope_threshold_pct=s0_slope_thr,
    )


@st.cache_data(ttl=86400, show_spinner=False)
def get_sector_top3_rankings_cached() -> pd.DataFrame:
    cmap = fetch_sector_constituents_map()
    uniq_syms = sorted(set(s for syms in cmap.values() for s in syms))
    mcap_map = fetch_stock_free_float_mcaps(uniq_syms)
    return compute_sector_top3_heavyweights(cmap, mcap_map, top_n=3)


@st.cache_data(ttl=3600, show_spinner=False)
def get_top3_2y_hist_cached(syms_tuple: tuple):
    return fetch_2y_data_for_symbols(list(syms_tuple))


@st.cache_data(ttl=180, show_spinner=False)
def get_sector_top3_enriched_cached(
    tf: str,
    b_key: str,
    s0_regime: str = "Bullish > 30W SMA",
    s0_strict: bool = True,
    s0_slope: bool = True,
    s0_slope_thr: float = 0.25,
    s0_bypass: bool = False,
) -> pd.DataFrame:
    top3_base = get_sector_top3_rankings_cached()
    if top3_base.empty:
        return pd.DataFrame()
    uniq_syms = tuple(sorted(set(top3_base["Symbol"].astype(str).tolist())))
    hist_2y = get_top3_2y_hist_cached(uniq_syms)
    p_maps = precompute_prior_day_maps_for_cache(hist_2y)
    bench_3y = get_benchmark_3y_cached(b_key)
    return enrich_top3_heavyweights_with_fib_and_winrate(
        top3_base,
        timeframe=tf,
        benchmark_name=b_key,
        df_benchmark=bench_3y,
        hist_2y_cache=hist_2y,
        precomputed_maps=p_maps,
        stage0_primary_regime=s0_regime,
        stage0_strict_align=s0_strict,
        stage0_require_slope=s0_slope,
        stage0_slope_threshold_pct=s0_slope_thr,
        stage0_bypass_early_dist=s0_bypass,
    )


c_ref1, c_ref2 = st.sidebar.columns([3, 1])
with c_ref1:
    if st.button("🔄 Refresh Data", width="stretch"):
        get_index_live_cached.clear()
        get_evaluated_indices_cached.clear()
        get_index_2y_hist_cached.clear()
        get_sector_top3_enriched_cached.clear()
        get_top3_2y_hist_cached.clear()
with c_ref2:
    if st.button("⚡ Reset", help="Clear all cached index data"):
        st.cache_data.clear()


_p7_skel_live = st.empty()
with _p7_skel_live.container():
    ui_theme.render_skeleton_cards(
        count=6,
        cols=3,
        height_px=84,
        caption=f"Loading live market data for {len(selected_index_keys)} NSE Equity Indices (Stage 0 30W Gate)...",
    )
raw_df, base_meta = get_evaluated_indices_cached(
    tuple(selected_index_keys),
    timeframe,
    bench_key,
    s0_regime=stage0_cfg["primary_regime"],
    s0_slope=stage0_cfg["require_slope"],
    s0_slope_thr=stage0_cfg["slope_threshold_pct"],
)
_p7_skel_live.empty()
ui_theme.render_top_anchor("p7-top-anchor")

if raw_df.empty:
    if base_meta.get("stage0_active") and base_meta.get("stage0_skipped", 0) > 0:
        st.info(
            f"🛡️ Stage 0 Index 30-Week SMA Gatekeeper ({stage0_cfg['primary_regime']}) filtered out all "
            f"{base_meta.get('stage0_skipped', 0)} indices. Switch Primary Regime in the sidebar to see other regimes."
        )
    else:
        st.warning("⚠️ No NSE Index data was returned. Please verify internet connectivity and retry.")
    st.stop()

if base_meta.get("stage0_active"):
    st.caption(
        f"🛡️ Stage 0 Index 30-Week SMA Gatekeeper ({stage0_cfg['primary_regime']}): "
        f"**{len(raw_df)}** passed | **{base_meta.get('stage0_skipped', 0)}** skipped before Stage 1 Fibonacci scans."
    )


# =====================================================================
# FILTERING ENGINE: BUILD ALL 13 CATEGORY DATAFRAMES + 730d BACKTEST
# =====================================================================
_p7_dir_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_cfg["primary_regime"])
raw_df = dual_30w_sma_gatekeeper_engine.suppress_opposite_direction_columns(
    raw_df,
    stage0_cfg["primary_regime"],
    bypass_stage3_early_dist=stage0_cfg["bypass_early_dist"],
)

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
    12: (raw_df.get("Is_RS_Outperforming", False) == True) if _p7_dir_bias != "BEAR" else pd.Series(False, index=raw_df.index),
    13: raw_df.get("Is_Coiled_Spring", False) == True,
}

raw_cat_dfs: Dict[int, pd.DataFrame] = {}
all_qual_keys_set = set()
for c_num, c_mask in raw_masks.items():
    sub = raw_df[c_mask].copy()
    if c_num == 12 and "RS_Alpha%" in sub.columns:
        sub = sub.sort_values(by="RS_Alpha%", ascending=False).reset_index(drop=True)
    else:
        sub = sub.sort_values(by="Symbol").reset_index(drop=True)
    raw_cat_dfs[c_num] = sub
    if not sub.empty and "Index_Key" in sub.columns:
        all_qual_keys_set.update(sub["Index_Key"].tolist())

qual_keys_all = tuple(sorted(all_qual_keys_set))
if qual_keys_all and not p7_fast_live_only:
    _p7_skel_bt = st.empty()
    with _p7_skel_bt.container():
        ui_theme.render_skeleton_cards(
            count=4,
            cols=2,
            height_px=76,
            caption=f"Running 2-Year (730d 1H + Daily) Option 1 backtest across {len(qual_keys_all)} qualified NSE indices...",
        )
    hist_2y_cache = get_index_2y_hist_cached(qual_keys_all)
    precomputed_maps = precompute_index_prior_day_maps(hist_2y_cache)
    bench_3y_df = get_benchmark_3y_cached(bench_key)
    _p7_skel_bt.empty()
else:
    hist_2y_cache = {}
    precomputed_maps = {}
    bench_3y_df = pd.DataFrame()
    if p7_fast_live_only and qual_keys_all:
        st.caption("⚡ **Fast Live Mode Active:** 730d 1H Backtest skipped for instant load (benchmark fallback shown).")

_COMMON_WINRATE_COLS = [
    "Target 1 Hit Rate %", "Target 2 Hit Rate %", "Avg R:R (T1 & T2)",
    "Historical Setups", "Target 1", "Target 2"
]
_COMMON_WINRATE_FMT = {
    "Target 1": "{:,.2f}",
    "Target 2": "{:,.2f}",
}


def _enrich(cat_idx: int):
    return enrich_index_category_dataframe(
        raw_cat_dfs[cat_idx],
        category_num=cat_idx,
        hist_2y_cache=hist_2y_cache,
        benchmark_daily=bench_3y_df,
        precomputed_maps=precomputed_maps,
    )


categories_data: Dict[int, Dict[str, Any]] = {}

# 1. MTF Fibonacci Cluster
df_cat1, cat1_stats = _enrich(1)
categories_data[1] = {
    "num": 1,
    "icon": "🎯",
    "name": "MTF Fibonacci Cluster (1H & 15m Confluence)",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Support/resistance zones where Macro (1H) and Micro (15m) Fibonacci retracements align within ±0.5%. Option 1 Rule: LTP >= Cluster Price -> Bullish 1.272/1.618 targets; LTP < Cluster Price -> Bearish targets. Backtested via 1H Proxy across 730d.",
    "df": df_cat1,
    "winrate_stats": cat1_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", "Cluster Bias", *_COMMON_WINRATE_COLS,
        "Cluster_Level_Price", "Cluster_Labels", "Swing_Type_1H", "Spot_Range_Pos", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Cluster_Level_Price": "{:,.2f}", "Spot_Range_Pos": "{:.2f}"
    }
}

# 2. Fibonacci Extension Breakouts & Breakdowns (1.272 & 1.618)
df_cat2, cat2_stats = _enrich(2)
categories_data[2] = {
    "num": 2,
    "icon": "🚀",
    "name": "Fibonacci Extension Breakouts & Breakdowns (1.272 & 1.618 Targets)",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Projects 1st (1.272) and 2nd (1.618) target zones in index points for Blue Sky breakouts (> 1.0) and downside breakdowns (< 0.0).",
    "df": df_cat2,
    "winrate_stats": cat2_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Swing_Type_1H", "Fib_0618_1H", "Dist_To_Ext_1%", "Ext_Setup_Tag", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Fib_0618_1H": "{:,.2f}", "Dist_To_Ext_1%": "{:+.2f}%"
    }
}

# 3. Volume Profile + Golden Pocket Confluence
df_cat3, cat3_stats = _enrich(3)
categories_data[3] = {
    "num": 3,
    "icon": "📊",
    "name": "Volume Profile + Golden Pocket Confluence",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Flags 0.618 Golden Pocket alignment with Point of Control (POC) or Value Area Nodes within ±0.5%. Includes 2-Year (730d) Target 1 (1.272) & Target 2 (1.618) win rates.",
    "df": df_cat3,
    "winrate_stats": cat3_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Fib_0618_1H", "Confluence_Node_Type", "Confluence_Node_Price", "PD_POC", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Fib_0618_1H": "{:,.2f}", "Confluence_Node_Price": "{:,.2f}", "PD_POC": "{:,.2f}"
    }
}

# 4. Fibonacci 15m Rejection Wick Scanner (>= 60%)
df_cat4, cat4_stats = _enrich(4)
categories_data[4] = {
    "num": 4,
    "icon": "🕯️",
    "name": "Fibonacci Rejection (15m Wick Scanner >= 60%)",
    "group": "Part I: Advanced Fibonacci",
    "desc": "Candlestick anatomy detecting absorption at 0.500 or 0.618 with rejection wick >= 60% of candle range. Backtested via 1H Proxy across 730d.",
    "df": df_cat4,
    "winrate_stats": cat4_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Rejection_Tag", "Rejection_Level", "Rejection_Wick%", "Spot_Range_Pos", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Rejection_Level": "{:,.2f}", "Rejection_Wick%": "{:.1f}%", "Spot_Range_Pos": "{:.2f}"
    }
}

# 5. The Golden Pivot Confluence
df_cat5, cat5_stats = _enrich(5)
categories_data[5] = {
    "num": 5,
    "icon": "⭐",
    "name": "The 'Golden Pivot' Confluence (Fib + Pivots + Value Area)",
    "group": "Part II: High Beta Confluences",
    "desc": "Breakout & reversal confluence where 1H Fib aligns within ±0.5% of Daily Support/Resistance Pivots and Value Area bounds (VAL/VAH/POC).",
    "df": df_cat5,
    "winrate_stats": cat5_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Golden_Pivot_Zone", "Golden_Pivot_Tag", "Is_Golden_Pivot_Bullish", "Is_Golden_Pivot_Bearish",
        "PD_VAL", "PD_VAH", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Golden_Pivot_Zone": "{:,.2f}", "PD_VAL": "{:,.2f}", "PD_VAH": "{:,.2f}"
    }
}

# 6. High Beta Camarilla Reversal Trap (L3/H3 Trap)
df_cat6, cat6_stats = _enrich(6)
categories_data[6] = {
    "num": 6,
    "icon": "⚡",
    "name": "High Beta Camarilla Reversal Trap (L3/H3 Trap)",
    "group": "Part II: High Beta Confluences",
    "desc": "Captures false breakouts/stop sweeps: candle breaches Camarilla L3/H3 overlapping 1H Fib 0.618 / 1.272, then closes back inside the Money Zone. Backtested via 1H Proxy (730d).",
    "df": df_cat6,
    "winrate_stats": cat6_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Camarilla_Trap_Tag", "Camarilla_Trap_Level", "Is_Camarilla_Trap_Bull", "Is_Camarilla_Trap_Bear",
        "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Camarilla_Trap_Level": "{:,.2f}"
    }
}

# 7. Institutional Premium/Discount Oscillator
df_cat7, cat7_stats = _enrich(7)
categories_data[7] = {
    "num": 7,
    "icon": "🌊",
    "name": "Institutional Premium/Discount Oscillator (Extreme)",
    "group": "Part II: High Beta Confluences",
    "desc": "Detects 'rubber band' overextensions where index distance from POC exceeds 2x ATR14 combined with S3/R3 and Fib -0.618 / 1.618 extensions.",
    "df": df_cat7,
    "winrate_stats": cat7_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Prem_Disc_Status", "Dist_From_POC_ATR", "PD_POC", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Dist_From_POC_ATR": "{:.2f}x", "PD_POC": "{:,.2f}"
    }
}

# 8. The Macro Anchor (Monthly MPOC + Weekly Fib)
df_cat8, cat8_stats = _enrich(8)
categories_data[8] = {
    "num": 8,
    "icon": "⚓",
    "name": "The Macro Anchor (Monthly MPOC + Weekly Fib)",
    "group": "Part II: High Beta Confluences",
    "desc": "Multi-day structural pullbacks into Previous Month POC (MPOC) and Weekly Fib 0.618 confluence.",
    "df": df_cat8,
    "winrate_stats": cat8_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Macro_Anchor_Tag", "Macro_Anchor_Zone", "Is_Macro_Anchor_Bull", "Is_Macro_Anchor_Bear",
        "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Macro_Anchor_Zone": "{:,.2f}"
    }
}

# 9. Weekly CPR Squeeze & Fib Expansion
df_cat9, cat9_stats = _enrich(9)
categories_data[9] = {
    "num": 9,
    "icon": "📐",
    "name": "Weekly CPR Squeeze & Fib Expansion",
    "group": "Part II: High Beta Confluences",
    "desc": "Extreme weekly volatility compression (Weekly CPR < 0.5% width) projecting 1.272 / 1.618 index targets.",
    "df": df_cat9,
    "winrate_stats": cat9_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Fib_0618_1H", "Weekly_CPR_Width%", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Fib_0618_1H": "{:,.2f}", "Weekly_CPR_Width%": "{:.3f}%"
    }
}

# 10. Inside Week + Golden Pocket Compression
df_cat10, cat10_stats = _enrich(10)
categories_data[10] = {
    "num": 10,
    "icon": "📦",
    "name": "Inside Week + Golden Pocket Compression",
    "group": "Part II: High Beta Confluences",
    "desc": "Inside Week candle with Close within ±1% of Macro 0.618 Fib, paired with Weekly Value Accumulation/Distribution positioning.",
    "df": df_cat10,
    "winrate_stats": cat10_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Inside_Week_GP_Status", "Is_Inside_Week_GP_Bull", "Is_Inside_Week_GP_Bear",
        "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT
    }
}

# 11. 2-Day Rolling Institutional Momentum / Daily RVOL Breakout (Daily RVOL Proxy 730d)
df_cat11, cat11_stats = _enrich(11)
categories_data[11] = {
    "num": 11,
    "icon": "📈",
    "name": "2-Day Rolling Institutional Momentum / Daily RVOL Breakout",
    "group": "Part III: Swing Trade Optimizations",
    "desc": "Tracks 2-day rolling institutional momentum & Daily Relative Volume (RVOL) confirmation using the system's Price+RVOL proxy. Labeled Daily RVOL Proxy (730d).",
    "df": df_cat11,
    "winrate_stats": cat11_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Price_2D_Delta%", "RVOL", "RVOL_Tag", "Momentum_2D_Label", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "Price_2D_Delta%": "{:+.2f}%", "RVOL": "{:.2f}x"
    }
}

# 12. 14-Day Relative Strength Leaders (RS Alpha > 0% vs Benchmark)
df_cat12, cat12_stats = _enrich(12)
categories_data[12] = {
    "num": 12,
    "icon": "🦁",
    "name": "14-Day Relative Strength Leaders (RS Alpha > 0% vs Nifty 750 Proxy)",
    "group": "Part III: Swing Trade Optimizations",
    "desc": "Isolates leading Broad & Sectoral indices outperforming the selected benchmark over the last 14 sessions (Alpha > 0%).",
    "df": df_cat12,
    "winrate_stats": cat12_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "RS_Alpha%", "Ret_Index_Cand_14D%", "Ret_Bench_14D%", "RS_Status", "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "RS_Alpha%": "{:+.2f}%", "Ret_Index_Cand_14D%": "{:+.2f}%", "Ret_Bench_14D%": "{:+.2f}%"
    }
}

# 13. Coiled Spring Volatility Squeeze (NR7 + 120D BB Squeeze)
df_cat13, cat13_stats = _enrich(13)
categories_data[13] = {
    "num": 13,
    "icon": "🌀",
    "name": "Coiled Spring Volatility Squeeze (NR7 + 120D BB Squeeze)",
    "group": "Part III: Swing Trade Optimizations",
    "desc": "Volatility contraction where True Range is narrowest of past 7 days (NR7) OR Bollinger Band Width sits below its 120-day average.",
    "df": df_cat13,
    "winrate_stats": cat13_stats,
    "display_cols": [
        "Symbol", "LTP", "Chg%", *_COMMON_WINRATE_COLS,
        "Coiled_Spring_Tag", "Is_NR7", "Is_BB_Squeeze", "BB_Width%", "BB_Width_120_Avg%",
        "Category_Group", "Index_Role"
    ],
    "fmt": {
        "LTP": "{:,.2f}", "Chg%": "{:+.2f}%", **_COMMON_WINRATE_FMT,
        "BB_Width%": "{:.2f}%", "BB_Width_120_Avg%": "{:.2f}%"
    }
}


# =====================================================================
# MAIN PAGE HEADER & TOP-LEVEL TABS
# =====================================================================
st.title("📐 Index & Sector Fibonacci Watchlist Monitor")
st.markdown(
    f"Dedicated category-wise watchlist tracking **{len(raw_df)}** directional NSE Broad & Sectoral Indices "
    f"across **all 13 Fibonacci, Confluence & Swing setup categories** (Index Points; India VIX excluded) "
    f"+ **Sector-Wise Top 3 Highest-Weighted Heavyweight Stocks**."
)


def _render_tab1_index_categories():
    c_search, c_jump, c_view_toggle = st.columns([2, 2, 1])
    with c_search:
        search_sym = st.text_input("🔍 Search Index / Sector (e.g., NIFTY, BANK, IT)", "").strip().upper()

    with c_jump:
        jump_options = ["Show All 13 Categories"] + [f"{k}. {v['name']}" for k, v in categories_data.items()]
        selected_jump = st.selectbox("🎯 Category View Focus", jump_options, index=0)

    with c_view_toggle:
        st.write("")
        st.write("")
        expand_all = st.checkbox("Expand All Cards", value=True)

    if search_sym:
        st.markdown(f"#### 🔎 Qualification Report for **{search_sym}**:")
        matched_cats = []
        for k, v in categories_data.items():
            if not v["df"].empty and v["df"]["Symbol"].str.upper().str.contains(search_sym, na=False).any():
                matched_cats.append((k, v["name"], v["group"]))

        if matched_cats:
            st.success(f"✅ **{search_sym}** matches in **{len(matched_cats)} of 13** setup categories:")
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

    ribbon_row1 = [
        {
            "label": f"#{categories_data[i]['num']} {categories_data[i]['icon']}",
            "value": len(categories_data[i]["df"]),
            "sub": categories_data[i]["name"],
            "color": "#10B981" if len(categories_data[i]["df"]) > 0 else "#94A3B8",
            "tooltip": categories_data[i]["name"],
        }
        for i in range(1, 8)
    ]
    ribbon_row2 = [
        {
            "label": f"#{categories_data[i]['num']} {categories_data[i]['icon']}",
            "value": len(categories_data[i]["df"]),
            "sub": categories_data[i]["name"],
            "color": "#10B981" if len(categories_data[i]["df"]) > 0 else "#94A3B8",
            "tooltip": categories_data[i]["name"],
        }
        for i in range(8, 14)
    ]
    with st.expander("📊 Category Counts Overview (13 Categories)", expanded=False):
        ui_theme.render_bento_kpi_grid(ribbon_row1, desktop_cols=7, mobile_cols=2, margin_bottom="8px")
        ui_theme.render_bento_kpi_grid(ribbon_row2, desktop_cols=6, mobile_cols=2, margin_bottom="4px")

    st.markdown("---")

    if selected_jump == "Show All 13 Categories":
        categories_to_display = list(categories_data.keys())
    else:
        chosen_num = int(selected_jump.split(".")[0])
        categories_to_display = [chosen_num]

    for cat_num in categories_to_display:
        c_info = categories_data[cat_num]
        df_cat = c_info["df"]

        if search_sym and not df_cat.empty:
            df_cat = df_cat[df_cat["Symbol"].str.upper().str.contains(search_sym, na=False)]

        idx_count = len(df_cat)
        badge_html = (
            f'<span class="category-badge-active">✅ {idx_count} Indices Qualified</span>'
            if idx_count > 0 else
            f'<span class="category-badge-empty">⚪ 0 Indices</span>'
        )

        st.markdown(f"""
        <div class="category-header-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; font-weight: 600;">{c_info['group']}</span>
                    <div style="font-size: 1.15rem; font-weight: 800; color: #FFFFFF; margin-top: 2px;">
                        {c_info['icon']} Category {c_info['num']}: {c_info['name']}
                    </div>
                </div>
                <div>{badge_html}</div>
            </div>
            <div style="color: #94A3B8; font-size: 0.85rem; margin-top: 6px;">{c_info['desc']}</div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander(
            f"📋 View Index List for Category {c_info['num']} ({idx_count} Indices)",
            expanded=(expand_all and idx_count > 0)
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
                st.info(f"⚪ No NSE indices currently qualify under **Category {c_info['num']}: {c_info['name']}** in the active session.")
            else:
                avail_cols = [col for col in c_info["display_cols"] if col in df_cat.columns]
                view_sub_df = df_cat[avail_cols].copy()
                fmt = {k: v for k, v in c_info["fmt"].items() if k in view_sub_df.columns}
                view_sub_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    view_sub_df,
                    source_df=df_cat,
                    currency="",
                    index_mode=True,
                    fmt_dict=fmt,
                )
                h_cat = min(420, max(240, 55 + len(view_sub_df) * 36))
                st.dataframe(
                    view_sub_df.style.format(fmt, na_rep="N/A"),
                    width="stretch",
                    height=h_cat
                )

                cat_csv = view_sub_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"📥 Export Index Category {c_info['num']} CSV",
                    data=cat_csv,
                    file_name=f"index_category_{c_info['num']}_{datetime.date.today()}.csv",
                    mime="text/csv",
                    key=f"dl_idx_cat_{c_info['num']}"
                )

    st.markdown("---")
    st.markdown("### 📥 Combined 13-Category Index Master Export")
    st.caption("Download a single unified spreadsheet containing all qualified Broad & Sectoral Indices with category tags and Option 1 index targets.")

    master_records = []
    for k, v in categories_data.items():
        if not v["df"].empty:
            for _, row in v["df"].iterrows():
                master_records.append({
                    "Category_Number": k,
                    "Category_Name": v["name"],
                    "Category_Section": v["group"],
                    "Index": row.get("Symbol", ""),
                    "Category_Group": row.get("Category_Group", ""),
                    "Index_Role": row.get("Index_Role", ""),
                    "LTP": row.get("LTP", np.nan),
                    "Chg%": row.get("Chg%", np.nan),
                    "Aligned_Regime": row.get("Aligned_Regime", "N/A"),
                    "Index_30W_Slope%": row.get("Index_30W_Slope%", np.nan),
                    "Index_30W_SMA": row.get("Index_30W_SMA", np.nan),
                    "Index_30W_Dist%": row.get("Index_30W_Dist%", np.nan),
                    "Target 1 Hit Rate %": row.get("Target 1 Hit Rate %", ""),
                    "Target 2 Hit Rate %": row.get("Target 2 Hit Rate %", ""),
                    "Avg R:R (T1 & T2)": row.get("Avg R:R (T1 & T2)", ""),
                    "Historical Setups": row.get("Historical Setups", 0),
                    "Target 1": row.get("Target 1", np.nan),
                    "Target 2": row.get("Target 2", np.nan),
                    "Spot_Range_Pos": row.get("Spot_Range_Pos", np.nan),
                })

    if master_records:
        master_df = pd.DataFrame(master_records)
        c_m1, c_m2 = st.columns([2, 4])
        with c_m1:
            st.download_button(
                label="📥 Download Combined Index Watchlist CSV",
                data=master_df.to_csv(index=False).encode("utf-8"),
                file_name=f"all_13_categories_index_watchlist_{datetime.date.today()}.csv",
                mime="text/csv",
                width="stretch"
            )
        with c_m2:
            st.write(f"Total qualified instances across all 13 categories: **{len(master_df)} records** across **{master_df['Index'].nunique()} unique indices**.")
    else:
        st.info("No NSE indices qualified across any category to export.")


def _render_tab2_sector_top3():
    st.markdown("### 🏛️ Sector-Wise Top 3 Highest-Weighted Stocks (Live Free-Float MCap)")
    st.caption(
        "Official NSE Index constituents (`niftyindices.com`, with `STOCK_SECTOR_MAP` fallback) ranked dynamically by "
        "**Free-Float Market Cap (`floatShares × LTP`)**, paired with live **Fibonacci Status** & **730d Target 1 / Target 2 (₹)**."
    )

    _p7_top3_skel = st.empty()
    with _p7_top3_skel.container():
        ui_theme.render_skeleton_cards(
            count=4,
            cols=2,
            height_px=82,
            caption="Computing Sector Top 3 Free-Float Heavyweights, Stage 0 30W Gate & 730d Targets...",
        )
    df_top3 = get_sector_top3_enriched_cached(
        timeframe,
        bench_key,
        s0_regime=stage0_cfg["primary_regime"],
        s0_strict=stage0_cfg["strict_align"],
        s0_slope=stage0_cfg["require_slope"],
        s0_slope_thr=stage0_cfg["slope_threshold_pct"],
        s0_bypass=stage0_cfg["bypass_early_dist"],
    )
    _p7_top3_skel.empty()

    if df_top3.empty:
        st.warning("Unable to compute Sector Top 3 Heavyweights right now. Please click Refresh Data.")
        return

    c_sec, c_stk = st.columns([2, 2])
    sector_names = ["All 14 Sectors"] + list(dict.fromkeys(df_top3["Sector_Name"].tolist()))
    with c_sec:
        sel_sector = st.selectbox("🏛️ Filter by Sector", sector_names, index=0, key="top3_sector_filter")
    with c_stk:
        stk_search = st.text_input("🔍 Search Heavyweight Stock", "", placeholder="e.g. HDFCBANK, INFY, RELIANCE", key="top3_stock_search").strip().upper()

    view_df = df_top3.copy()
    if sel_sector != "All 14 Sectors":
        view_df = view_df[view_df["Sector_Name"] == sel_sector]
    if stk_search:
        view_df = view_df[view_df["Symbol"].str.upper().str.contains(stk_search, na=False)]

    # Summary KPIs (Responsive Bento Grid)
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "Sectors Covered", "value": int(view_df["Sector_Name"].nunique()), "color": "#60A5FA"},
            {"label": "Top-3 Heavyweight Slots", "value": int(len(view_df)), "color": "#10B981"},
            {"label": "Unique Constituent Stocks", "value": int(view_df["Symbol"].nunique()), "color": "#F59E0B"},
        ],
        desktop_cols=3,
        mobile_cols=2,
        margin_bottom="12px",
    )

    if view_df.empty:
        st.info("No heavyweight stocks match your current filter.")
        return

    disp_top3 = pd.DataFrame()
    disp_top3["Sector"] = view_df["Sector_Name"]
    disp_top3["Rank"] = view_df["Rank"].map(lambda x: f"#{int(x)}")
    disp_top3["Symbol"] = view_df["Symbol"]
    disp_top3["Est. Weight %"] = view_df["Est_Weight%"]
    disp_top3["LTP (₹)"] = view_df["LTP"]
    disp_top3["Chg %"] = view_df["Chg%"]
    disp_top3["Fib Status"] = view_df["Fib_Status"]
    disp_top3["Primary Setup"] = view_df["Primary_Setup"]
    disp_top3["Target 1 Hit Rate %"] = view_df["Target 1 Hit Rate %"]
    disp_top3["Target 2 Hit Rate %"] = view_df["Target 2 Hit Rate %"]
    disp_top3["Avg R:R (T1 & T2)"] = view_df["Avg R:R (T1 & T2)"]
    disp_top3["Historical Setups"] = view_df["Historical Setups"]
    disp_top3["Target 1 (₹)"] = view_df["Target 1 (₹)"]
    disp_top3["Target 2 (₹)"] = view_df["Target 2 (₹)"]

    fmt_top3 = {
        "Est. Weight %": "{:.2f}%",
        "LTP (₹)": "₹{:,.2f}",
        "Chg %": "{:+.2f}%",
        "Target 1 (₹)": "₹{:,.2f}",
        "Target 2 (₹)": "₹{:,.2f}",
    }
    disp_top3 = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
        disp_top3,
        source_df=view_df,
        currency="₹",
        fmt_dict=fmt_top3,
        col_labels={
            "Aligned_Regime": "30W Regime",
            "Stock_30W_Slope%": "30W Slope %",
            "Stock_30W_SMA": "30W SMA (₹)",
            "Stock_30W_Dist%": "30W Dist %",
        },
    )

    h_tbl = min(720, max(280, 60 + len(disp_top3) * 35))
    st.dataframe(
        disp_top3.style.format(fmt_top3, na_rep="N/A"),
        width="stretch",
        height=h_tbl,
        hide_index=True,
    )

    st.download_button(
        label="📥 Export Sector Top 3 Heavyweights CSV",
        data=disp_top3.to_csv(index=False).encode("utf-8"),
        file_name=f"sector_top3_heavyweights_{datetime.date.today()}.csv",
        mime="text/csv",
        key="dl_sector_top3_csv",
    )


_p7_sections = [
    "📐 Index 13-Category Fib Watchlist",
    "🏛️ Sector Top 3 Heavyweights",
]
_p7_active = st.segmented_control(
    "Page 7 View",
    options=_p7_sections,
    default=_p7_sections[0],
    required=True,
    key="p7_main_seg",
    label_visibility="collapsed",
) or _p7_sections[0]

if _p7_active == _p7_sections[0]:
    _render_tab1_index_categories()
else:
    _render_tab2_sector_top3()

ui_theme.render_mobile_back_to_top_fab("p7-top-anchor", label="↑ Top")
