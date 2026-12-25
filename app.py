"""
NSE F&O Breakout Screener (VAH/VAL, CPR Money Zone, Camarilla Pivots & Bollinger Squeeze)
Streamlit Application
"""

import datetime
import importlib
import inspect
import time
import numpy as np
import pandas as pd
import streamlit as st

import fo_stocks
import screener_engine
import chart_utils
import bollinger_screener
import volume_profile
import quantitative_filters
import mtf_breakout
import fibonacci_engine
import monday_r1_rejection_scanner
import monday_s1_bounce_scanner
import monday_1h_red_followthrough_backtest
import yfinance as yf

importlib.reload(fo_stocks)
importlib.reload(volume_profile)
importlib.reload(bollinger_screener)
importlib.reload(quantitative_filters)
importlib.reload(mtf_breakout)
importlib.reload(fibonacci_engine)
importlib.reload(screener_engine)
importlib.reload(chart_utils)
importlib.reload(monday_r1_rejection_scanner)
importlib.reload(monday_s1_bounce_scanner)
importlib.reload(monday_1h_red_followthrough_backtest)

from fo_stocks import VERIFIED_FO_STOCKS, NIFTY_50, BANK_NIFTY, TOP_30_LIQUID, get_fo_universe
from screener_engine import (
    fetch_universe_data,
    fetch_daily_1y_data,
    fetch_intraday_data,
    apply_screener_filters,
    fetch_and_screen,
    get_single_stock_chart_data
)
from chart_utils import create_breakout_chart
from mtf_breakout import PINE_SCRIPT_V5_CODE
from screener_v2_engine import ensure_decimal_columns
import dual_30w_sma_gatekeeper_engine
importlib.reload(dual_30w_sma_gatekeeper_engine)
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme


def get_width_kw(fn):
    """Seamlessly handles Streamlit's transition from use_container_width=True to width='stretch'"""
    try:
        return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}
    except Exception:
        return {"use_container_width": True}


# Page configuration
st.set_page_config(
    page_title="F&O Breakout & Bollinger Squeeze Screener",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject PWA Progressive Web App headers & Manifest
inject_pwa_headers()

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e222d 0%, #262b36 100%);
        border: 1px solid #363c4e;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-val {
        font-size: 26px;
        font-weight: 700;
        margin-top: 4px;
    }
    .metric-lbl {
        color: #9aa0a6;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stDataFrame,
    [data-testid="stDataFrame"],
    [data-testid="stDataFrameResizable"],
    .stDataFrameGlideDataEditor {
        border-radius: 8px;
        overflow: visible !important;
    }
    /* ========================================================================= */
    /* ENHANCED TABLE SCROLLBARS: BOTH HORIZONTAL & VERTICAL VISIBLE ON HOVER   */
    /* ========================================================================= */
    /* Global scrollbar styling (disables macOS auto-hide overlay behavior) */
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
        transition: background 0.15s ease, box-shadow 0.15s ease !important;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #60A5FA !important;
        box-shadow: 0 0 10px rgba(96, 165, 250, 0.9) !important;
    }
    ::-webkit-scrollbar-corner {
        background: #0F172A !important;
    }

    /* Target Glide Data Grid scroller & Streamlit DataFrame elements */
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


# Sidebar Setup
st.sidebar.title("⚡ Screener Controls")

# Switch to Screener V2.0 Navigation Link
st.sidebar.info("✨ **Looking for Screener V2.0?**\n\nTry the new MTF & Money Zone Screener V2.0:")
try:
    st.sidebar.page_link("pages/1_Screener_V2.py", label="🚀 Launch Screener Architecture V2.0", icon="🎯")
except Exception:
    st.sidebar.markdown("[🚀 **Launch Screener Architecture V2.0**](/Screener_V2)")

# App Launcher & Mobile Install Helper
render_app_launcher_sidebar()
st.sidebar.markdown("---")

# Universe Selection
universe_option = st.sidebar.selectbox(
    "Select Stock Universe",
    ["All F&O (~180 Stocks)", "Nifty 50", "Bank Nifty", "Top 30 Liquid F&O", "Custom Watchlist"],
    index=0
)

all_universe_symbols = get_fo_universe()

if universe_option == "All F&O (~180 Stocks)":
    selected_symbols = all_universe_symbols
elif universe_option == "Nifty 50":
    selected_symbols = NIFTY_50
elif universe_option == "Bank Nifty":
    selected_symbols = BANK_NIFTY
elif universe_option == "Top 30 Liquid F&O":
    selected_symbols = TOP_30_LIQUID
else:
    selected_symbols = st.sidebar.multiselect(
        "Choose Stocks",
        options=all_universe_symbols,
        default=["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN"]
    )

# Timeframe Selection
timeframe = st.sidebar.selectbox("Intraday Candle Timeframe", ["5m", "15m"], index=0)

stage0_cfg_v1 = dual_30w_sma_gatekeeper_engine.render_stage0_sidebar_controls(key_prefix="v1_stage0")

# Proximity Settings
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Proximity Triggers")
high_proximity = st.sidebar.slider(
    "52-Week High Proximity (%)", 
    min_value=90, max_value=99, value=95, step=1,
    help="Default 95% means LTP must be within 5% of the 52-Week High"
) / 100.0

low_proximity = st.sidebar.slider(
    "52-Week Low Proximity (%)", 
    min_value=101, max_value=110, value=105, step=1,
    help="Default 105% means LTP must be within 5% of the 52-Week Low"
) / 100.0

ignore_52w = st.sidebar.checkbox(
    "🔓 Irrespective of 52-Week High/Low (Show All Breakouts)",
    value=False,
    help="When enabled, bypasses the 52-Week High/Low proximity requirement so all valid breakouts across the universe are shown."
)

# Pivot & Money Zone Criteria
st.sidebar.markdown("---")
st.sidebar.subheader("📐 Pivot & Money Zone Criteria")

enable_cpr = st.sidebar.checkbox(
    "Require CPR Filter (Money Zone)",
    value=True,
    help="Bullish Setup: LTP must be above Previous Day CPR Top.\nBearish Setup: LTP must be below Previous Day CPR Bottom."
)

only_narrow_cpr = st.sidebar.checkbox(
    "🎯 Only Narrow Daily CPR (Trending Setup)",
    value=False,
    help="Filter stocks with narrow CPR width, which signals an explosive breakout or high-probability trending session."
)

narrow_cpr_max = st.sidebar.slider(
    "Max Narrow CPR Width (%)",
    min_value=0.10,
    max_value=1.00,
    value=0.35,
    step=0.05,
    help="CPR Width % = |TC - BC| / Pivot * 100.\n🎯 Ultra Narrow: <= 0.15%\n⚡ Narrow: <= 0.35%\nAverage: 0.35% - 0.70%\nWide: > 0.70%"
)

camarilla_mode = st.sidebar.selectbox(
    "Camarilla Pivot Criteria",
    ["None", "H4 / L4 Breakout (Strong)", "H3 / L3 Range Breakout"],
    index=0,
    help="H4/L4: LTP > H4 for Bullish or < L4 for Bearish.\nH3/L3: LTP > H3 for Bullish or < L3 for Bearish."
)

# Bollinger Bands Squeeze & Breakout Filter
st.sidebar.markdown("---")
st.sidebar.subheader("🌀 Bollinger Squeeze & Breakout")

bollinger_filter = st.sidebar.selectbox(
    "Bollinger Bands Filter",
    [
        "None", 
        "Squeeze Breakout (Master Confluence)", 
        "Currently Squeezing (Coil)", 
        "Price Outside Bands (Upper/Lower)"
    ],
    index=0,
    help="Squeeze Breakout: Squeeze in recent sessions + Close pushing beyond Upper/Lower Band."
)

# Quantitative Filters (RVOL & BBW Contraction - Technical Feature Spec)
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Quantitative Filters")

enable_rvol = st.sidebar.checkbox(
    "Enable RVOL Filter",
    value=False,
    help="Filters for stocks experiencing institutional volume anomalies against their 20-day average."
)
rvol_threshold = 1.0
if enable_rvol:
    rvol_threshold = st.sidebar.slider(
        "Minimum RVOL Multiplier",
        min_value=1.0,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help="Filters for volume X times the 20-day average volume."
    )

enable_bbw_squeeze = st.sidebar.checkbox(
    "Require Volatility Contraction",
    value=False,
    help="Checks if Bollinger Bandwidth was tighter than its 20-day average on the prior session (T-1) before the breakout."
)

enable_weekly = st.sidebar.checkbox(
    "Require Weekly Context Alignment",
    value=False,
    help="Section 8: Bullish requires LTP > Weekly VAH & Bullish/Inside Bias. Bearish requires LTP < Weekly VAL & Bearish/Inside Bias."
)

enable_nr7 = st.sidebar.checkbox(
    "Require NR7 Volatility Compression",
    value=False,
    help="Section 5: Filters for stocks where today or yesterday recorded the narrowest daily range of the last 7 sessions."
)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 MTF & Initial Hour (1H) Filters")
enable_mtf = st.sidebar.checkbox(
    "Require MTF Breakout (1H & VWAP)",
    value=False,
    help="Developer Guide MTF Algorithm: Bullish requires 1H Close (10:15) > PDH & LTP > VWAP. Bearish requires 1H Close < PDL & LTP < VWAP."
)
mtf_mode = "Any / Both"
if enable_mtf:
    mtf_mode = st.sidebar.selectbox(
        "MTF Filter Direction",
        ["Any / Both", "Bullish (1H > PDH & Above VWAP)", "Bearish (1H < PDL & Below VWAP)"],
        index=0
    )

h1_filter = st.sidebar.selectbox(
    "Initial Hour (1H) Breakout / Break-in",
    [
        "All / Off",
        # Option A: 1H Close vs Prev 1H Close
        "Option A: Breakout > Prev 1H (Bullish)",
        "Option A: Breakdown < Prev 1H (Bearish)",
        "Option A: Break-in (Inside Prev 1H)",
        # Option B: Live Price vs 1H Close
        "Option B: Price > 1H Close (Bullish)",
        "Option B: Price < 1H Close (Bearish)",
        "Option B: Break-in (Failed 1H Close Breakout)",
        # Option C: 1H Range (Initial Balance High/Low)
        "Option C: Range Breakout > 1H High (Bullish)",
        "Option C: Range Breakdown < 1H Low (Bearish)",
        "Option C: Range Break-in (Failed Breakout / Re-entered Range)"
    ],
    index=0,
    help="Select Option A (1H Close vs Prev 1H Close), Option B (Live Price vs 1H Close), or Option C (Initial Balance 1H Range Breakout or Break-in)."
)

# Fibonacci Retracement Engine (Section 4)
st.sidebar.markdown("---")
st.sidebar.subheader("📐 Fibonacci Retracement Engine")
fib_tf = st.sidebar.selectbox(
    "Fibonacci Timeframe Context",
    ["1-Hour (Macro)", "15-Minute (Micro)"],
    index=0,
    help="Section 4.1: 1-Hour Swings (Macro Context, 20-30 hourly candles) for major support/resistance, or 15-Minute Swings (Micro Context, 2.5 hours) for intraday pullback execution."
)

fib_filter = st.sidebar.selectbox(
    "Fibonacci Confluence Filter",
    [
        "All / Off",
        "⭐ Golden Pocket (0.618) Confluence (High Probability)",
        "🟡 At Golden Pocket (0.618 ±0.5%)",
        "🚀 Beyond Swing Extreme (Targets 1 & 2 In Play)",
        "⚡ Pullback in Golden Zone (0.50 - 0.618)"
    ],
    index=0,
    help="Section 4.2: High Probability setups when a 1-Hour Break-in (Option C) occurs at Fib 0.618 level, or filter by Golden Pocket testing."
)

# Auto-refresh
st.sidebar.markdown("---")
st.sidebar.subheader("🔄 Live Refresh")
auto_refresh = st.sidebar.selectbox("Auto Refresh Interval", ["Off", "30 Seconds", "60 Seconds", "120 Seconds"], index=0)

# Refresh Buttons
c_scan1, c_scan2 = st.sidebar.columns([3, 1])
with c_scan1:
    refresh_clicked = st.button("🔄 Scan Now", **get_width_kw(st.button))
with c_scan2:
    hard_reset = st.button("⚡ Reset", help="Hard reset all caches including 1Y Daily data")

# Two-tier optimized caching:
# 1. Daily 1-year data cached for 2 hours (historical bars don't change intraday)
# 2. Intraday 5-day data cached for 120 seconds
@st.cache_data(ttl=7200, show_spinner=False)
def get_daily_1y_data_cached_v1(syms):
    return fetch_daily_1y_data(syms)

@st.cache_data(ttl=120, show_spinner=False)
def get_intraday_data_cached_v1(syms, tf):
    return fetch_intraday_data(syms, timeframe=tf)

@st.cache_data(ttl=120, show_spinner=False)
def get_cached_raw_data(syms, tf):
    d_1y = get_daily_1y_data_cached_v1(syms)
    d_intra = get_intraday_data_cached_v1(syms, tf)
    return fetch_universe_data(syms, timeframe=tf, df_1y=d_1y, df_intraday=d_intra)


# Header & Market Status (Explicitly in Indian Standard Time - IST)
try:
    from zoneinfo import ZoneInfo
    ist_tz = ZoneInfo("Asia/Kolkata")
    now_ist = datetime.datetime.now(ist_tz)
except Exception:
    import pytz
    ist_tz = pytz.timezone("Asia/Kolkata")
    now_ist = datetime.datetime.now(ist_tz)

market_open = (
    now_ist.weekday() < 5 and 
    datetime.time(9, 15) <= now_ist.time() <= datetime.time(15, 30)
)

col_title, col_time = st.columns([3, 1])
with col_title:
    st.title("📈 F&O Breakout & Volatility Screener")
    st.caption("Strategy: Volume Profile (VAH/VAL) + CPR Money Zone + Camarilla + Bollinger Bands Squeeze + MTF Breakout")

with col_time:
    status_color = "#00E676" if market_open else "#FF9100"
    status_text = "🟢 MARKET LIVE" if market_open else "🟠 MARKET CLOSED"
    st.markdown(f"""
        <div style="text-align: right; padding-top: 10px;">
            <span style="font-weight: 700; color: {status_color}; font-size: 15px;">{status_text}</span><br>
            <span style="color: #9aa0a6; font-size: 13px;">IST Time: {now_ist.strftime('%d-%b-%Y %H:%M:%S')}</span>
        </div>
    """, unsafe_allow_html=True)

# Execute Screening with progress feedback
if refresh_clicked:
    get_intraday_data_cached_v1.clear()
    get_cached_raw_data.clear()

if hard_reset:
    st.cache_data.clear()

ui_theme.render_top_anchor("sv1-top-anchor")
_v1_skel = st.empty()
with _v1_skel.container():
    ui_theme.render_skeleton_cards(
        count=6,
        cols=3,
        height_px=84,
        caption=f"Fetching market data for {len(selected_symbols)} F&O stocks...",
    )
master_df, base_meta = get_cached_raw_data(selected_symbols, timeframe)
_v1_skel.empty()
if "intraday_cache" in base_meta:
    st.session_state["intraday_cache_v1"] = base_meta["intraday_cache"]
if "daily_cache" in base_meta:
    st.session_state["daily_cache_v1"] = base_meta["daily_cache"]

if master_df.empty:
    st.warning("⚠️ No data was returned. Please verify your connection or refresh.")
    st.stop()

if dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg_v1["primary_regime"]) != "OFF":
    s0_gates_v1 = dual_30w_sma_gatekeeper_engine.get_or_compute_sector_30w_gates(
        require_slope=stage0_cfg_v1["require_slope"],
        slope_threshold_pct=stage0_cfg_v1["slope_threshold_pct"],
    )
    master_df, s0_stats_v1 = dual_30w_sma_gatekeeper_engine.filter_dataframe_by_stage0(
        master_df,
        daily_cache=base_meta.get("daily_cache", {}),
        sector_gates=s0_gates_v1,
        primary_regime=stage0_cfg_v1["primary_regime"],
        strict_sector_stock_align=stage0_cfg_v1["strict_align"],
        require_slope=stage0_cfg_v1["require_slope"],
        slope_threshold_pct=stage0_cfg_v1["slope_threshold_pct"],
        bypass_30w_early_dist=stage0_cfg_v1["bypass_early_dist"],
    )
    if master_df.empty:
        st.warning(
            f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_v1['primary_regime']}):** "
            "No symbols passed both Sector & Stock 30W SMA criteria. Switch Primary Regime to `Off (Show All Stocks)` in the sidebar to view unfiltered stocks."
        )
        st.stop()
    st.info(
        f"🛡️ **Stage 0 Dual 30-Week SMA Gatekeeper ({stage0_cfg_v1['primary_regime']}):** "
        f"**{s0_stats_v1['passed_count']}** / {s0_stats_v1['input_count']} stocks passed 30W alignment "
        f"(Sector skips: `{s0_stats_v1['skipped_0a']}`, Stock skips: `{s0_stats_v1['skipped_0b']}`)."
    )

v1_breadth = dual_30w_sma_gatekeeper_engine.compute_market_breadth_throttle(base_meta.get("daily_cache", {}))
dual_30w_sma_gatekeeper_engine.render_market_pulse_banner(v1_breadth)

# Instant in-memory filter execution (< 1ms)
all_df, bull_df, bear_df, meta = apply_screener_filters(
    master_df,
    base_meta,
    high_proximity_pct=high_proximity,
    low_proximity_pct=low_proximity,
    ignore_52w=ignore_52w,
    h1_close_filter=h1_filter,
    enable_cpr_filter=enable_cpr,
    only_narrow_cpr=only_narrow_cpr,
    narrow_cpr_max_pct=narrow_cpr_max,
    camarilla_filter=camarilla_mode,
    bollinger_filter=bollinger_filter,
    enable_rvol=enable_rvol,
    rvol_threshold=rvol_threshold,
    enable_bbw_squeeze=enable_bbw_squeeze,
    enable_weekly_filter=enable_weekly,
    enable_nr7_filter=enable_nr7,
    enable_mtf_filter=enable_mtf,
    mtf_mode=mtf_mode,
    fib_filter=fib_filter,
    fib_timeframe=fib_tf
)

# Extract squeezing & MTF stocks
_s0_v1_dir_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_cfg_v1["primary_regime"])
if _s0_v1_dir_bias == "BULL":
    bear_df = bear_df.iloc[0:0].copy()
elif _s0_v1_dir_bias == "BEAR":
    bull_df = bull_df.iloc[0:0].copy()

squeeze_df = all_df[all_df["BB_Is_Squeezing"]].sort_values(by="BB_Bandwidth%", ascending=True).copy()
mtf_bull_df = pd.DataFrame() if _s0_v1_dir_bias == "BEAR" else all_df[all_df["MTF_Bullish"]].sort_values(by="Dist_VWAP%", ascending=False).copy()
mtf_bear_df = pd.DataFrame() if _s0_v1_dir_bias == "BULL" else all_df[all_df["MTF_Bearish"]].sort_values(by="Dist_VWAP%", ascending=True).copy()
mtf_total_count = len(mtf_bull_df) + len(mtf_bear_df)

# Top Hero KPI Row (4 Clean Primary Metrics)
ref_d = meta.get("ref_date", "N/A")
live_d = meta.get("live_date", "N/A")
ui_theme.render_bento_kpi_grid(
    [
        {"label": "Total Scanned", "value": meta.get("total_scanned", 0), "color": "#64B5F6"},
        {"label": "Bullish Breakouts", "value": meta.get("bullish_count", 0), "color": "#00E676"},
        {"label": "Bearish Breakdowns", "value": meta.get("bearish_count", 0), "color": "#FF5252"},
        {"label": "Active Session", "value": live_d, "sub": f"Ref: {ref_d}", "color": "#00E676", "val_style": "font-size: 1.05rem;"},
    ],
    desktop_cols=4,
    mobile_cols=2,
    margin_bottom="10px",
)

with st.expander("📊 More Volatility, MTF & Fib Counts (8 Metrics)", expanded=False):
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "BB Squeezing (Coil)", "value": len(squeeze_df), "color": "#AB47BC"},
            {"label": "Tomorrow Narrow CPR", "value": meta.get("next_narrow_cpr_count", 0), "color": "#FFB300"},
            {"label": "🎯 MTF Bullish", "value": meta.get("mtf_bull_count", 0), "color": "#00E676", "accent": "#00E676"},
            {"label": "🎯 MTF Bearish", "value": meta.get("mtf_bear_count", 0), "color": "#FF5252", "accent": "#FF5252"},
        ],
        desktop_cols=4,
        mobile_cols=2,
        margin_bottom="8px",
    )
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "🔥 High RVOL (≥ 1.5x)", "value": meta.get("rvol_pass_count", 0), "color": "#FFA726", "accent": "#FFA726"},
            {"label": "⚡ Prior BBW Contract", "value": meta.get("bbw_contract_count", 0), "color": "#29B6F6", "accent": "#29B6F6"},
            {"label": "📦 NR7 Coiled", "value": meta.get("nr7_count", 0), "color": "#AB47BC", "accent": "#AB47BC"},
            {"label": "⭐ Golden Pocket", "value": meta.get("fib_gp_confluence_count", 0), "color": "#FFD54F", "accent": "#FFD54F"},
        ],
        desktop_cols=4,
        mobile_cols=2,
        margin_bottom="4px",
    )

_s0_app_lbls = {
    "Aligned_Regime": "30W Regime",
    "Stock_30W_Slope%": "30W Slope %",
    "Stock_30W_SMA": "30W SMA (₹)",
    "Stock_30W_Dist%": "30W Dist %",
}
_v1_bar1, _v1_bar2 = st.columns([1.4, 2.2], gap="small")
with _v1_bar1:
    sv1_view_mode = st.selectbox(
        "Table / Mobile View",
        options=["📊 Full Table", "📋 Compact (6 Cols)", "📱 Signal Cards"],
        index=0,
        key="sv1_view_mode",
        help="Switch between full tables, 6-column compact tables, or responsive Signal Cards on mobile.",
    )
with _v1_bar2:
    sv1_quick_search = st.text_input(
        "Quick Ticker Filter",
        value="",
        placeholder="🔍 Filter ticker (e.g. RELIANCE, SBIN)...",
        key="sv1_quick_search",
    ).strip().upper()

if sv1_quick_search:
    if not all_df.empty:
        all_df = all_df[all_df["Symbol"].astype(str).str.upper().str.contains(sv1_quick_search, na=False)].copy()
    if not bull_df.empty:
        bull_df = bull_df[bull_df["Symbol"].astype(str).str.upper().str.contains(sv1_quick_search, na=False)].copy()
    if not bear_df.empty:
        bear_df = bear_df[bear_df["Symbol"].astype(str).str.upper().str.contains(sv1_quick_search, na=False)].copy()
    if not squeeze_df.empty:
        squeeze_df = squeeze_df[squeeze_df["Symbol"].astype(str).str.upper().str.contains(sv1_quick_search, na=False)].copy()
    if not mtf_bull_df.empty:
        mtf_bull_df = mtf_bull_df[mtf_bull_df["Symbol"].astype(str).str.upper().str.contains(sv1_quick_search, na=False)].copy()
    if not mtf_bear_df.empty:
        mtf_bear_df = mtf_bear_df[mtf_bear_df["Symbol"].astype(str).str.upper().str.contains(sv1_quick_search, na=False)].copy()
    mtf_total_count = len(mtf_bull_df) + len(mtf_bear_df)

# Main Navigation Tabs (Short Clean Labels)
tab1, tab2, tab_mtf, tab_fib, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    f"🚀 Bullish ({len(bull_df)})",
    f"🔻 Bearish ({len(bear_df)})",
    f"🎯 MTF ({mtf_total_count})",
    f"📐 Fib ({meta.get('fib_gp_confluence_count', 0)})",
    f"🔮 Money Zone ({meta.get('next_narrow_cpr_count', 0)})",
    f"🌀 Squeeze ({len(squeeze_df)})",
    "📈 Chart",
    f"📋 All ({len(all_df)})",
    "ℹ️ Guide"
])

# ----------------- TAB 1: BULLISH BREAKOUTS -----------------
with tab1:
    cpr_rule_txt = "✅ **CPR Money Zone:** `LTP > PD_CPR_Top`" if enable_cpr else "⚪ CPR Money Zone filter is optional/off"
    narrow_rule_txt = f"✅ **Narrow CPR Filter:** Active (≤ {narrow_cpr_max:.2f}%)" if only_narrow_cpr else "⚪ Narrow CPR filter is optional/off"
    rvol_rule_txt = f"✅ **RVOL Filter:** Active (≥ {rvol_threshold:.1f}x)" if enable_rvol else "⚪ RVOL filter is optional/off"
    bbw_rule_txt = "✅ **BBW Contraction:** Required on T-1" if enable_bbw_squeeze else "⚪ BBW Contraction is optional/off"
    weekly_rule_txt = "✅ **Weekly Structure Alignment:** `LTP > W_VAH` & Bullish/Inside Bias" if enable_weekly else "⚪ Weekly structure filter is optional/off"
    nr7_rule_txt = "✅ **NR7 Volatility Compression:** Required on T-1 or T0" if enable_nr7 else "⚪ NR7 compression filter is optional/off"
    cam_rule_txt = f"✅ **Camarilla:** Active ({camarilla_mode})" if camarilla_mode != "None" else "⚪ Camarilla filter is optional/off"
    bb_rule_txt = f"✅ **Bollinger Filter:** Active ({bollinger_filter})" if bollinger_filter != "None" else "⚪ Bollinger filter is optional/off"
    mtf_rule_txt = f"✅ **MTF Breakout Filter:** Active ({mtf_mode})" if enable_mtf else "⚪ MTF Breakout filter is optional/off"

    with st.popover("ℹ️ Bullish Setup Rules"):
        st.markdown(f"""
        1. **Value Area Breakout:** `LTP > PD_VAH`
        2. **52W High Proximity:** `LTP >= 52W_High * {int(high_proximity*100)}%`
        3. {cpr_rule_txt}
        4. {narrow_rule_txt}
        5. {rvol_rule_txt}
        6. {bbw_rule_txt}
        7. {weekly_rule_txt}
        8. {nr7_rule_txt}
        9. {cam_rule_txt}
        10. {bb_rule_txt}
        11. {mtf_rule_txt}
        """)
    
    if bull_df.empty:
        st.info("ℹ️ No F&O stocks currently meet all active Bullish Breakout criteria. Watch for emerging breakouts above yesterday's VAH, CPR, and Bollinger Bands.")
    else:
        st.success(f"🎯 Found **{len(bull_df)}** Bullish Breakout candidate(s)!")
        
        f_0618 = "Fib_0618" if "1-Hour" in fib_tf else "Micro_Fib_0618"
        f_t1 = "Fib_Target_1" if "1-Hour" in fib_tf else "Micro_Fib_Target_1"
        f_t2 = "Fib_Target_2" if "1-Hour" in fib_tf else "Micro_Fib_Target_2"
        f_stat = "Fib_Status" if "1-Hour" in fib_tf else "Micro_Fib_Status"

        display_bull = bull_df[[
            "Symbol", "LTP", "Chg%", "MTF_Signal", "First_1H_Close", 
            f_t1, f_t2, f_0618, f_stat,
            "RVOL", "BBW_Contract_Status", "NR7_Status", "W_CPR_Bias", "W_VAH", "Dist_W_VAH%", 
            "PD_VAH", "Dist_VAH%", "52W_High", "Dist_52W_High%", 
            "CPR_Status", "CPR_Type", "PD_CPR_Width%", "PD_CPR_Top", "Cam_Status", "BB_Status", "BB_Bandwidth%", "PD_POC"
        ]].copy()
        
        display_bull = display_bull.rename(columns={
            "LTP": "LTP (₹)",
            "Chg%": "Day Chg %",
            "MTF_Signal": "MTF Signal",
            "First_1H_Close": "1H Close (10:15) ₹",
            f_t1: "Target 1 [-0.272] (₹)",
            f_t2: "Target 2 [-0.618] (₹)",
            f_0618: "0.618 Golden Pocket (₹)",
            f_stat: "Fibonacci Status",
            "RVOL": "RVOL (20D)",
            "BBW_Contract_Status": "BBW Contraction",
            "NR7_Status": "NR7 Status",
            "W_CPR_Bias": "Weekly Bias",
            "W_VAH": "Weekly VAH (₹)",
            "Dist_W_VAH%": "% vs W_VAH",
            "PD_VAH": "Yesterday VAH (₹)",
            "Dist_VAH%": "% Above VAH",
            "52W_High": "52W High (₹)",
            "Dist_52W_High%": "% From 52W High",
            "CPR_Status": "CPR Money Zone",
            "CPR_Type": "CPR Width Type",
            "PD_CPR_Width%": "CPR Width %",
            "PD_CPR_Top": "CPR Top (₹)",
            "Cam_Status": "Camarilla Status",
            "BB_Status": "Bollinger Bands Status",
            "BB_Bandwidth%": "BB Bandwidth %",
            "PD_POC": "Yesterday POC (₹)"
        })
        
        _s0_app_lbls = {
            "Aligned_Regime": "30W Regime",
            "Stock_30W_Slope%": "30W Slope %",
            "Stock_30W_SMA": "30W SMA (₹)",
            "Stock_30W_Dist%": "30W Dist %",
        }
        _bull_fmt = {
            "LTP (₹)": "₹{:.2f}",
            "Day Chg %": "{:+.2f}%",
            "1H Close (10:15) ₹": "₹{:.2f}",
            "Target 1 [-0.272] (₹)": "₹{:.2f}",
            "Target 2 [-0.618] (₹)": "₹{:.2f}",
            "0.618 Golden Pocket (₹)": "₹{:.2f}",
            "RVOL (20D)": "{:.2f}x",
            "Weekly VAH (₹)": "₹{:.2f}",
            "% vs W_VAH": "{:+.2f}%",
            "Yesterday VAH (₹)": "₹{:.2f}",
            "% Above VAH": "+{:.2f}%",
            "52W High (₹)": "₹{:.2f}",
            "% From 52W High": "{:+.2f}%",
            "CPR Width %": "{:.3f}%",
            "CPR Top (₹)": "₹{:.2f}",
            "BB Bandwidth %": "{:.2f}%",
            "Yesterday POC (₹)": "₹{:.2f}"
        }
        display_bull = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            display_bull, source_df=bull_df, currency="₹", fmt_dict=_bull_fmt, col_labels=_s0_app_lbls,
        )

        styler = display_bull.style.format(_bull_fmt, na_rep="—")
        
        style_fn = getattr(styler, "map", getattr(styler, "applymap", None))
        if style_fn:
            styler = style_fn(
                lambda v: "color: #00E676; font-weight: bold;", 
                subset=["% Above VAH", "% From 52W High"]
            )
        
        h_bull = min(500, max(260, 55 + len(display_bull) * 36))
        if sv1_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(bull_df, max_cards=25)
        elif sv1_view_mode == "📋 Compact (6 Cols)":
            _b_cols = [c for c in ["Symbol", "LTP (₹)", "30W Regime", "30W Slope %", "MTF Signal", "Target 1 [-0.272] (₹)"] if c in display_bull.columns]
            st.dataframe(
                display_bull[_b_cols].style.format({k: v for k, v in _bull_fmt.items() if k in _b_cols}, na_rep="—"),
                **get_width_kw(st.dataframe),
                height=h_bull,
                hide_index=True
            )
        else:
            st.dataframe(
                styler,
                **get_width_kw(st.dataframe),
                height=h_bull,
                hide_index=True
            )


# ----------------- TAB 2: BEARISH BREAKDOWNS -----------------
with tab2:
    cpr_rule_txt = "✅ **CPR Money Zone:** `LTP < PD_CPR_Bottom`" if enable_cpr else "⚪ CPR Money Zone filter is optional/off"
    narrow_rule_txt = f"✅ **Narrow CPR Filter:** Active (≤ {narrow_cpr_max:.2f}%)" if only_narrow_cpr else "⚪ Narrow CPR filter is optional/off"
    rvol_rule_txt = f"✅ **RVOL Filter:** Active (≥ {rvol_threshold:.1f}x)" if enable_rvol else "⚪ RVOL filter is optional/off"
    bbw_rule_txt = "✅ **BBW Contraction:** Required on T-1" if enable_bbw_squeeze else "⚪ BBW Contraction is optional/off"
    weekly_rule_txt = "✅ **Weekly Structure Alignment:** `LTP < W_VAL` & Bearish/Inside Bias" if enable_weekly else "⚪ Weekly structure filter is optional/off"
    nr7_rule_txt = "✅ **NR7 Volatility Compression:** Required on T-1 or T0" if enable_nr7 else "⚪ NR7 compression filter is optional/off"
    cam_rule_txt = f"✅ **Camarilla:** Active ({camarilla_mode})" if camarilla_mode != "None" else "⚪ Camarilla filter is optional/off"
    bb_rule_txt = f"✅ **Bollinger Filter:** Active ({bollinger_filter})" if bollinger_filter != "None" else "⚪ Bollinger filter is optional/off"
    mtf_rule_txt = f"✅ **MTF Breakout Filter:** Active ({mtf_mode})" if enable_mtf else "⚪ MTF Breakout filter is optional/off"

    with st.popover("ℹ️ Bearish Setup Rules"):
        st.markdown(f"""
        1. **Value Area Breakdown:** `LTP < PD_VAL`
        2. **52W Low Proximity:** `LTP <= 52W_Low * {int(low_proximity*100)}%`
        3. {cpr_rule_txt}
        4. {narrow_rule_txt}
        5. {rvol_rule_txt}
        6. {bbw_rule_txt}
        7. {weekly_rule_txt}
        8. {nr7_rule_txt}
        9. {cam_rule_txt}
        10. {bb_rule_txt}
        11. {mtf_rule_txt}
        """)
    
    if bear_df.empty:
        st.info("ℹ️ No F&O stocks currently meet all active Bearish Breakdown criteria.")
    else:
        st.error(f"🔻 Found **{len(bear_df)}** Bearish Breakdown candidate(s)!")
        
        f_0618 = "Fib_0618" if "1-Hour" in fib_tf else "Micro_Fib_0618"
        f_t1 = "Fib_Target_1" if "1-Hour" in fib_tf else "Micro_Fib_Target_1"
        f_t2 = "Fib_Target_2" if "1-Hour" in fib_tf else "Micro_Fib_Target_2"
        f_stat = "Fib_Status" if "1-Hour" in fib_tf else "Micro_Fib_Status"

        display_bear = bear_df[[
            "Symbol", "LTP", "Chg%", "MTF_Signal", "First_1H_Close", 
            f_t1, f_t2, f_0618, f_stat,
            "RVOL", "BBW_Contract_Status", "NR7_Status", "W_CPR_Bias", "W_VAL", "Dist_W_VAL%",
            "PD_VAL", "Dist_VAL%", "52W_Low", "Dist_52W_Low%", 
            "CPR_Status", "CPR_Type", "PD_CPR_Width%", "PD_CPR_Bottom", "Cam_Status", "BB_Status", "BB_Bandwidth%", "PD_POC"
        ]].copy()
        
        display_bear = display_bear.rename(columns={
            "LTP": "LTP (₹)",
            "Chg%": "Day Chg %",
            "MTF_Signal": "MTF Signal",
            "First_1H_Close": "1H Close (10:15) ₹",
            f_t1: "Target 1 [-0.272] (₹)",
            f_t2: "Target 2 [-0.618] (₹)",
            f_0618: "0.618 Golden Pocket (₹)",
            f_stat: "Fibonacci Status",
            "RVOL": "RVOL (20D)",
            "BBW_Contract_Status": "BBW Contraction",
            "NR7_Status": "NR7 Status",
            "W_CPR_Bias": "Weekly Bias",
            "W_VAL": "Weekly VAL (₹)",
            "Dist_W_VAL%": "% vs W_VAL",
            "PD_VAL": "Yesterday VAL (₹)",
            "Dist_VAL%": "% Below VAL",
            "52W_Low": "52W Low (₹)",
            "Dist_52W_Low%": "% From 52W Low",
            "CPR_Status": "CPR Money Zone",
            "CPR_Type": "CPR Width Type",
            "PD_CPR_Width%": "CPR Width %",
            "PD_CPR_Bottom": "CPR Bottom (₹)",
            "Cam_Status": "Camarilla Status",
            "BB_Status": "Bollinger Bands Status",
            "BB_Bandwidth%": "BB Bandwidth %",
            "PD_POC": "Yesterday POC (₹)"
        })
        
        _bear_fmt = {
            "LTP (₹)": "₹{:.2f}",
            "Day Chg %": "{:+.2f}%",
            "1H Close (10:15) ₹": "₹{:.2f}",
            "Target 1 [-0.272] (₹)": "₹{:.2f}",
            "Target 2 [-0.618] (₹)": "₹{:.2f}",
            "0.618 Golden Pocket (₹)": "₹{:.2f}",
            "RVOL (20D)": "{:.2f}x",
            "Weekly VAL (₹)": "₹{:.2f}",
            "% vs W_VAL": "{:+.2f}%",
            "Yesterday VAL (₹)": "₹{:.2f}",
            "% Below VAL": "{:.2f}%",
            "52W Low (₹)": "₹{:.2f}",
            "% From 52W Low": "{:+.2f}%",
            "CPR Width %": "{:.3f}%",
            "CPR Bottom (₹)": "₹{:.2f}",
            "BB Bandwidth %": "{:.2f}%",
            "Yesterday POC (₹)": "₹{:.2f}"
        }
        display_bear = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            display_bear, source_df=bear_df, currency="₹", fmt_dict=_bear_fmt, col_labels=_s0_app_lbls,
        )

        styler = display_bear.style.format(_bear_fmt, na_rep="N/A")
        
        style_fn = getattr(styler, "map", getattr(styler, "applymap", None))
        if style_fn:
            styler = style_fn(
                lambda v: "color: #FF5252; font-weight: bold;", 
                subset=["% Below VAL", "% From 52W Low"]
            )
        
        h_bear = min(500, max(260, 55 + len(display_bear) * 36))
        st.dataframe(
            styler,
            **get_width_kw(st.dataframe),
            height=h_bear,
            hide_index=True
        )


# ----------------- TAB MTF: MULTI-TIMEFRAME BREAKOUT STRATEGY -----------------
with tab_mtf:
    st.subheader("🎯 Multi-Timeframe (MTF) Breakout Strategy")
    st.caption("First-Hour (10:15 AM IST) Closes vs Daily PDH/PDL + 15-Minute Daily Anchored VWAP")

    st.markdown(r"""
    > **Multi-Timeframe Architecture:**
    > 1. **Daily Timeframe:** Captures Previous Day High (PDH) and Previous Day Low (PDL) shifted by 1 to prevent lookahead bias.
    > 2. **1-Hour Timeframe:** Captures the closing price of the first 60 minutes (4th 15-minute candle at **10:15 AM IST**) $\rightarrow \text{First\_1H\_Close}$.
    > 3. **15-Minute Timeframe:** Calculates institutional Daily Anchored VWAP ($\frac{\text{High} + \text{Low} + \text{Close}}{3}$).
    > 
    > * 🟢 **Bullish Breakout:** $\text{First\_1H\_Close} > \text{PDH}$ **AND** $\text{Current 15m Close} > \text{VWAP}$
    > * 🔴 **Bearish Breakdown:** $\text{First\_1H\_Close} < \text{PDL}$ **AND** $\text{Current 15m Close} < \text{VWAP}$
    """)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown(f"#### 🚀 Bullish MTF Breakouts ({len(mtf_bull_df)})")
        if mtf_bull_df.empty:
            st.info("ℹ️ No stocks currently have a First-Hour close above PDH while holding above intraday VWAP.")
        else:
            display_m_bull = mtf_bull_df[[
                "Symbol", "LTP", "Chg%", "First_1H_Close", "PDH", "VWAP", "Dist_VWAP%", "MTF_1H_Status", "MTF_VWAP_Status"
            ]].copy().rename(columns={
                "LTP": "LTP (₹)",
                "Chg%": "Day Chg %",
                "First_1H_Close": "1H Close (10:15) ₹",
                "PDH": "Prev Day High ₹",
                "VWAP": "15m VWAP ₹",
                "Dist_VWAP%": "% vs VWAP",
                "MTF_1H_Status": "1H Status",
                "MTF_VWAP_Status": "VWAP Status"
            })
            _mb_fmt = {
                "LTP (₹)": "₹{:.2f}",
                "Day Chg %": "{:+.2f}%",
                "1H Close (10:15) ₹": "₹{:.2f}",
                "Prev Day High ₹": "₹{:.2f}",
                "15m VWAP ₹": "₹{:.2f}",
                "% vs VWAP": "{:+.2f}%"
            }
            display_m_bull = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                display_m_bull, source_df=mtf_bull_df, currency="₹", fmt_dict=_mb_fmt, col_labels=_s0_app_lbls,
            )
            h_mbull = min(460, max(250, 55 + len(display_m_bull) * 36))
            st.dataframe(
                display_m_bull.style.format(_mb_fmt, na_rep="N/A"),
                **get_width_kw(st.dataframe),
                height=h_mbull,
                hide_index=True
            )

    with col_m2:
        st.markdown(f"#### 🔻 Bearish MTF Breakdowns ({len(mtf_bear_df)})")
        if mtf_bear_df.empty:
            st.info("ℹ️ No stocks currently have a First-Hour close below PDL while holding below intraday VWAP.")
        else:
            display_m_bear = mtf_bear_df[[
                "Symbol", "LTP", "Chg%", "First_1H_Close", "PDL", "VWAP", "Dist_VWAP%", "MTF_1H_Status", "MTF_VWAP_Status"
            ]].copy().rename(columns={
                "LTP": "LTP (₹)",
                "Chg%": "Day Chg %",
                "First_1H_Close": "1H Close (10:15) ₹",
                "PDL": "Prev Day Low ₹",
                "VWAP": "15m VWAP ₹",
                "Dist_VWAP%": "% vs VWAP",
                "MTF_1H_Status": "1H Status",
                "MTF_VWAP_Status": "VWAP Status"
            })
            _mbear_fmt = {
                "LTP (₹)": "₹{:.2f}",
                "Day Chg %": "{:+.2f}%",
                "1H Close (10:15) ₹": "₹{:.2f}",
                "Prev Day Low ₹": "₹{:.2f}",
                "15m VWAP ₹": "₹{:.2f}",
                "% vs VWAP": "{:+.2f}%"
            }
            display_m_bear = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                display_m_bear, source_df=mtf_bear_df, currency="₹", fmt_dict=_mbear_fmt, col_labels=_s0_app_lbls,
            )
            h_mbear = min(460, max(250, 55 + len(display_m_bear) * 36))
            st.dataframe(
                display_m_bear.style.format(_mbear_fmt, na_rep="N/A"),
                **get_width_kw(st.dataframe),
                height=h_mbear,
                hide_index=True
            )

    # All Stocks MTF Status Monitor Table
    st.markdown("#### 📋 All Stocks — MTF & Initial Hour (1H) Status Monitor (Options A, B & C)")
    display_mtf_all = all_df[[
        "Symbol", "LTP", "Chg%", "MTF_Signal", "Opt_A_Status", "Prev_1H_Close", "Curr_1H_Close", 
        "Opt_B_Status", "Opt_C_Status", "Curr_1H_High", "Curr_1H_Low", "VWAP", "Dist_VWAP%"
    ]].copy().rename(columns={
        "LTP": "LTP (₹)",
        "Chg%": "Day Chg %",
        "MTF_Signal": "MTF Signal",
        "Opt_A_Status": "Option A (1H vs Prev 1H)",
        "Prev_1H_Close": "Prev 1H Close ₹",
        "Curr_1H_Close": "Today 1H Close ₹",
        "Opt_B_Status": "Option B (Live vs 1H Close)",
        "Opt_C_Status": "Option C (1H Range IB)",
        "Curr_1H_High": "1H High ₹",
        "Curr_1H_Low": "1H Low ₹",
        "VWAP": "VWAP ₹",
        "Dist_VWAP%": "% vs VWAP"
    })
    _mtf_all_fmt = {
        "LTP (₹)": "₹{:.2f}",
        "Day Chg %": "{:+.2f}%",
        "Prev 1H Close ₹": "₹{:.2f}",
        "Today 1H Close ₹": "₹{:.2f}",
        "1H High ₹": "₹{:.2f}",
        "1H Low ₹": "₹{:.2f}",
        "VWAP ₹": "₹{:.2f}",
        "% vs VWAP": "{:+.2f}%"
    }
    display_mtf_all = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
        display_mtf_all, source_df=all_df, currency="₹", fmt_dict=_mtf_all_fmt, col_labels=_s0_app_lbls,
    )
    h_mtf_all = min(520, max(280, 55 + len(display_mtf_all) * 36))
    st.dataframe(
        display_mtf_all.style.format(_mtf_all_fmt, na_rep="N/A"),
        **get_width_kw(st.dataframe),
        height=h_mtf_all,
        hide_index=True
    )

    with st.expander("📜 TradingView Pine Script (v5) Code & Integration Guide"):
        st.markdown("""
        Copy and paste this script directly into **TradingView Pine Editor (v5)** to display the MTF Breakout indicators and VWAP overlays on your 15-minute charts:
        """)
        st.code(PINE_SCRIPT_V5_CODE, language="pinescript")


# ----------------- TAB FIB: FIBONACCI RETRACEMENT & AUTOMATED TARGETS -----------------
with tab_fib:
    st.subheader("📐 Fibonacci Retracement Engine & Automated Targets")
    st.caption(f"Context: **{fib_tf}** &bull; Fractal Swings (5-Bar) &bull; Golden Pocket (0.618) Confluence &bull; Inverse Targets (-0.272 and -0.618)")

    st.markdown(r"""
    > **Fibonacci Retracement Architecture (Section 4):**
    > 1. **Timeframe Context:** Uses 5-bar fractal pivot points. **1-Hour Swings** (Macro Context, 20-30 hourly candles) capture major structural support/resistance. **15-Minute Swings** (Micro Context, 2.5 hours) capture intraday pullbacks.
    > 2. **The Golden Pocket (0.618):** Systemic flag for **High Probability** setups when a 1-Hour Break-in (Option C) occurs at the `Fib_0.618` level of the swing.
    > 3. **Automated Targets:** Inverse extensions **Target 1 (-0.272)** and **Target 2 (-0.618)** calculated automatically from active swing points.
    > 4. **52-Week Flexibility:** Works with 52-Week High/Low proximity AND irrespective of that (`🔓 Irrespective of 52-Week High/Low`).
    """)

    # Select columns based on active timeframe
    is_macro_fib = "1-Hour" in fib_tf
    f_sh = "Fib_Swing_High" if is_macro_fib else "Micro_Fib_Swing_High"
    f_sl = "Fib_Swing_Low" if is_macro_fib else "Micro_Fib_Swing_Low"
    f_0618 = "Fib_0618" if is_macro_fib else "Micro_Fib_0618"
    f_t1 = "Fib_Target_1" if is_macro_fib else "Micro_Fib_Target_1"
    f_t2 = "Fib_Target_2" if is_macro_fib else "Micro_Fib_Target_2"
    f_retrace = "Fib_Retrace%" if is_macro_fib else "Micro_Fib_Retrace%"
    f_status = "Fib_Status" if is_macro_fib else "Micro_Fib_Status"
    f_gp_flag = "Is_Golden_Pocket_Confluence" if is_macro_fib else "Micro_Is_GP_Confluence"

    # Split into High Probability Golden Pocket Confluences vs All Swings
    gp_confluence_df = all_df[all_df[f_gp_flag]].copy() if f_gp_flag in all_df.columns else pd.DataFrame()

    col_gp1, col_gp2 = st.columns([1, 1])
    with col_gp1:
        st.markdown(f"#### ⭐ High Probability Golden Pocket (0.618) Confluences ({len(gp_confluence_df)})")
        if gp_confluence_df.empty:
            st.info("ℹ️ No stocks currently have an active 1-Hour Break-in (Option C) touching the Fib 0.618 Golden Pocket.")
        else:
            display_gp = gp_confluence_df[[
                "Symbol", "LTP", "Chg%", f_0618, f_t1, f_t2, f_status, "Opt_C_Status"
            ]].copy().rename(columns={
                "LTP": "LTP (₹)",
                "Chg%": "Day Chg %",
                f_0618: "Golden Pocket 0.618 ₹",
                f_t1: "Target 1 [-0.272] ₹",
                f_t2: "Target 2 [-0.618] ₹",
                f_status: "Fibonacci Status",
                "Opt_C_Status": "Option C Status"
            })
            _gp_fmt = {
                "LTP (₹)": "₹{:.2f}",
                "Day Chg %": "{:+.2f}%",
                "Golden Pocket 0.618 ₹": "₹{:.2f}",
                "Target 1 [-0.272] ₹": "₹{:.2f}",
                "Target 2 [-0.618] ₹": "₹{:.2f}"
            }
            display_gp = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                display_gp, source_df=gp_confluence_df, currency="₹", fmt_dict=_gp_fmt, col_labels=_s0_app_lbls,
            )
            h_gp = min(460, max(250, 55 + len(display_gp) * 36))
            st.dataframe(
                display_gp.style.format(_gp_fmt, na_rep="N/A"),
                **get_width_kw(st.dataframe),
                height=h_gp,
                hide_index=True
            )

    with col_gp2:
        st.markdown("#### 🎯 Automated Profit Targets & Golden Zone Rules")
        st.markdown(f"""
        - **Active Context:** `{fib_tf}`
        - **52-Week Rule:** `{'🔓 Bypassed (Irrespective of 52W)' if ignore_52w else '🔒 Active (Near 52W High/Low)'}`
        - **Golden Pocket:** 61.8% retracement of the dominant fractal swing.
        - **Inverse Target 1 (-0.272):** First high-probability structural take-profit expansion.
        - **Inverse Target 2 (-0.618):** Full wave extension target for runners.
        """)

    st.markdown("---")
    st.markdown(f"#### 📋 All Stocks — Fibonacci Retracement & Automated Targets Monitor ({len(all_df)})")
    
    fib_monitor_cols = [
        "Symbol", "LTP", "Chg%", f_sh, f_sl, "Fib_Swing_Type", 
        "Fib_0500", f_0618, f_t1, f_t2, f_retrace, f_status
    ]
    avail_cols = [c for c in fib_monitor_cols if c in all_df.columns]
    display_fib_all = all_df[avail_cols].copy().rename(columns={
        "LTP": "LTP (₹)",
        "Chg%": "Day Chg %",
        f_sh: "Swing High (₹)",
        f_sl: "Swing Low (₹)",
        "Fib_Swing_Type": "Swing Direction",
        "Fib_0500": "50% Fib (₹)",
        f_0618: "0.618 Golden Pocket (₹)",
        f_t1: "Target 1 [-0.272] (₹)",
        f_t2: "Target 2 [-0.618] (₹)",
        f_retrace: "Retrace %",
        f_status: "Fibonacci Setup Status"
    })

    _fib_all_fmt = {
        "LTP (₹)": "₹{:.2f}",
        "Day Chg %": "{:+.2f}%",
        "Swing High (₹)": "₹{:.2f}",
        "Swing Low (₹)": "₹{:.2f}",
        "50% Fib (₹)": "₹{:.2f}",
        "0.618 Golden Pocket (₹)": "₹{:.2f}",
        "Target 1 [-0.272] (₹)": "₹{:.2f}",
        "Target 2 [-0.618] (₹)": "₹{:.2f}",
        "Retrace %": "{:.1f}%"
    }
    display_fib_all = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
        display_fib_all, source_df=all_df, currency="₹", fmt_dict=_fib_all_fmt, col_labels=_s0_app_lbls,
    )

    h_fib_all = min(520, max(280, 55 + len(display_fib_all) * 36))
    st.dataframe(
        display_fib_all.style.format(_fib_all_fmt, na_rep="N/A"),
        **get_width_kw(st.dataframe),
        height=h_fib_all,
        hide_index=True
    )

    fib_csv = all_df[avail_cols].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Fibonacci & Targets CSV",
        data=fib_csv,
        file_name=f"fibonacci_targets_{meta.get('live_date', 'today')}.csv",
        mime="text/csv",
        key="btn_download_fib_csv"
    )


# ----------------- TAB 3: TOMORROW'S CPR, MONDAY R1/S1 & 3-WEEK FOLLOW-THROUGH BACKTEST -----------------
with tab3:
    _sv1_mz_opts = [
        f"🌅 Part I: Tomorrow's CPR Watchlist ({meta.get('next_narrow_cpr_count', 0)})",
        "🔴 Part II: Monday Weekly R1 1st-Hour Rejection (Bearish Confluence)",
        "🟢 Part III: Monday Weekly S1 1st-Hour Support Bounce (Bullish Confluence)",
        "📊 Part IV: Monday 1H Red & 3-Week Follow-Through Backtest Leaderboard",
    ]
    _sv1_mz_active = st.segmented_control(
        "Tomorrow & Monday View",
        options=_sv1_mz_opts,
        default=_sv1_mz_opts[0],
        required=True,
        key="sv1_mz_sub_seg",
        label_visibility="collapsed",
    ) or _sv1_mz_opts[0]

    if _sv1_mz_active == _sv1_mz_opts[0]:
        st.subheader(f"🌅 Tomorrow's CPR & Camarilla Watchlist (Planning for {meta.get('live_date', 'Next Session')})")
        st.markdown(f"""
        > **Post-Market Determinism:**  
        > Because today's market session has completed, today's High, Low, and Close define **tomorrow's institutional CPR and Camarilla levels with 100% certainty**.  
        > *Use this pre-market radar every evening (after 3:30 PM IST) to identify which stocks will have **Ultra Narrow CPR** tomorrow. These stocks have the highest probability of explosive trending breakouts when tomorrow's opening bell rings.*
        """)

        # Controls inside Tab 3
        cpr_col1, cpr_col2, cpr_col3 = st.columns([2, 2, 2])
        with cpr_col1:
            only_narrow_tomorrow = st.checkbox("🎯 Show Only Tomorrow's Narrow CPR (≤ 0.35%)", value=False)
        with cpr_col2:
            cpr_type_filter = st.selectbox(
                "Filter by Tomorrow's CPR Classification",
                ["All", "🎯 Ultra Narrow (≤ 0.15%)", "⚡ Narrow (≤ 0.35%)", "Average", "Wide"],
                index=0
            )
        with cpr_col3:
            sort_choice = st.selectbox("Sort Order", ["Tightest CPR First (Ascending)", "Widest CPR First (Descending)"], index=0)

        # Filter dataframe
        t_df = all_df.copy()
        if only_narrow_tomorrow:
            t_df = t_df[t_df["Next_Is_Narrow"]]
        
        if cpr_type_filter == "🎯 Ultra Narrow (≤ 0.15%)":
            t_df = t_df[t_df["Next_CPR_Type"] == "🎯 Ultra Narrow"]
        elif cpr_type_filter == "⚡ Narrow (≤ 0.35%)":
            t_df = t_df[t_df["Next_CPR_Type"] == "⚡ Narrow"]
        elif cpr_type_filter == "Average":
            t_df = t_df[t_df["Next_CPR_Type"] == "Average"]
        elif cpr_type_filter == "Wide":
            t_df = t_df[t_df["Next_CPR_Type"] == "Wide"]

        is_asc = (sort_choice == "Tightest CPR First (Ascending)")
        t_df = t_df.sort_values(by="Next_CPR_Width%", ascending=is_asc).reset_index(drop=True)

        # Quick metric summary
        n_ultra = int((all_df["Next_CPR_Type"] == "🎯 Ultra Narrow").sum())
        n_narrow = int((all_df["Next_CPR_Type"] == "⚡ Narrow").sum())
        n_avg = int((all_df["Next_CPR_Type"] == "Average").sum())
        n_wide = int((all_df["Next_CPR_Type"] == "Wide").sum())

        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("🎯 Ultra Narrow (≤ 0.15%)", f"{n_ultra} Stocks", "Highest Trend Probability")
        sm2.metric("⚡ Narrow (≤ 0.35%)", f"{n_narrow} Stocks", "Trending Potential")
        sm3.metric("Average (0.35% - 0.70%)", f"{n_avg} Stocks", "Normal Volatility")
        sm4.metric("Wide (> 0.70%)", f"{n_wide} Stocks", "Range-bound / Sideways")

        st.markdown("<br>", unsafe_allow_html=True)

        if t_df.empty:
            st.info("No stocks match the selected Tomorrow CPR filter.")
        else:
            disp_tomorrow = t_df[[
                "Symbol", "LTP", "Chg%", "Next_CPR_Type", "Next_CPR_Width%", "Next_CPR_Top", 
                "Next_CPR_Pivot", "Next_CPR_Bottom", "Next_Cam_H4", "Next_Cam_L4", "RVOL", "BBW_Contract_Status"
            ]].copy()

            disp_tomorrow = disp_tomorrow.rename(columns={
                "LTP": "Today Close / LTP (₹)",
                "Chg%": "Today Chg %",
                "Next_CPR_Type": "Tomorrow CPR Type",
                "Next_CPR_Width%": "Tomorrow CPR Width %",
                "Next_CPR_Top": "Tomorrow CPR Top (₹)",
                "Next_CPR_Pivot": "Tomorrow Pivot (₹)",
                "Next_CPR_Bottom": "Tomorrow CPR Bot (₹)",
                "Next_Cam_H4": "Tomorrow Cam H4 (₹)",
                "Next_Cam_L4": "Tomorrow Cam L4 (₹)",
                "RVOL": "Today RVOL",
                "BBW_Contract_Status": "BBW Contraction"
            })

            _tmr_fmt = {
                "Today Close / LTP (₹)": "₹{:.2f}",
                "Today Chg %": "{:+.2f}%",
                "Tomorrow CPR Width %": "{:.3f}%",
                "Tomorrow CPR Top (₹)": "₹{:.2f}",
                "Tomorrow Pivot (₹)": "₹{:.2f}",
                "Tomorrow CPR Bot (₹)": "₹{:.2f}",
                "Tomorrow Cam H4 (₹)": "₹{:.2f}",
                "Tomorrow Cam L4 (₹)": "₹{:.2f}",
                "Today RVOL": "{:.2f}x"
            }
            disp_tomorrow = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                disp_tomorrow, source_df=t_df, currency="₹", fmt_dict=_tmr_fmt, col_labels=_s0_app_lbls,
            )

            h_tomorrow = min(500, max(260, 55 + len(disp_tomorrow) * 36))
            st.dataframe(
                disp_tomorrow.style.format(_tmr_fmt, na_rep="N/A"),
                **get_width_kw(st.dataframe),
                height=h_tomorrow,
                hide_index=True
            )

            csv_tomorrow = disp_tomorrow.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Tomorrow's CPR Levels as CSV",
                data=csv_tomorrow,
                file_name=f"tomorrow_cpr_levels_{meta.get('live_date', 'tomorrow')}.csv",
                mime="text/csv"
            )

    elif _sv1_mz_active == _sv1_mz_opts[1]:
        st.subheader("🔴 Monday Weekly R1 1st-Hour Rejection & Resistance Confluence Scanner")
        st.caption(r"Module: `Monday_R1_Rejection_Scanner` | Detects opening-hour (09:15-10:15 AM IST) bearish rejections at Weekly R1 and clusters 8 secondary resistance levels (PWH, PDH, Cam H3/H4, Monthly PP/R1, 100/200 EMAs) within a $\le 0.75\%$ band.")

        c1, c2, c3 = st.columns(3)
        with c1:
            t_tol = st.slider("Touch Tolerance %", 0.05, 1.00, 0.20, 0.05, key="app_touch_tol") / 100.0
        with c2:
            c_tol = st.slider("Confluence Band %", 0.25, 2.00, 0.75, 0.05, key="app_conf_tol") / 100.0
        with c3:
            g_flt = st.toggle("Strict Open >= R1 Filter", value=False, key="app_gap_filter")

        cfg_app = monday_r1_rejection_scanner.CONFIG.copy()
        cfg_app["TOUCH_TOL_PCT"] = t_tol
        cfg_app["CONFLUENCE_TOL_PCT"] = c_tol
        cfg_app["OPEN_AT_R1_FILTER"] = g_flt

        # Evaluate against daily cache and hourly data
        _s0_v1_active = dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg_v1["primary_regime"]) != "OFF"
        _s0_v1_syms = set(master_df["Symbol"].astype(str).str.strip().str.upper()) if not master_df.empty else set()
        d_cache = meta.get("daily_cache", {})
        h_cache = st.session_state.get("hourly_cache_v2", {})
        mr1_rows = []
        if _s0_v1_dir_bias == "BULL":
            st.info("🛡️ **Hidden under Stage 0 (`Bullish > 30W SMA`):** Monday Weekly R1 Rejections are Short setups. Switch Primary Regime to `Bearish < 30W SMA` or `Both` to scan R1 Shorts.")
        else:
            for sym in selected_symbols:
                if _s0_v1_active and str(sym).strip().upper() not in _s0_v1_syms:
                    continue
                df_d = d_cache.get(sym)
                if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 200:
                    continue
                df_1h = h_cache.get(sym)
                if df_1h is None or not isinstance(df_1h, pd.DataFrame) or df_1h.empty:
                    try:
                        yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                        df_1h = yf.download(yf_sym, period="14d", interval="60m", auto_adjust=True, progress=False)
                        if "hourly_cache_v2" not in st.session_state:
                            st.session_state["hourly_cache_v2"] = {}
                        st.session_state["hourly_cache_v2"][sym] = df_1h
                    except Exception:
                        continue
                res = monday_r1_rejection_scanner.scan_monday_r1_from_data(sym, df_d, df_1h, cfg_app)
                if res is not None:
                    mr1_rows.append({
                        "Symbol": res["symbol"],
                        "Monday_Date": res["monday_date"],
                        "Weekly_R1": res["weekly_r1"],
                        "1H_Open": res["1h_open"],
                        "1H_High": res["1h_high"],
                        "1H_Low": res["1h_low"],
                        "1H_Close": res["1h_close"],
                        "Entry_Trigger": res["entry_trigger_below"],
                        "Stop_Loss": res["stop_loss_above"],
                        "Risk_%": res["risk_pct"],
                        "Confluences": res["confluence_count"],
                        "Overlapping_Levels": res["confluences_str"],
                        "Pattern": res["pattern_tag"]
                    })

        if mr1_rows:
            mr1_app_df = pd.DataFrame(mr1_rows).sort_values(by=["Confluences", "Risk_%"], ascending=[False, True]).reset_index(drop=True)
            mr1_app_df = dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(mr1_app_df, master_df)
            _mr1_app_fmt = {
                "Weekly_R1": "₹{:.2f}",
                "1H_Open": "₹{:.2f}",
                "1H_High": "₹{:.2f}",
                "1H_Low": "₹{:.2f}",
                "1H_Close": "₹{:.2f}",
                "Entry_Trigger": "₹{:.2f}",
                "Stop_Loss": "₹{:.2f}",
                "Risk_%": "{:.2f}%"
            }
            mr1_app_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                mr1_app_df, currency="₹", fmt_dict=_mr1_app_fmt, col_labels=_s0_app_lbls,
            )
            st.dataframe(
                mr1_app_df.style.format(_mr1_app_fmt, na_rep="N/A"),
                **get_width_kw(st.dataframe),
                height=min(450, 55 + len(mr1_app_df) * 36)
            )
            st.download_button(
                "📥 Download Monday Weekly R1 Rejections CSV",
                data=mr1_app_df.to_csv(index=False).encode("utf-8"),
                file_name="monday_weekly_r1_rejections.csv",
                mime="text/csv"
            )
        else:
            st.info("ℹ️ No Monday Weekly R1 Rejection setups detected for the current filter criteria and selected universe.")

        with st.expander("📖 Developer Documentation: Monday Weekly R1 1st-Hour Rejection & Resistance Confluence Architecture"):
            st.markdown(r"""
            #### 1. System Overview & Strict No-Lookahead Guarantee
            - **Run Window:** Mondays at/after 10:16 AM IST once the 09:15–10:15 AM 60-minute candle is finalized.
            - **Strict No-Lookahead Guarantee:** All pivot, swing, and moving-average levels are computed strictly prior to Monday (`date < target_monday.date()`). Monthly pivots further filter for prior completed month (`to_period("M") < target_monday.to_period("M")`).

            #### 2. Multi-Timeframe Resistance Calculations (9 Derived Levels)
            - **Weekly R1 (Primary Anchor):** $P_w = (H_w + L_w + C_w) / 3$; $R_1 = 2 P_w - L_w$.
            - **PWH (Structural Supply):** Previous completed week High ($H_w$).
            - **PDH (Short-Term Resistance):** Previous trading day High (Friday).
            - **Weekly Camarilla H3 & H4:** $C_w + (R_w \times 1.1 / 4)$ and $C_w + (R_w \times 1.1 / 2)$.
            - **Monthly Pivot & R1:** Prior completed month Macro Pivot $(H_m + L_m + C_m) / 3$ and $2 \times \text{PP}_m - L_m$.
            - **100-Day & 200-Day Daily EMAs:** Exponential moving averages computed on daily closes (`adjust=False`).

            #### 3. Core Rejection Criteria (All 3 Must Pass)
            1. **Test or Pierce Weekly R1:** $H \ge \text{Weekly\_R1} \times (1 - \text{TOUCH\_TOL\_PCT})$ (default $0.2\%$).
            2. **Close Below Weekly R1:** $C < \text{Weekly\_R1}$.
            3. **Bearish Rejection Structure:** Red candle ($C < O$) OR upper rejection wick $\ge$ real body ($H - \max(O,C) \ge |C-O|$).

            #### 4. Execution Levels & Confluence Clustering
            - **Short Breakdown Entry Trigger:** Below Monday's 1st-hour low ($L$).
            - **Protective Stop Loss:** Above Monday's 1st-hour high ($H$).
            - **Confluence Condition:** $|V - \text{Weekly\_R1}| / \text{Weekly\_R1} \le 0.75\%$. Setups are ranked by `confluence_count` descending.
            """)

    elif _sv1_mz_active == _sv1_mz_opts[2]:
        st.subheader("🟢 Monday Weekly S1 1st-Hour Support Bounce & Confluence Scanner")
        st.caption("Module: `Monday_S1_Bounce_Scanner` | Detects opening-hour (09:15-10:15 AM IST) bullish bounces at Weekly S1 and clusters 8 secondary support levels (PWL, PDL, Cam L3/L4, Monthly PP/S1, 100/200 EMAs) within a $\\le 0.75\\%$ band.")

        s_c1, s_c2, s_c3 = st.columns(3)
        with s_c1:
            s_tol = st.slider("Touch Tolerance %", 0.05, 1.00, 0.20, 0.05, key="app_s1_touch_tol") / 100.0
        with s_c2:
            s_conf_tol = st.slider("Confluence Band %", 0.25, 2.00, 0.75, 0.05, key="app_s1_conf_tol") / 100.0
        with s_c3:
            s_flt = st.toggle("Strict Open <= S1 Filter", value=False, key="app_s1_gap_filter")

        cfg_s1_app = monday_s1_bounce_scanner.CONFIG.copy()
        cfg_s1_app["TOUCH_TOL_PCT"] = s_tol
        cfg_s1_app["CONFLUENCE_TOL_PCT"] = s_conf_tol
        cfg_s1_app["OPEN_AT_S1_FILTER"] = s_flt

        # Evaluate against daily cache and hourly data
        _s0_v1_active_s1 = dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg_v1["primary_regime"]) != "OFF"
        _s0_v1_syms_s1 = set(master_df["Symbol"].astype(str).str.strip().str.upper()) if not master_df.empty else set()
        d_cache = meta.get("daily_cache", {})
        h_cache = st.session_state.get("hourly_cache_v2", {})
        ms1_rows = []
        if _s0_v1_dir_bias == "BEAR":
            st.info("🛡️ **Hidden under Stage 0 (`Bearish < 30W SMA`):** Monday Weekly S1 Bounces are Long setups. Switch Primary Regime to `Bullish > 30W SMA` or `Both` to scan S1 Bounces.")
        else:
            for sym in selected_symbols:
                if _s0_v1_active_s1 and str(sym).strip().upper() not in _s0_v1_syms_s1:
                    continue
                df_d = d_cache.get(sym)
                if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 200:
                    continue
                df_1h = h_cache.get(sym)
                if df_1h is None or not isinstance(df_1h, pd.DataFrame) or df_1h.empty:
                    try:
                        yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                        df_1h = yf.download(yf_sym, period="14d", interval="60m", auto_adjust=True, progress=False)
                        if "hourly_cache_v2" not in st.session_state:
                            st.session_state["hourly_cache_v2"] = {}
                        st.session_state["hourly_cache_v2"][sym] = df_1h
                    except Exception:
                        continue
                res = monday_s1_bounce_scanner.scan_monday_s1_from_data(sym, df_d, df_1h, cfg_s1_app)
                if res is not None:
                    ms1_rows.append({
                        "Symbol": res["symbol"],
                        "Monday_Date": res["monday_date"],
                        "Weekly_S1": res["weekly_s1"],
                        "1H_Open": res["1h_open"],
                        "1H_High": res["1h_high"],
                        "1H_Low": res["1h_low"],
                        "1H_Close": res["1h_close"],
                        "Entry_Trigger": res["entry_trigger_above"],
                        "Stop_Loss": res["stop_loss_below"],
                        "Risk_%": res["risk_pct"],
                        "Confluences": res["confluence_count"],
                        "Overlapping_Levels": res["confluences_str"],
                        "Pattern": res["pattern_tag"]
                    })

        if ms1_rows:
            ms1_app_df = pd.DataFrame(ms1_rows).sort_values(by=["Confluences", "Risk_%"], ascending=[False, True]).reset_index(drop=True)
            ms1_app_df = dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(ms1_app_df, master_df)
            _ms1_app_fmt = {
                "Weekly_S1": "₹{:.2f}",
                "1H_Open": "₹{:.2f}",
                "1H_High": "₹{:.2f}",
                "1H_Low": "₹{:.2f}",
                "1H_Close": "₹{:.2f}",
                "Entry_Trigger": "₹{:.2f}",
                "Stop_Loss": "₹{:.2f}",
                "Risk_%": "{:.2f}%"
            }
            ms1_app_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                ms1_app_df, currency="₹", fmt_dict=_ms1_app_fmt, col_labels=_s0_app_lbls,
            )
            st.dataframe(
                ms1_app_df.style.format(_ms1_app_fmt, na_rep="N/A"),
                **get_width_kw(st.dataframe),
                height=min(450, 55 + len(ms1_app_df) * 36)
            )
            st.download_button(
                "📥 Download Monday Weekly S1 Bounces CSV",
                data=ms1_app_df.to_csv(index=False).encode("utf-8"),
                file_name="monday_weekly_s1_bounces.csv",
                mime="text/csv"
            )
        else:
            st.info("ℹ️ No Monday Weekly S1 Support Bounce setups detected for the current filter criteria and selected universe.")

        with st.expander("📖 Developer Documentation: Monday Weekly S1 1st-Hour Support Bounce & Confluence Architecture"):
            st.markdown(r"""
            #### 1. System Overview & Strict No-Lookahead Guarantee
            - **Run Window:** Mondays at/after 10:16 AM IST once the 09:15–10:15 AM 60-minute candle is finalized.
            - **Strict No-Lookahead Guarantee:** All pivot, swing, and moving-average levels are computed strictly prior to Monday (`date < target_monday.date()`). Monthly pivots further filter for prior completed month (`to_period("M") < target_monday.to_period("M")`).

            #### 2. Multi-Timeframe Support Calculations (9 Derived Levels)
            - **Weekly S1 (Primary Anchor):** $P_w = (H_w + L_w + C_w) / 3$; $S_1 = 2 P_w - H_w$.
            - **PWL (Structural Demand):** Previous completed week Low ($L_w$).
            - **PDL (Short-Term Support):** Previous trading day Low (Friday).
            - **Weekly Camarilla L3 & L4:** $C_w - (R_w \times 1.1 / 4)$ and $C_w - (R_w \times 1.1 / 2)$.
            - **Monthly Pivot & S1:** Prior completed month Macro Pivot $(H_m + L_m + C_m) / 3$ and $2 \times \text{PP}_m - H_m$.
            - **100-Day & 200-Day Daily EMAs:** Exponential moving averages computed on daily closes (`adjust=False`).

            #### 3. Core Support Bounce Criteria (All 3 Must Pass)
            1. **Test or Undercut Weekly S1:** $L \le \text{Weekly\_S1} \times (1 + \text{TOUCH\_TOL\_PCT})$ (default $0.2\%$).
            2. **Close Back Above Weekly S1:** $C > \text{Weekly\_S1}$.
            3. **Bullish Reversal Structure:** Green candle ($C > O$) OR lower rejection wick $\ge$ real body ($\min(O,C) - L \ge |C-O|$).

            #### 4. Execution Levels & Confluence Clustering
            - **Long Breakout Entry Trigger:** Above Monday's 1st-hour high ($H$).
            - **Protective Stop Loss:** Below Monday's 1st-hour low ($L$).
            - **Confluence Condition:** $|V - \text{Weekly\_S1}| / \text{Weekly\_S1} \le 0.75\%$. Setups are ranked by `confluence_count` descending so the tightest institutional support clusters appear first.
            """)

    else:
        st.subheader("📊 Monday 1st-Hour Red Candle & 3-Week Short Follow-Through Backtest Leaderboard")
        st.caption("Module: `Monday_1H_Red_FollowThrough_Backtest` | Evaluates 2-year historical performance (~100 Mondays) of Monday 10:15 AM short entries across Week 1 (same week), Week 2, and Week 3. Decouples intraday signal detection from forward tracking.")

        c_bt1, c_bt2, c_bt3, c_bt4 = st.columns([1.5, 1, 1, 1])
        with c_bt1:
            app_req_r1 = st.toggle("Require Weekly R1 Rejection", value=False, key="app_bt_req_r1")
        with c_bt2:
            app_min_sig = st.slider("Min Signals:", 2, 20, 3, 1, key="app_bt_min_sig")
        with c_bt3:
            app_r1_tol = st.slider("R1 Zone Tol %:", 0.05, 1.00, 0.20, 0.05, key="app_bt_r1_tol") / 100.0
        with c_bt4:
            app_enforce_sl = st.toggle("Enforce Hard SL Invalidation", value=False, key="app_bt_enforce_sl")

        d_cache_app = meta.get("daily_cache", {})
        if "backtest_hourly_cache" not in st.session_state:
            st.session_state["backtest_hourly_cache"] = {}
        h_cache_app = st.session_state["backtest_hourly_cache"]

        with st.spinner("Executing 2-Year 3-Week Follow-Through Backtest across F&O Universe..."):
            app_lb_df, app_sig_map = monday_1h_red_followthrough_backtest.run_universe_backtest(
                symbols=selected_symbols,
                hourly_cache=h_cache_app,
                daily_cache=d_cache_app,
                require_r1_rejection=app_req_r1,
                r1_zone_tolerance=app_r1_tol,
                min_signals=app_min_sig,
                enforce_sl_invalidation=app_enforce_sl
            )

        if _s0_v1_dir_bias == "BULL":
            app_lb_df = pd.DataFrame()
            st.info("🛡️ **Hidden under Stage 0 (`Bullish > 30W SMA`):** Monday 1H Red Candle Short Follow-Through Backtest is hidden while Stage 0 is Bullish.")
        elif not app_lb_df.empty and dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg_v1["primary_regime"]) != "OFF":
            _s0_v1_bt_syms = set(master_df["Symbol"].astype(str).str.strip().str.upper()) if not master_df.empty else set()
            app_lb_df = app_lb_df[app_lb_df["Ticker"].astype(str).str.strip().str.upper().isin(_s0_v1_bt_syms)].copy().reset_index(drop=True)

        if not app_lb_df.empty:
            tot_tested_app = len(app_lb_df)
            avg_w1_wr_app = round(float(app_lb_df["W1_Win_Rate_%"].mean()), 1)
            avg_w1_ret_app = round(float(app_lb_df["W1_Avg_Ret_%"].mean()), 2)
            avg_w1_drop_app = round(float(app_lb_df["W1_Avg_Max_Drop_%"].mean()), 2)
            best_ticker_app = app_lb_df.iloc[0]["Ticker"]
            best_wr_app = app_lb_df.iloc[0]["W1_Win_Rate_%"]

            abk1, abk2, abk3, abk4 = st.columns(4)
            with abk1:
                st.metric("Tested F&O Tickers", f"{tot_tested_app} Stocks")
            with abk2:
                st.metric("Average W1 Short Win Rate", f"{avg_w1_wr_app}%")
            with abk3:
                st.metric("Avg W1 Drop (Profit)", f"+{avg_w1_ret_app}%", f"MFE: +{avg_w1_drop_app}%")
            with abk4:
                st.metric("Top Consistent Winner", best_ticker_app, f"{best_wr_app}% Win Rate")

            search_bt_app = st.text_input("🔍 Search Stock in Backtest Leaderboard:", "", key="search_bt_app").strip().upper()
            filtered_lb_app = app_lb_df
            if search_bt_app:
                filtered_lb_app = filtered_lb_app[filtered_lb_app["Ticker"].str.contains(search_bt_app)]

            st.dataframe(
                filtered_lb_app.style.format({
                    "W1_Win_Rate_%": "{:.1f}%",
                    "W1_Avg_Ret_%": "{:+.2f}%",
                    "W1_Avg_Max_Drop_%": "{:+.2f}%",
                    "W2_Win_Rate_%": "{:.1f}%",
                    "W2_Avg_Ret_%": "{:+.2f}%",
                    "W2_Continuation_%": "{:.1f}%",
                    "W3_Win_Rate_%": "{:.1f}%",
                    "W3_Avg_Ret_%": "{:+.2f}%",
                    "W3_Continuation_%": "{:.1f}%"
                }),
                **get_width_kw(st.dataframe),
                height=min(450, 55 + len(filtered_lb_app) * 36)
            )

            st.download_button(
                "📥 Download 3-Week Follow-Through Backtest CSV",
                data=filtered_lb_app.to_csv(index=False).encode("utf-8"),
                file_name="monday_1h_3week_followthrough_backtest.csv",
                mime="text/csv",
                key="btn_dl_bt_app"
            )

            # Trade-by-trade drilldown
            st.markdown("---")
            st.markdown("##### 🔬 Trade-by-Trade Historical Drill-Down")
            app_t_list = filtered_lb_app["Ticker"].tolist()
            if app_t_list:
                app_sel_sym = st.selectbox("Select Ticker for Detailed Trade Log:", app_t_list, index=0, key="app_sel_bt_sym")
                app_stock_sigs = app_sig_map.get(app_sel_sym, pd.DataFrame())
                if not app_stock_sigs.empty:
                    st.dataframe(
                        app_stock_sigs.style.format({
                            "1H_Open": "₹{:.2f}",
                            "1H_High": "₹{:.2f}",
                            "1H_Low": "₹{:.2f}",
                            "1H_Close": "₹{:.2f}",
                            "entry_price": "₹{:.2f}",
                            "Prev_W_R1": "₹{:.2f}",
                            "W1_Close": "₹{:.2f}",
                            "W1_Close_Ret_%": "{:+.2f}%",
                            "W1_Max_Drop_%": "{:+.2f}%",
                            "W2_Close": "₹{:.2f}",
                            "W2_Close_Ret_%": "{:+.2f}%",
                            "W2_Max_Drop_%": "{:+.2f}%",
                            "W3_Close": "₹{:.2f}",
                            "W3_Close_Ret_%": "{:+.2f}%",
                            "W3_Max_Drop_%": "{:+.2f}%"
                        }),
                        **get_width_kw(st.dataframe),
                        height=min(380, 55 + len(app_stock_sigs) * 36)
                    )
        else:
            st.info("ℹ️ No stocks met the backtest criteria with the current minimum signal threshold.")

        with st.expander("📖 Developer Documentation: 3-Week Short Follow-Through Backtest Architecture"):
            st.markdown(r"""
            #### 1. Architecture & Execution Flow
            - **Decoupled Timeframes:** Uses 1-Hour candles strictly to identify Monday 09:15–10:15 AM red bars and anchor entry at 10:15 AM Open (`Open.shift(-1)`). Forward multi-week returns are measured against completed Friday closes (`W-FRI`).
            - **Zero Look-Ahead Guarantee:** Weekly pivots ($W\_P = (H_w + L_w + C_w)/3$) and Resistance 1 ($W\_R1 = 2W\_P - L_w$) are strictly shifted by 1 week (`shift(1)`) before aligning with Monday intraday bars.
            - **Short Follow-Through Formulas:**
              $$\text{Close Return } (W_w) = \frac{\text{Entry} - W_w\text{ Close}}{\text{Entry}} \times 100$$
              $$\text{Max Drop / MFE } (W_w) = \frac{\text{Entry} - W_w\text{ Low}}{\text{Entry}} \times 100$$
              $$\text{Bearish Outcome } (W_w) = (W_w\text{ Close} < \text{Entry})$$
            """)


# ----------------- TAB 4: SQUEEZE RADAR (PRE-BREAKOUT WATCHLIST) -----------------
with tab4:
    st.subheader("🌀 Bollinger Squeeze Radar (Volatility Compression Watchlist)")
    st.markdown("""
    > **Squeeze Definition (Developer Spec):**  
    > `Current Bandwidth <= Historical Minimum Bandwidth (120 Days) * 1.10`  
    > *These stocks are experiencing severe volatility compression. A powerful directional expansion is imminent.*
    """)
    
    if squeeze_df.empty:
        st.info("ℹ️ No F&O stocks are currently in an extreme squeeze (bandwidth within 10% of 120-day historical low).")
    else:
        st.markdown(f"**Found {len(squeeze_df)} stock(s) currently coiling in a tight Bollinger Squeeze:**")
        
        disp_squeeze = squeeze_df[[
            "Symbol", "LTP", "Chg%", "BB_Bandwidth%", "BB_Min_Bandwidth%", "BB_Upper", "BB_Middle", "BB_Lower", "RVOL", "BBW_Contract_Status", "CPR_Status", "Signal"
        ]].copy()
        
        disp_squeeze = disp_squeeze.rename(columns={
            "LTP": "LTP (₹)",
            "Chg%": "Day Chg %",
            "BB_Bandwidth%": "Bandwidth %",
            "BB_Min_Bandwidth%": "120D Min Bandwidth %",
            "BB_Upper": "Upper Band (₹)",
            "BB_Middle": "SMA20 (₹)",
            "BB_Lower": "Lower Band (₹)",
            "RVOL": "RVOL",
            "BBW_Contract_Status": "BBW Contraction",
            "CPR_Status": "CPR Status"
        })
        
        _sq_fmt = {
            "LTP (₹)": "₹{:.2f}",
            "Day Chg %": "{:+.2f}%",
            "Bandwidth %": "{:.2f}%",
            "120D Min Bandwidth %": "{:.2f}%",
            "Upper Band (₹)": "₹{:.2f}",
            "SMA20 (₹)": "₹{:.2f}",
            "Lower Band (₹)": "₹{:.2f}",
            "RVOL": "{:.2f}x"
        }
        disp_squeeze = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            disp_squeeze, source_df=squeeze_df, currency="₹", fmt_dict=_sq_fmt, col_labels=_s0_app_lbls,
        )

        h_sq = min(500, max(260, 55 + len(disp_squeeze) * 36))
        st.dataframe(
            disp_squeeze.style.format(_sq_fmt, na_rep="N/A"),
            **get_width_kw(st.dataframe),
            height=h_sq,
            hide_index=True
        )


# ----------------- TAB 5: INTERACTIVE CHART -----------------
with tab5:
    st.subheader("📊 Stock Visualizer & Profile Analysis")
    
    default_chart_sym = all_df["Symbol"].iloc[0]
    if not bull_df.empty:
        default_chart_sym = bull_df["Symbol"].iloc[0]
    elif not bear_df.empty:
        default_chart_sym = bear_df["Symbol"].iloc[0]
    elif not squeeze_df.empty:
        default_chart_sym = squeeze_df["Symbol"].iloc[0]

    chart_col, chart_cmp_col = st.columns([2, 1])
    with chart_col:
        chart_sym = st.selectbox(
            "Select Stock to Inspect", 
            options=all_df["Symbol"].tolist(),
            index=all_df["Symbol"].tolist().index(default_chart_sym) if default_chart_sym in all_df["Symbol"].tolist() else 0
        )
    with chart_cmp_col:
        st.write("")
        st.write("")
        sv1_compact_chart = st.toggle("📱 Compact Chart", value=False, key="sv1_compact_chart")

    # Fetch single stock candle data using in-memory cache (< 5ms)
    intra_cached = st.session_state.get("intraday_cache_v1", {}).get(chart_sym)
    daily_cached = st.session_state.get("daily_cache_v1", {}).get(chart_sym)
    chart_data = get_single_stock_chart_data(chart_sym, timeframe=timeframe, intraday_df=intra_cached, daily_df=daily_cached)
    if chart_data and not chart_data["prev_df"].empty and not chart_data["curr_df"].empty:
        stock_row = all_df[all_df["Symbol"] == chart_sym].iloc[0]
        dual_30w_sma_gatekeeper_engine.render_stage0_deep_dive_warnings(stock_row)
        
        fig = create_breakout_chart(
            symbol=chart_sym,
            prev_df=chart_data["prev_df"],
            curr_df=chart_data["curr_df"],
            vp=chart_data["vp"],
            h52=stock_row["52W_High"],
            l52=stock_row["52W_Low"],
            ltp=stock_row["LTP"],
            cpr=chart_data.get("cpr"),
            cam=chart_data.get("cam"),
            bb=chart_data.get("bb"),
            mtf=chart_data.get("mtf"),
            fib=chart_data.get("fib")
        )
        if sv1_compact_chart:
            fig.update_layout(height=420, margin=dict(l=14, r=14, t=42, b=24))
        st.plotly_chart(fig, **get_width_kw(st.plotly_chart), config=ui_theme.get_mobile_chart_config(sv1_compact_chart))
        
        # Summary details below chart
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("LTP", f"₹{stock_row['LTP']:.2f}", f"{stock_row['Chg%']:+.2f}%")
        c2.metric("PD_VAH (Green)", f"₹{stock_row['PD_VAH']:.2f}")
        c3.metric("PD_VAL (Red)", f"₹{stock_row['PD_VAL']:.2f}")
        c4.metric(f"CPR ({stock_row['CPR_Type']})", f"₹{stock_row['PD_CPR_Top']:.2f}", f"Width: {stock_row['PD_CPR_Width%']:.3f}%")
        c5.metric("Cam H4 / L4", f"₹{stock_row['PD_Cam_H4']:.2f}", f"L4: ₹{stock_row['PD_Cam_L4']:.2f}")
        c6.metric("BB Bandwidth", f"{stock_row['BB_Bandwidth%']:.2f}%", f"Min: {stock_row['BB_Min_Bandwidth%']:.2f}%")

        # Fibonacci Retracement & Automated Targets Banner
        fb = chart_data.get("fib", {})
        if fb and pd.notna(fb.get("fib_0618")):
            st.markdown(f"""
            <div style="background: rgba(255, 213, 79, 0.08); border: 1px solid #FFD54F; border-radius: 6px; padding: 10px 14px; margin-top: 10px;">
                <span style="font-weight: 700; color: #FFD54F;">📐 Fibonacci Retracement & Targets ({fb.get('fib_timeframe', '1-Hour')}):</span> &nbsp;
                <b>Swing:</b> {fb.get('swing_type')} (High: ₹{fb.get('swing_high')}, Low: ₹{fb.get('swing_low')}) &nbsp;|&nbsp;
                <b>Golden Pocket (0.618):</b> ₹{fb.get('fib_0618')} &nbsp;|&nbsp;
                <span style="color: #00E5FF; font-weight: 700;">Target 1 [-0.272]:</span> ₹{fb.get('target_1')} &nbsp;|&nbsp;
                <span style="color: #00E676; font-weight: 700;">Target 2 [-0.618]:</span> ₹{fb.get('target_2')} &nbsp;|&nbsp;
                <b>Retrace:</b> {fb.get('retrace_pct')}% &nbsp;|&nbsp;
                <b>Status:</b> {fb.get('fib_status')}
            </div>
            """, unsafe_allow_html=True)

        # MTF Indicator Banner
        m_stat = stock_row.get("MTF_Signal", "None")
        h1_c = stock_row.get("First_1H_Close", 0.0)
        vwap_val = stock_row.get("VWAP", 0.0)
        pdh_val = stock_row.get("PDH", 0.0)
        pdl_val = stock_row.get("PDL", 0.0)
        st.markdown(f"""
        <div style="background: rgba(156, 39, 176, 0.08); border: 1px solid #ab47bc; border-radius: 6px; padding: 10px 14px; margin-top: 10px;">
            <span style="font-weight: 700; color: #E040FB;">🎯 MTF Breakout Algorithm Levels:</span> &nbsp;
            <b>Signal:</b> {m_stat} &nbsp;|&nbsp;
            <b>1H Close (10:15):</b> ₹{h1_c} &nbsp;|&nbsp;
            <b>15m VWAP:</b> ₹{vwap_val} ({stock_row.get('MTF_VWAP_Status', 'N/A')}) &nbsp;|&nbsp;
            <b>PDH:</b> ₹{pdh_val} &nbsp;|&nbsp;
            <b>PDL:</b> ₹{pdl_val} &nbsp;|&nbsp;
            <b>1H Status:</b> {stock_row.get('MTF_1H_Status', 'N/A')}
        </div>
        """, unsafe_allow_html=True)

        # Tomorrow's Projections Banner
        if "next_cpr" in chart_data and chart_data["next_cpr"]:
            nc = chart_data["next_cpr"]
            n_cam = chart_data.get("next_cam", {})
            q = chart_data.get("quant", {})
            st.markdown(f"""
            <div style="background: rgba(33, 150, 243, 0.08); border: 1px solid #1e88e5; border-radius: 6px; padding: 10px 14px; margin-top: 10px;">
                <span style="font-weight: 700; color: #29B6F6;">🌅 Projected Tomorrow's Levels (Post-Market):</span> &nbsp;
                <b>CPR:</b> {nc.get('type')} ({nc.get('width_pct', 0):.3f}%) &nbsp;|&nbsp;
                <b>Top:</b> ₹{nc.get('top')} &nbsp;|&nbsp;
                <b>Pivot:</b> ₹{nc.get('pivot')} &nbsp;|&nbsp;
                <b>Bot:</b> ₹{nc.get('bottom')} &nbsp;|&nbsp;
                <b>Cam H4:</b> ₹{n_cam.get('h4')} &nbsp;|&nbsp;
                <b>Cam L4:</b> ₹{n_cam.get('l4')}<br>
                <span style="font-weight: 700; color: #AB47BC;">📅 Weekly Context (Sections 6-8):</span> &nbsp;
                <b>Bias:</b> {q.get('w_cpr_bias', 'N/A')} &nbsp;|&nbsp;
                <b>W_VAH:</b> ₹{q.get('w_vah', 0)} &nbsp;|&nbsp;
                <b>W_VAL:</b> ₹{q.get('w_val', 0)} &nbsp;|&nbsp;
                <b>NR7 Compression:</b> {"⚡ Yes (Coil)" if q.get("is_nr7") else ("Prior NR7" if q.get("prior_is_nr7") else "No")} &nbsp;|&nbsp;
                <b>RVOL:</b> {q.get('rvol', 1.0)}x
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Candle data not available for this stock.")


# ----------------- TAB 6: ALL F&O MONITOR -----------------
with tab6:
    st.subheader(f"All Scanned F&O Stocks ({len(all_df)})")
    
    with st.expander("🏷️ Spot vs Future Pricing Matrix (Exact .70 / .75 Decimals, Intraday High/Low & Closing)", expanded=False):
        st.markdown("##### 🏷️ Spot vs Future Dual Pricing (Strict .70 / .75 Decimal Tick Scanner)")
        st.caption("Strict filter view: Displays tick-aligned decimals (.70, .75) for Spot and Future, with separate Intraday Range Location and Closing vs 1H Opening Range Position.")

        c_app_f, _ = st.columns([3, 2])
        with c_app_f:
            app_strict = st.checkbox("🎯 Strict Filter: Show ONLY Exact .70 / .75 Decimals (Spot & Future)", value=True, key="chk_app_strict_pricing")

        all_df = ensure_decimal_columns(all_df)
        if app_strict:
            app_mask = all_df["Has_Exact_Decimal_70_75"] if "Has_Exact_Decimal_70_75" in all_df.columns else pd.Series(False, index=all_df.index)
            app_base_df = all_df[app_mask].copy() if not all_df.empty else pd.DataFrame(columns=all_df.columns)
        else:
            app_base_df = all_df.copy()

        exp_pricing_cols = [
            "Symbol", "Spot_Close", "Spot_Decimal", "Fut_Close", "Fut_Decimal", "Decimal_Match_Tag",
            "One_Hour_Break_Status", "Chg%",
            "Spot_High", "Spot_Low",
            "Fut_High", "Fut_Low", "Fut_Range_Pos", "Fut_Range_Tag",
            "Fut_Basis", "Fut_Basis%", "Days_To_Expiry"
        ]
        available_exp = [c for c in exp_pricing_cols if c in app_base_df.columns]
        exp_p_df = app_base_df[available_exp].copy() if not app_base_df.empty else pd.DataFrame(columns=available_exp)
        _exp_fmt = {
            "Spot_Close": "₹{:.2f}",
            "Fut_Close": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "Spot_High": "₹{:.2f}",
            "Spot_Low": "₹{:.2f}",
            "Fut_High": "₹{:.2f}",
            "Fut_Low": "₹{:.2f}",
            "Fut_Range_Pos": "{:.2f}",
            "Fut_Basis": "₹{:+.2f}",
            "Fut_Basis%": "{:+.2f}%"
        }
        exp_p_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            exp_p_df, source_df=app_base_df, currency="₹", fmt_dict=_exp_fmt,
        )

        h_exp = min(500, max(260, 55 + len(exp_p_df) * 36))
        st.dataframe(
            exp_p_df.style.format(_exp_fmt, na_rep="N/A"),
            **get_width_kw(st.dataframe),
            height=h_exp,
            hide_index=True
        )

    search_query = st.text_input("🔍 Filter by Stock Symbol", "").strip().upper()
    filter_df = all_df
    if search_query:
        filter_df = filter_df[filter_df["Symbol"].str.contains(search_query)]

    f_0618 = "Fib_0618" if "1-Hour" in fib_tf else "Micro_Fib_0618"
    f_t1 = "Fib_Target_1" if "1-Hour" in fib_tf else "Micro_Fib_Target_1"
    f_t2 = "Fib_Target_2" if "1-Hour" in fib_tf else "Micro_Fib_Target_2"
    f_stat = "Fib_Status" if "1-Hour" in fib_tf else "Micro_Fib_Status"

    display_all = filter_df[[
        "Symbol", "LTP", "Chg%", "Signal", "MTF_Signal", "MTF_1H_Status", "First_1H_Close", "VWAP",
        f_0618, f_t1, f_t2, f_stat,
        "RVOL", "BBW_Contract_Status", "NR7_Status", 
        "W_CPR_Bias", "W_VAH", "W_VAL", "Next_CPR_Type", "Next_CPR_Width%",
        "PD_VAH", "Dist_VAH%", "PD_VAL", "Dist_VAL%", 
        "CPR_Status", "CPR_Type", "PD_CPR_Width%", "PD_CPR_Top", "PD_CPR_Bottom", 
        "Cam_Status", "BB_Status", "BB_Bandwidth%", "52W_High", "Dist_52W_High%"
    ]].copy()

    _all_fmt = {
        "LTP": "₹{:.2f}",
        "Chg%": "{:+.2f}%",
        "First_1H_Close": "₹{:.2f}",
        "VWAP": "₹{:.2f}",
        f_0618: "₹{:.2f}",
        f_t1: "₹{:.2f}",
        f_t2: "₹{:.2f}",
        "RVOL": "{:.2f}x",
        "W_VAH": "₹{:.2f}",
        "W_VAL": "₹{:.2f}",
        "Next_CPR_Width%": "{:.3f}%",
        "PD_VAH": "₹{:.2f}",
        "Dist_VAH%": "{:+.2f}%",
        "PD_VAL": "₹{:.2f}",
        "Dist_VAL%": "{:+.2f}%",
        "PD_CPR_Width%": "{:.3f}%",
        "PD_CPR_Top": "₹{:.2f}",
        "PD_CPR_Bottom": "₹{:.2f}",
        "BB_Bandwidth%": "{:.2f}%",
        "52W_High": "₹{:.2f}",
        "Dist_52W_High%": "{:+.2f}%"
    }
    display_all = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
        display_all, source_df=filter_df, currency="₹", fmt_dict=_all_fmt,
    )

    h_all = min(560, max(300, 55 + len(display_all) * 36))
    if sv1_view_mode == "📱 Signal Cards":
        ui_theme.render_signal_cards_grid(filter_df, max_cards=30)
    elif sv1_view_mode == "📋 Compact (6 Cols)":
        _a_cols = [c for c in ["Symbol", "LTP", "Chg%", "Aligned_Regime", "Signal", "MTF_Signal"] if c in display_all.columns]
        st.dataframe(
            display_all[_a_cols].style.format({k: v for k, v in _all_fmt.items() if k in _a_cols}, na_rep="—"),
            **get_width_kw(st.dataframe),
            height=h_all,
            hide_index=True
        )
    else:
        st.dataframe(
            display_all.style.format(_all_fmt, na_rep="—"),
            **get_width_kw(st.dataframe),
            height=h_all,
            hide_index=True
        )

    # Download CSV
    csv_bytes = filter_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Data as CSV",
        data=csv_bytes,
        file_name=f"fo_breakout_screener_{datetime.date.today()}.csv",
        mime="text/csv"
    )


# ----------------- TAB 7: DOCUMENTATION -----------------
with tab7:
    st.markdown(r"""
    ### 📖 Institutional Breakout Strategy & Confluence Framework
    
    This screener tracks high-probability breakout momentum by combining **Volume Profile**, **Central Pivot Range (CPR / Money Zone)**, **Camarilla Pivots**, **Bollinger Bands Squeeze & Volatility Expansion**, **Quantitative RVOL & BBW Contraction**, **Weekly CPR Bias & Weekly Value Area**, and **Trailing 52-Week Extremes**.
    
    ---

    #### 1. Volume Profile (Value Area 70%)
    - **PD_VAH (Previous Day Value Area High)**: The upper price level enclosing **70%** of yesterday's trading volume.
    - **PD_VAL (Previous Day Value Area Low)**: The lower price level enclosing **70%** of yesterday's trading volume.
    - **PD_POC (Point of Control)**: The single price tick that transacted the highest volume in yesterday's session.
    
    ---

    #### 2. Central Pivot Range (CPR / Money Zone) & Tomorrow's Pre-Market Projection
    CPR defines the institutional fair-value zone:
    - **Pivot (P)** = $\frac{High + Low + Close}{3}$
    - **Bottom Central (BC)** = $\frac{High + Low}{2}$
    - **Top Central (TC)** = $(P - BC) + P = 2P - BC$
    - **CPR Top** = $\max(TC, BC)$, **CPR Bottom** = $\min(TC, BC)$
    
    * **Bullish Money Zone Rule:** $\text{LTP} > \text{PD_CPR_Top}$ (Institutional buyers are accepting prices above fair value)
    * **Bearish Money Zone Rule:** $\text{LTP} < \text{PD_CPR_Bottom}$ (Institutional sellers are dominating below fair value)

    ##### 🎯 The Power of Narrow Daily CPR:
    - **CPR Width** = $|\text{TC} - \text{BC}|$
    - **CPR Width %** = $\frac{|\text{TC} - \text{BC}|}{\text{Pivot}} \times 100$
    
    | Classification | CPR Width % | Market Character & Trading Significance |
    | :--- | :--- | :--- |
    | **🎯 Ultra Narrow** | $\le 0.15\%$ | Extreme consolidation yesterday. **Highest probability of an explosive directional trend / trending day.** |
    | **⚡ Narrow** | $0.15\% - 0.35\%$ | High potential for sustained trend and clean breakout moves. |
    | **Average** | $0.35\% - 0.70\%$ | Moderate trending capability with standard intraday volatility. |
    | **Wide** | $> 0.70\%$ | Broad value area. **High likelihood of sideways / choppy / range-bound day.** Avoid breakout trades; prefer range reversals. |

    ##### 🌅 Can we know Tomorrow's CPR after market closes?
    **Yes, 100% definitively!** Because CPR relies exclusively on the High, Low, and Close of the session, once the market closes at 3:30 PM IST (and official settlement prices finalize by 3:45 PM IST), today's numbers are permanent. Tomorrow's CPR, Pivot, Top Central, Bottom Central, and Camarilla H4/L4 are fully locked and known before tomorrow's opening bell.

    ---

    #### 3. Quantitative Filters (RVOL & Volatility Contraction)
    *(Implemented from Developer Technical Feature Specification)*

    ##### A. Relative Volume (RVOL):
    - Measures current stock volume against its historical 20-period Simple Moving Average:
      $$\text{RVOL} = \frac{\text{Current Volume}}{\text{SMA}_{20}(\text{Volume})}$$
    - A breakout accompanied by high RVOL ($\ge 1.5\times$) confirms institutional participation and filters out low-probability retail traps.

    ##### B. Bollinger Bandwidth (BBW) Contraction:
    - Normalizes bandwidth as percentage:
      $$\text{BBW} = \frac{\text{Upper Band} - \text{Lower Band}}{\text{SMA}_{20}(\text{Close})} \times 100$$
    - Evaluates 20-period moving average of bandwidth: $\text{BBW\_SMA}_{20} = \text{SMA}_{20}(\text{BBW})$.
    - Contraction condition: $\text{Is\_BBW\_Contracting} = (\text{BBW} < \text{BBW\_SMA}_{20})$.
    - **Sequential Pipeline Rule:** Uses $\text{shift}(1)$ to verify that the bands were contracted on the day **prior** ($T-1$) to today's breakout day.

    ---

    #### 4. Open Interest (OI) Buildup & NR7 Volatility Compression (Section 5)
    - **NR7 (Narrow Range 7)**: True when today's daily range ($\text{High} - \text{Low}$) is the tightest of the last 7 trading days. NR7 represents extreme coiling energy; explosive directional breakouts typically occur within 1–2 sessions of an NR7 bar.
    - **Open Interest Buildup Matrix**:
      - **Long Buildup**: Price $\uparrow$ + OI $\uparrow$ (Aggressive fresh long accumulation)
      - **Short Buildup**: Price $\downarrow$ + OI $\uparrow$ (Aggressive institutional short creation)
      - **Short Covering**: Price $\uparrow$ + OI $\downarrow$ (Short sellers covering panic positions)
      - **Long Unwinding**: Price $\downarrow$ + OI $\downarrow$ (Profit booking / stop-loss hit on longs)

    ---

    #### 5. Weekly CPR (WCPR) & Value Relationship Logic (Section 6)
    Defines the macro weekly directional bias:
    - **Weekly Pivot**: $\frac{\text{Prev\_W\_High} + \text{Prev\_W\_Low} + \text{Prev\_W\_Close}}{3}$
    - **Weekly BC**: $\frac{\text{Prev\_W\_High} + \text{Prev\_W\_Low}}{2}$
    - **Weekly TC**: $2 \times \text{W\_Pivot} - \text{W\_BC}$
    - **Weekly CPR Value Relationships (Bias)**:
      - 🟢 **Bullish (Higher Value)**: Current Week $\text{Bottom CPR} > \text{Previous Week Top CPR}$
      - 🔴 **Bearish (Lower Value)**: Current Week $\text{Top CPR} < \text{Previous Week Bottom CPR}$
      - ⚡ **Breakout (Inside Value)**: Current Week CPR is completely contained inside Previous Week CPR (High-probability trending week).

    ---

    #### 6. Weekly Value Area (WVA) Structural Approximations (Section 7)
    Approximates the weekly 70% institutional value area:
    - $\text{W\_POC} = \frac{\text{Prev\_W\_High} + \text{Prev\_W\_Low} + \text{Prev\_W\_Close}}{3}$
    - $\text{W\_Range} = \text{Prev\_W\_High} - \text{Prev\_W\_Low}$
    - $\text{W\_VAH} = \text{W\_POC} + (\text{W\_Range} \times 0.35)$
    - $\text{W\_VAL} = \text{W\_POC} - (\text{W\_Range} \times 0.35)$

    ---

    #### 7. Integrated Multi-Timeframe Confluence Filter (Section 8)
    To ensure daily breakouts are supported by macro institutional order flow:
    - **Bullish Confluence**: Daily Breakout ($Close > \text{PD\_VAH}$) supported by:
      1. $\text{Close} > \text{W\_VAH}$ (Trading above Weekly Value Area High)
      2. Weekly CPR Bias $\in [\text{"Bullish (Higher Value)"}, \text{"Breakout (Inside Value)"}]$
    - **Bearish Confluence**: Daily Breakdown ($Close < \text{PD\_VAL}$) supported by:
      1. $\text{Close} < \text{W\_VAL}$ (Trading below Weekly Value Area Low)
      2. Weekly CPR Bias $\in [\text{"Bearish (Lower Value)"}, \text{"Breakout (Inside Value)"}]$

    ---

    #### 8. Bollinger Bands Squeeze & Volatility Expansion (Developer Spec)
    - **Middle Band (SMA20)**: 20-period Simple Moving Average of Close.
    - **Upper Band**: $\text{SMA20} + (\text{StdDev} \times 2.0)$
    - **Lower Band**: $\text{SMA20} - (\text{StdDev} \times 2.0)$
    - **Bandwidth**: $\frac{\text{Upper Band} - \text{Lower Band}}{\text{SMA20}}$
    - **Historical Minimum Bandwidth**: Lowest Bandwidth recorded over 120-period lookback window (~6 months).
    
    * **Condition A (The Squeeze):** $\text{Current Bandwidth} \le (\text{Min Bandwidth} \times 1.10)$ (Extreme volatility compression)
    * **Condition B (The Breakout):** $\text{Close} > \text{Upper Band}$ (Bullish) or $\text{Close} < \text{Lower Band}$ (Bearish)
    * **Master Confluence:** Squeeze on previous period ($T-1$) and Breakout on current period ($T_0$).

    ---

    #### 9. Camarilla Pivots (Breakout Triggers)
    - $\text{Range} = High - Low$
    - **H4 (Bullish Breakout)** = $Close + \text{Range} \times 0.55$
    - **L4 (Bearish Breakdown)** = $Close - \text{Range} \times 0.55$
    
    ---

    #### 10. Trailing 52-Week Extremes
    - **52W High**: Trailing 52-week highest traded price.
    - **52W Low**: Trailing 52-week lowest traded price.
    
    ---

    #### 11. Multi-Timeframe (MTF) Breakout Algorithm (Developer Guide Spec)
    Synthesizes three distinct timeframes on a single execution chart:
    - **Daily Timeframe**: Tracks Previous Day High (PDH) and Previous Day Low (PDL) shifted by 1 to eliminate lookahead bias.
    - **1-Hour Timeframe (First 60 mins)**: Captures the closing price of the 4th 15-minute candle at **10:15 AM IST** ($\text{First\_1H\_Close}$).
    - **15-Minute Timeframe**: Computes institutional Daily Anchored VWAP utilizing the Typical Price formula:
      $$\text{Typical Price} = \frac{\text{High} + \text{Low} + \text{Close}}{3}, \quad \text{VWAP} = \frac{\sum (\text{Typical Price} \times \text{Volume})}{\sum \text{Volume}}$$
    - **Signal Confluence Rules**:
      - 🟢 **Bullish Breakout**: $\text{First\_1H\_Close} > \text{PDH}$ **AND** $\text{Current 15m Close} > \text{VWAP}$
      - 🔴 **Bearish Breakdown**: $\text{First\_1H\_Close} < \text{PDL}$ **AND** $\text{Current 15m Close} < \text{VWAP}$

    ---

    #### 12. Initial Hour (1H) Breakout & Break-in Modes (Options A, B & C)
    - **Option A (1H Close vs Prev 1H Close)**:
      - 🟢 **Breakout**: Current Day 1H Close ($10:15$) $>$ Previous Day 1H Close ($10:15$)
      - 🔴 **Breakdown**: Current Day 1H Close $<$ Previous Day 1H Close
      - ⚪ **Break-in**: Current Day 1H Close is contained inside Previous Day's 1H range
    - **Option B (Live Market Price vs 1H Close)**:
      - 🟢 **Breakout**: Live Price $>$ Current Day 1H Close
      - 🔴 **Breakdown**: Live Price $<$ Current Day 1H Close
      - 🔄 **Break-in**: Price broke out earlier today, but failed and re-entered below the 1H close level
    - **Option C (Initial Balance 1H High / Low Range)**:
      - 🟢 **Range Breakout**: Live Price $>$ Today 1H High
      - 🔴 **Range Breakdown**: Live Price $<$ Today 1H Low
      - 🔄 **Range Break-in**: Price broke outside the 1H Range earlier but failed and re-entered the 1H range (Classic IB Failed Breakout Reversal)
    """)

    with st.expander("📜 View TradingView Pine Script (v5) Implementation"):
        st.code(PINE_SCRIPT_V5_CODE, language="pinescript")

# Auto-refresh handling
if auto_refresh != "Off":
    delay = 30 if "30" in auto_refresh else (60 if "60" in auto_refresh else 120)
    time.sleep(delay)
    st.rerun()

ui_theme.render_mobile_back_to_top_fab("sv1-top-anchor", label="↑ Top")
