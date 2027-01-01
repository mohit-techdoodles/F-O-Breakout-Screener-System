"""
Screener Architecture V2.0: MTF Breakout & Money Zone Screener
Multi-page Streamlit Interface
Target Execution: Indian Equities (NSE) & F&O
"""

import datetime
import importlib
from typing import Dict, Any
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import fo_stocks
import fibonacci_screener_v2
import mtf_breakout
import screener_v2_engine
import swing_optimization_filters
import head_and_shoulders_scanner
import rs_calculator
import sector_rotation_engine
import ema_fib_confluence_scanner
import monday_r1_rejection_scanner
import monday_s1_bounce_scanner
import monday_1h_red_followthrough_backtest
import fno_derivatives_risk_layer
import trade_journal_engine
import bb_kc_squeeze_momentum_engine
import spot_fut_email_alerts
import telegram_bot_watchlist
import darvas_box_engine
import master_confluence_dedup
import parquet_store_engine
importlib.reload(parquet_store_engine)
import stage3_52w_high_50ema_short_engine
import dual_30w_sma_gatekeeper_engine
import weinstein_ad_breadth_engine
import confluence_screener_engine
import tabs.confluence_screener
import ui_theme

importlib.reload(fo_stocks)
importlib.reload(fibonacci_screener_v2)
importlib.reload(mtf_breakout)
importlib.reload(screener_v2_engine)
importlib.reload(swing_optimization_filters)
importlib.reload(head_and_shoulders_scanner)
importlib.reload(rs_calculator)
importlib.reload(sector_rotation_engine)
importlib.reload(ema_fib_confluence_scanner)
importlib.reload(monday_r1_rejection_scanner)
importlib.reload(monday_s1_bounce_scanner)
importlib.reload(monday_1h_red_followthrough_backtest)
importlib.reload(fno_derivatives_risk_layer)
importlib.reload(trade_journal_engine)
importlib.reload(bb_kc_squeeze_momentum_engine)
importlib.reload(spot_fut_email_alerts)
importlib.reload(telegram_bot_watchlist)
importlib.reload(darvas_box_engine)
importlib.reload(master_confluence_dedup)
importlib.reload(stage3_52w_high_50ema_short_engine)
importlib.reload(dual_30w_sma_gatekeeper_engine)
importlib.reload(weinstein_ad_breadth_engine)
importlib.reload(confluence_screener_engine)
importlib.reload(tabs.confluence_screener)

from fo_stocks import TOP_30_LIQUID, NIFTY_50, BANK_NIFTY, get_fo_universe
from screener_v2_engine import (
    fetch_universe_data_v2,
    fetch_daily_1y_data_v2,
    fetch_intraday_data_v2,
    apply_screener_v2_filters,
    calculate_mtf_v2,
    ensure_decimal_columns,
    safe_bool_series
)
from mtf_breakout import PINE_SCRIPT_V5_CODE
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar

# Globally available helper for safe boolean indexing on DataFrames
_get_bool_s = safe_bool_series

# ----------------- Page Configuration -----------------
st.set_page_config(
    page_title="Screener Architecture V2.0 | MTF & Money Zone",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject PWA Progressive Web App headers & Manifest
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
        padding: 14px 18px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        margin-bottom: 12px;
    }
    .metric-lbl {
        font-size: 0.80rem;
        color: #9E9E9E;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .metric-val {
        font-size: 1.65rem;
        font-weight: 800;
        margin-top: 4px;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
    }
    .badge-bull {
        background-color: rgba(0, 230, 118, 0.15);
        color: #00E676;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        border: 1px solid rgba(0, 230, 118, 0.35);
    }
    .badge-bear {
        background-color: rgba(255, 82, 82, 0.15);
        color: #FF5252;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        border: 1px solid rgba(255, 82, 82, 0.35);
    }
    .badge-squeeze {
        background-color: rgba(171, 71, 188, 0.15);
        color: #CE93D8;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        border: 1px solid rgba(171, 71, 188, 0.35);
    }
    .badge-cpr {
        background-color: rgba(255, 179, 0, 0.15);
        color: #FFB300;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        border: 1px solid rgba(255, 179, 0, 0.35);
    }
    .badge-swing {
        background-color: rgba(255, 179, 0, 0.15);
        color: #FFB300;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        border: 1px solid rgba(255, 179, 0, 0.35);
    }
    .badge-coil {
        background-color: rgba(0, 229, 255, 0.15);
        color: #00E5FF;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        border: 1px solid rgba(0, 229, 255, 0.35);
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
    .nav-banner {
        background: linear-gradient(90deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Navigation & Header -----------------
with st.container():
    col_nav1, col_nav2 = st.columns([3, 1])
    with col_nav1:
        st.markdown("""
        ### 🎯 Screener Architecture V2.0: MTF Breakout & Money Zone Screener
        <span style="color: #94A3B8; font-size: 0.95rem;">
        Indian Equities (NSE) & F&O &bull; 1D / 1H Initial Balance / 15m VWAP &bull; Forward-Looking Money Zone Matrix
        </span>
        """, unsafe_allow_html=True)
    with col_nav2:
        try:
            st.page_link("app.py", label="🏛️ Switch to Classic Screener V1", icon="🔙", width="stretch")
        except Exception:
            st.markdown("[🏛️ **Switch to Classic Screener V1**](/)")

st.markdown("---")

# ----------------- Canonical State & Mobile Quick Triage Bar -----------------
_UNIV_PRESET_OPTS = ["Top 30 Liquid F&O", "Nifty 50", "Bank Nifty", "Full F&O Universe (180+)", "Custom Selection"]
_REGIME_PRESET_OPTS = list(dual_30w_sma_gatekeeper_engine.PRIMARY_REGIME_OPTIONS)
_VIEW_MODE_OPTS = ["📊 Full Table", "📋 Compact (6 Cols)", "📱 Signal Cards"]

st.session_state.setdefault("sv2_universe_choice", _UNIV_PRESET_OPTS[0])
st.session_state.setdefault("sv2_stage0_primary_regime", _REGIME_PRESET_OPTS[0])
st.session_state.setdefault("triage_universe_select", st.session_state["sv2_universe_choice"])
st.session_state.setdefault("triage_regime_select", st.session_state["sv2_stage0_primary_regime"])
st.session_state.setdefault("sv2_view_mode", _VIEW_MODE_OPTS[0])
st.session_state.setdefault("sv2_watchlist_first", False)
st.session_state.setdefault("sv2_wl_strict_filter", False)
if "sv2_mobile_qp_init" not in st.session_state:
    st.session_state["sv2_mobile_qp_init"] = True
    try:
        _qp_mob = str(st.query_params.get("mobile", "")).strip() == "1"
    except Exception:
        _qp_mob = False
    if _qp_mob:
        st.session_state["sv2_mobile_preset"] = True
        st.session_state["sv2_view_mode"] = _VIEW_MODE_OPTS[2]
        st.session_state["tab4_compact_chart"] = True
st.session_state.setdefault("sv2_mobile_preset", False)


def _sync_mobile_preset():
    is_m = bool(st.session_state.get("sv2_mobile_preset", False))
    st.session_state["sv2_view_mode"] = _VIEW_MODE_OPTS[2] if is_m else _VIEW_MODE_OPTS[0]
    st.session_state["tab4_compact_chart"] = is_m


def _sync_triage_univ():
    st.session_state["sv2_universe_choice"] = st.session_state["triage_universe_select"]


def _sync_sb_univ():
    st.session_state["triage_universe_select"] = st.session_state["sv2_universe_choice"]


def _sync_triage_regime():
    st.session_state["sv2_stage0_primary_regime"] = st.session_state["triage_regime_select"]


def _sync_sb_regime():
    st.session_state["triage_regime_select"] = st.session_state["sv2_stage0_primary_regime"]


def _trigger_triage_refresh():
    st.cache_data.clear()
    st.session_state.pop("backtest_hourly_cache", None)
    st.session_state["force_live_rescan_once"] = True


ui_theme.render_top_anchor("sv2-top-anchor")

with st.container():
    st.markdown('<span class="sv2-triage-marker"></span>', unsafe_allow_html=True)
    _qt1, _qt2, _qt3, _qt4, _qt5, _qt6 = st.columns([1.15, 1.25, 1.20, 0.95, 0.95, 0.70], gap="small")
    with _qt1:
        st.selectbox(
            "Universe",
            options=_UNIV_PRESET_OPTS,
            key="triage_universe_select",
            on_change=_sync_triage_univ,
            help="Quick Universe switcher (synced with Sidebar).",
        )
    with _qt2:
        st.selectbox(
            "30W Gate",
            options=_REGIME_PRESET_OPTS,
            key="triage_regime_select",
            on_change=_sync_triage_regime,
            help="Quick Stage 0 30W SMA Regime switcher (synced with Sidebar).",
        )
    with _qt3:
        st.selectbox(
            "Table / Mobile View",
            options=_VIEW_MODE_OPTS,
            key="sv2_view_mode",
            help="Switch between full tables, 6-column compact tables (zero mobile horizontal scroll), or Signal Trade Cards.",
        )
    with _qt4:
        st.write("")
        st.toggle(
            "⭐ Watchlist First",
            key="sv2_watchlist_first",
            help="Pin your saved Telegram/Email watchlist at the top for fast mobile/desktop triage.",
        )
    with _qt5:
        st.write("")
        st.toggle(
            "📱 Mobile Mode",
            key="sv2_mobile_preset",
            on_change=_sync_mobile_preset,
            help="1-tap preset: switches all tables to Signal Cards and Deep Dive charts to touch-safe Compact Chart mode.",
        )
    with _qt6:
        st.write("")
        st.button("🔄 Refresh", key="triage_refresh_btn", on_click=_trigger_triage_refresh, width="stretch")

# ----------------- Sidebar Controls -----------------
st.sidebar.title("🎛️ Screener V2.0 Settings")

# Navigation Link in Sidebar
try:
    st.sidebar.page_link("app.py", label="🏛️ Go to Classic Screener V1", icon="🔙")
except Exception:
    st.sidebar.markdown("[🏛️ **Go to Classic Screener V1**](/)")

# App Launcher & Mobile Install Helper
render_app_launcher_sidebar()
st.sidebar.markdown("---")

# Universe Selection
st.sidebar.subheader("📋 Stock Universe")
universe_choice = st.sidebar.selectbox(
    "Select Universe Preset",
    _UNIV_PRESET_OPTS,
    index=0,
    key="sv2_universe_choice",
    on_change=_sync_sb_univ,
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

timeframe = st.sidebar.selectbox("Intraday Timeframe", ["5m", "15m"], index=0, help="5m allows precise 1H break-in tag validation.")
use_precomputed_snapshot = st.sidebar.toggle(
    "⚡ Fast Precomputed Parquet Snapshot (<10ms)",
    value=parquet_store_engine.SCREENER_SNAPSHOT_PARQUET.exists(),
    key="use_precomputed_snapshot_v2",
    help="Decoupled Two-Tier Parquet Architecture: reads data/screener_snapshot.parquet via Polars when matching default settings and loads Deep Dive OHLCV lazily per ticker.",
)

stage0_cfg = dual_30w_sma_gatekeeper_engine.render_stage0_sidebar_controls(
    key_prefix="sv2_stage0",
    on_regime_change=_sync_sb_regime,
)

with st.sidebar.expander("🎯 Strategy Filters (MTF, Fib, Swing, OI)", expanded=False):
    st.caption("1. Core MTF Strategy Validations")
    bypass_52w = st.toggle(
        "🔓 bypass_52w_proximity",
        value=True,
        help="Section 1: When enabled, ignores the 52-Week High / Low proximity restriction, allowing valid breakouts across the entire universe."
    )
    h1_filter = st.selectbox(
        "1.1 Initial Hour (1H) Logic Execution",
        [
            "All",
            "Option A: 1H Close > Prev 1H (Breakout)",
            "Option A: 1H Close < Prev 1H (Breakdown)",
            "Option A: 1H Close == Prev 1H (Break-in/Equal)",
            "Option B: Live Price > 1H Close (Breakout)",
            "Option B: Live Price < 1H Close (Breakdown)",
            "Option B: Break-in (Failed 1H Close Breakout/down)",
            "Option C: Range Breakout > 1H High",
            "Option C: Range Breakdown < 1H Low",
            "Option C: Range Break-in (±0.2% Tag Pullback)"
        ],
        index=0,
        help="Option A: 10:15 close vs prev 10:15 close. Option B: Live LTP vs 10:15 close. Option C: Live LTP vs 10:15 High/Low range with ±0.2% tag & re-entry."
    )
    mtf_confluence = st.selectbox(
        "MTF Confluence Filter",
        ["All", "Bullish Only", "Bearish Only", "Any Confluence (Bullish or Bearish)"],
        index=0,
        help="Bullish: 1H Close > PDH & LTP > VWAP. Bearish: 1H Close < PDL & LTP < VWAP."
    )

    st.markdown("---")
    st.caption("2. Volume & F&O Derivatives")
    require_rvol = st.checkbox(
        "Require RVOL ≥ 1.5",
        value=False,
        help="2.1: Relative Volume = Current_Volume / SMA(Volume_30_days). Valid breakouts require RVOL >= 1.5."
    )
    require_delivery = st.checkbox(
        "Require Delivery % > 50%",
        value=False,
        help="2.1: Flags stocks with high institutional delivery accumulation."
    )
    oi_filter = st.selectbox(
        "Derivatives OI Buildup",
        ["All", "Long Buildup", "Short Covering", "Short Buildup", "Long Unwinding"],
        index=0,
        help="2.2: Long Buildup (LTP↑, OI↑), Short Covering (LTP↑, OI↓), Short Buildup (LTP↓, OI↑), Long Unwinding (LTP↓, OI↓)."
    )
    pcr_filter = st.selectbox(
        "Put-Call Ratio (PCR) Filter",
        ["All", "Squeeze (PCR < 0.6)", "Bullish Support (PCR > 1.2)"],
        index=0,
        help="2.2: PCR < 0.6 indicates oversold potential short-covering squeeze; PCR > 1.2 indicates strong bullish support."
    )

    st.markdown("---")
    st.caption("3. Weekly Pivot & Money Zone")
    money_zone_filter = st.selectbox(
        "Forward Watchlist Setup (Monday Action)",
        [
            "All Setups",
            "Any Forward Watchlist Setup",
            "Setup 1: Volatility Squeeze (Inside Value)",
            "Setup 2: Narrow CPR (< 0.5%)",
            "Setup 3: Trend Continuation (Higher CPR & POC)",
            "Setup 4: Camarilla Alignment (H4 ≈ VAH ±0.2%)"
        ],
        index=0,
        help="Section 3: Forward-looking Friday-for-Monday setup matrix."
    )

    st.markdown("---")
    st.caption("4. Advanced Fibonacci & Confluence")
    fib_confluence_filter = st.selectbox(
        "Fibonacci Confluence Filter",
        [
            "All",
            "Any Advanced Fibonacci Confluence Setup",
            "⭐ Golden Pocket (0.618) Confluence (Option C Break-in)",
            "🟡 At Golden Pocket (0.618 ±0.5%)",
            "⚡ Pullback in Golden Zone (0.50 - 0.618)",
            "1. MTF Fibonacci Cluster Active",
            "2. Fibonacci Extension Breakout (1.272 / 1.618)",
            "3. Volume Profile + Golden Pocket Confluence",
            "4. Fibonacci Rejection (Wick) Scanner (>= 60%)",
            "5. Golden Pivot Confluence (Fib + S1/S2/R1/R2 + Value Area)",
            "6. Camarilla Reversal Trap (L3/H3 Trap)",
            "7. Institutional Premium/Discount Oscillator (Extreme)",
            "8. Macro Anchor (Monthly Value + Weekly Fib)",
            "9. Weekly CPR Squeeze & Fib Expansion",
            "10. Inside Week + Golden Pocket Compression"
        ],
        index=0,
        help="Select from Classic Golden Pocket setups (Option C Break-in, At 0.618, Golden Zone) or Advanced Points 1 - 10."
    )

    st.markdown("---")
    st.caption("5. Swing & Range Filters")
    benchmark_choice = st.selectbox(
        "Benchmark Index (Relative Strength)",
        [
            "Nifty Total Market (Broad 750 / 500)",
            "Nifty 50 (^NSEI)",
            "Bank Nifty (^NSEBANK)"
        ],
        index=0,
        help="Section 2: Benchmark for 14-day Relative Strength Alpha (Ret_Stock - Ret_Index). Default is Nifty Total Market (Broad 750 / 500 Index)."
    )
    bench_map = {
        "Nifty Total Market (Broad 750 / 500)": "NIFTY_TOTAL_MARKET",
        "Nifty 50 (^NSEI)": "NIFTY50",
        "Bank Nifty (^NSEBANK)": "BANKNIFTY"
    }
    bench_key = bench_map[benchmark_choice]
    require_coiled_spring = st.checkbox(
        "Require Coiled Spring (NR7 or BB Squeeze)",
        value=False,
        help="Section 3: Filters for extreme volatility compression (NR7 Range Contraction or BB Width < 120-Day Average) directly at key structural levels."
    )
    rs_option = st.selectbox(
        "Relative Strength (RS vs Benchmark)",
        ["All", "RS Outperforming Index (Alpha > 0%)", "RS Underperforming Index (Alpha < 0%)"],
        index=0,
        help="Section 2: Require Outperforming for long swing setups, Underperforming for short swing setups."
    )
    oi_2d_filter = st.selectbox(
        "2-Day OI Buildup (Derivatives Confluence)",
        ["All", "Long Buildup (2D >= 5%)", "Short Buildup (2D >= 5%)"],
        index=0,
        help="Section 1: 2-day rolling window OI change with minimum 5% threshold."
    )
    require_high_conviction = st.checkbox(
        "⭐ High-Conviction Swing Candidates Only",
        value=False,
        help="Master Confluence: Requires Coiled Spring + (Fibonacci or Money Zone level) + Directional RS Outperformance + Derivatives OI Buildup."
    )
    range_pos_choice = st.selectbox(
        "Intraday Range Position (Close >= 0.70 / 0.75)",
        [
            "All",
            "Strong Close (>= 0.70 Range)",
            "Elite Close (>= 0.75 Range)",
            "Fut Strong Close (>= 0.70 Range)",
            "Fut Elite Close (>= 0.75 Range)",
            "Weak Close (<= 0.30 Range)"
        ],
        index=0,
        help="Filters stocks closing at the upper extremes of the day's high-low range (Close - Low) / (High - Low) >= 0.70 or 0.75 for both Spot and Futures with NSE tick precision (.70, .75)."
    )

with st.sidebar.expander("⚙️ Advanced Engine & Risk Settings", expanded=False):
    st.caption("Top-Down Sector Rotation")
    sector_gate_mode = st.selectbox(
        "🔄 Top-Down Sector Gatekeeper",
        [
            "Off (Show All Stocks)",
            "Bullish Gatekeeper (Improving/Leading + Breadth > 60%)",
            "Bearish Gatekeeper (Weakening/Lagging + Breadth < 40%)",
            "Dual Directional Gatekeeper (Bullish or Bearish Confirmed)"
        ],
        index=0,
        help="Spec Section 6: Restricts Screener V2 results to stocks whose parent NSE sector passes 4-Quadrant RRG Rotation + Internal Breadth (>20 EMA) confirmation."
    )
    rot_bench_choice = st.selectbox(
        "Sector Rotation Benchmark",
        ["Nifty 500 (^CRSLDX)", "Nifty 50 (^NSEI)"],
        index=0,
        help="Benchmark index used for 4-Quadrant RS-Ratio & RS-Momentum rotation calculations."
    )
    rot_bench_ticker = "^CRSLDX" if "CRSLDX" in rot_bench_choice else "^NSEI"

    st.markdown("---")
    st.caption("F&O Risk Layer & Capital Sizing")
    risk_max_inr = float(st.number_input(
        "Max Risk Per Trade (₹)",
        min_value=1000,
        max_value=500000,
        value=10000,
        step=1000,
        help="Spec Section 1.4 MAX_RISK_INR: used to compute Recommended Lots = floor(Max Risk / Risk Per Lot)."
    ))
    risk_rollover_days = int(st.number_input(
        "Rollover Threshold (Trading Days)",
        min_value=1,
        max_value=20,
        value=8,
        step=1,
        help="Spec Section 1.1: Recommends NEXT_MONTH contract when trading days to expiry < threshold."
    ))
    hide_banned_overcap = st.checkbox(
        "Exclude F&O Ban & Risk > Cap Stocks",
        value=False,
        help="Hides stocks in NSE F&O Ban or where 1 lot risk exceeds Max Risk budget in Risk Layer view."
    )

    st.markdown("---")
    st.caption("BB/KC Squeeze & Darvas Box")
    bb_kc_min_bars = int(st.number_input(
        "Min Squeeze Bars (BB < KC)",
        min_value=1,
        max_value=15,
        value=3,
        step=1,
        help="Spec Section 5.1: Minimum consecutive BB-inside-KC squeeze bars before release signals can fire."
    ))
    bb_kc_require_kc = st.checkbox(
        "Require Close Outside KC on Fire",
        value=True,
        help="Spec Section 5.2: Head-fake rejection gate; requires Close beyond KC Upper/Lower on squeeze release."
    )
    darvas_confirm_bars = int(st.number_input(
        "Confirm Bars (2–5)",
        min_value=2,
        max_value=5,
        value=3,
        step=1,
        help="Spec Section 2: Consecutive non-breaching candles before locking Box Top / Box Bottom."
    ))
    darvas_vol_mult = float(st.number_input(
        "Breakout Volume Multiple",
        min_value=0.5,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help="Spec Section 2: Minimum Volume / SMA(Volume, 20) ratio for BREAKOUT/BREAKDOWN."
    ))
    darvas_max_box_pct = float(st.number_input(
        "Max Daily Box Height %",
        min_value=1.0,
        max_value=25.0,
        value=8.0,
        step=0.5,
        help="Spec Section 1.1: Tightness ceiling for Daily consolidation boxes (default 8.0%)."
    ))
    darvas_signal_mode = st.selectbox(
        "Darvas Box Filter",
        options=["All", "BREAKOUT", "BREAKDOWN", "COILING_NEAR_TOP", "RETEST_HOLD", "DARVAS_TRAP"],
        index=0,
        help="Spec Section 2 & Upgrades Part I: Filter by Darvas Breakout, Breakdown, Coiling, Retest Hold, or Darvas Trap."
    )

@st.cache_data(ttl=3600, show_spinner=False)
def get_nse_ban_list_cached():
    return fno_derivatives_risk_layer.fetch_nse_ban_list()

@st.cache_data(ttl=43200, show_spinner=False)
def get_nse_lot_sizes_cached():
    return fno_derivatives_risk_layer.fetch_nse_lot_sizes()

@st.cache_data(ttl=43200, show_spinner=False)
def get_nse_trading_days_to_expiry_cached():
    hols = fno_derivatives_risk_layer.get_nse_holidays()
    return fno_derivatives_risk_layer.compute_trading_days_to_expiry(holidays=hols)

# Two-tier optimized caching:
# 1. Daily 1-year data cached for 2 hours (historical bars don't change intraday)
# 2. Intraday 5-day data cached for 120 seconds
# 3. Benchmark daily data cached for 2 hours
@st.cache_data(ttl=7200, show_spinner=False)
def get_daily_1y_data_cached(syms):
    return fetch_daily_1y_data_v2(syms)

@st.cache_data(ttl=120, show_spinner=False)
def get_intraday_data_cached(syms, tf):
    return fetch_intraday_data_v2(syms, timeframe=tf)

@st.cache_data(ttl=7200, show_spinner=False)
def get_benchmark_data_cached(b_key):
    return swing_optimization_filters.fetch_benchmark_daily_data(b_key)

@st.cache_data(ttl=900, refresh_mode="background", show_spinner=False)
def load_screener_snapshot_cached(snapshot_path_str: str, meta_path_str: str, snap_mtime: float = 0.0):
    _ = snap_mtime
    return parquet_store_engine.load_screener_snapshot(
        parquet_path=snapshot_path_str,
        meta_path=meta_path_str,
        use_polars=True,
    )


@st.cache_data(ttl=900, show_spinner=False)
def get_weinstein_ad_breadth_cached(pq_mtime: float = 0.0, daily_pq_mtime: float = 0.0):
    _ = pq_mtime, daily_pq_mtime
    try:
        return weinstein_ad_breadth_engine.load_or_compute_market_breadth_ad(
            allow_yfinance_fallback=True,
        )
    except Exception:
        return pd.DataFrame(), weinstein_ad_breadth_engine.extract_ad_breadth_summary(None)


@st.cache_data(ttl=1800, show_spinner=False)
def get_nifty50_pulse_ohlc_cached():
    try:
        return weinstein_ad_breadth_engine.fetch_nifty50_daily(period="2y")
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def load_daily_map_from_parquet_cached(pq_path_str: str, pq_mtime: float = 0.0) -> Dict[str, pd.DataFrame]:
    _ = pq_mtime
    out_map: Dict[str, pd.DataFrame] = {}
    p = parquet_store_engine.Path(pq_path_str)
    if not p.exists():
        return out_map
    try:
        if parquet_store_engine.HAS_POLARS and parquet_store_engine.pl is not None:
            pdf = parquet_store_engine.pl.read_parquet(str(p)).to_pandas()
        else:
            pdf = pd.read_parquet(p)
        if pdf.empty or "ticker" not in pdf.columns or "date" not in pdf.columns:
            return out_map
        pdf["date"] = pd.to_datetime(pdf["date"], errors="coerce")
        pdf = pdf.dropna(subset=["ticker", "date", "Close"])
        for sym, grp in pdf.groupby("ticker", sort=False):
            sub = grp.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
            out_map[str(sym).strip().upper()] = sub
    except Exception:
        pass
    return out_map


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_custom_daily_1y_cached(custom_syms_tuple: tuple) -> Dict[str, pd.DataFrame]:
    out_map: Dict[str, pd.DataFrame] = {}
    clean_items = []
    for raw_s in (custom_syms_tuple or ()):
        c_s = "".join(str(raw_s or "").replace(".NS", "").split()).upper()
        if c_s and fo_stocks.sanitize_symbol(c_s) and c_s not in clean_items:
            clean_items.append(c_s)
    if not clean_items:
        return out_map
    yf_list = [f"{s}.NS" for s in clean_items]
    try:
        raw_dl = yf.download(
            tickers=yf_list,
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        single = len(yf_list) == 1
        for sym, yf_s in zip(clean_items, yf_list):
            sub = screener_v2_engine._slice_ticker_frame(raw_dl, yf_s, single_ticker_universe=single)
            if sub is not None and not sub.empty:
                out_map[sym] = sub
    except Exception:
        pass
    return out_map


@st.cache_data(ttl=900, refresh_mode="background", show_spinner=False)
def get_v2_data(
    syms,
    tf,
    b_key,
    min_sq_bars=3,
    req_kc=True,
    d_cb=3,
    d_vm=1.5,
    d_max_h=8.0,
    s0_regime="Bullish > 30W SMA",
    s0_strict=True,
    s0_slope=True,
    s0_slope_thr=0.25,
    s0_bypass=False,
):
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
        bb_kc_min_squeeze_bars=min_sq_bars,
        bb_kc_require_kc_close=req_kc,
        darvas_confirm_bars=d_cb,
        darvas_vol_mult=d_vm,
        darvas_max_box_height_pct=d_max_h,
        stage0_primary_regime=s0_regime,
        stage0_strict_align=s0_strict,
        stage0_require_slope=s0_slope,
        stage0_slope_threshold_pct=s0_slope_thr,
        stage0_bypass_early_dist=s0_bypass,
        stage0_sector_gates=s0_gates,
    )

@st.cache_data(ttl=43200, show_spinner=False)
def get_stage3_5y_data_cached(syms_tuple: tuple):
    return stage3_52w_high_50ema_short_engine.fetch_or_load_5y_daily_parquet(list(syms_tuple))

@st.cache_data(ttl=300, show_spinner=False)
def get_classical_patterns_cached(syms_tuple: tuple, order_param: int) -> pd.DataFrame:
    return head_and_shoulders_scanner.scan_classical_patterns_1h(list(syms_tuple), order=order_param)

@st.cache_data(ttl=1800, show_spinner=False)
def get_sector_rs_ranking_cached() -> pd.DataFrame:
    try:
        aligned = rs_calculator.fetch_aligned_sector_closes(period="2y")
        res = rs_calculator.compute_relative_strength(aligned)
        return res["ranking_table"]
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def get_sector_rotation_summary_cached(b_ticker: str, req_slope: bool = True, slope_thr: float = 0.25) -> Dict[str, Any]:
    try:
        r_cfg = sector_rotation_engine.RotationConfig(benchmark_ticker=b_ticker)
        daily_1y_all = get_daily_1y_data_cached(tuple(fo_stocks.VERIFIED_FO_STOCKS))
        return sector_rotation_engine.run_sector_rotation_pipeline(
            cfg=r_cfg,
            daily_stock_data=daily_1y_all,
            period="1y",
            include_extended_sectors=True,
            use_parquet_cache=True,
            require_30w_slope=req_slope,
            slope_threshold_pct=slope_thr,
        )
    except Exception:
        return {"summary_df": pd.DataFrame(), "history_dict": {}}

@st.cache_data(ttl=300, show_spinner=False)
def get_ema_fib_confluence_cached(
    syms_tuple: tuple,
    touch_tol: float,
    min_rvol: float,
    min_wick_body: float,
    lookback_bars: int
) -> pd.DataFrame:
    daily_cache = st.session_state.get("daily_cache_v2", {})
    cfg = ema_fib_confluence_scanner.CONFIG.copy()
    cfg["TOUCH_TOLERANCE_PCT"] = touch_tol
    cfg["MIN_RVOL"] = min_rvol
    cfg["MIN_WICK_TO_BODY"] = min_wick_body

    records = []
    for sym in syms_tuple:
        df = daily_cache.get(sym)
        if df is None or not isinstance(df, pd.DataFrame) or len(df) < 200:
            continue
        for offset in range(0, max(1, lookback_bars)):
            sub_df = df.iloc[:-offset] if offset > 0 else df
            res = ema_fib_confluence_scanner.scan_symbol(sym, sub_df, cfg)
            if res is not None:
                m = res["metrics"]
                ex = res["execution"]
                fib = res["fib_confluence"]
                if fib and fib.get("matched_levels"):
                    top_m = fib["matched_levels"][0]
                    matched_lvl = top_m["level"]
                    fib_price = top_m["price"]
                    dist_pct = top_m["ema_distance_pct"]
                    inval = fib["invalidation_0786"]
                    t1 = fib["targets"]["t1_swing"]
                    t2 = fib["targets"]["t2_ext_1272"]
                    t3 = fib["targets"]["t3_ext_1618"]
                    risk = abs(ex["entry_trigger"] - ex["stop_loss"])
                    reward = abs(t2 - ex["entry_trigger"])
                    rr = round(reward / risk, 2) if risk > 0 else 0.0
                else:
                    matched_lvl = "None"
                    fib_price = np.nan
                    dist_pct = np.nan
                    inval = np.nan
                    t1 = np.nan
                    t2 = np.nan
                    t3 = np.nan
                    rr = np.nan

                records.append({
                    "Symbol": sym,
                    "Direction": res["direction"],
                    "Setup_Tier": res["setup_tier"],
                    "Tier_Tag": "⭐ EMA + Fib Cluster" if res["setup_tier"] == "EMA_FIB_CONFLUENCE" else "📌 100 EMA Rejection",
                    "Close": m["close"],
                    "EMA_100": m["ema_100"],
                    "EMA_Slope": m["ema_slope"],
                    "RVOL": m["rvol"],
                    "Wick_To_Body": m["wick_to_body"],
                    "Wick_To_Range%": m["wick_to_range_pct"],
                    "Entry_Trigger": ex["entry_trigger"],
                    "Stop_Loss": ex["stop_loss"],
                    "Matched_Fib": matched_lvl,
                    "Fib_Price": fib_price,
                    "EMA_Fib_Dist%": dist_pct,
                    "Invalidation_0786": inval,
                    "Target_1": t1,
                    "Target_2": t2,
                    "Target_3": t3,
                    "R_R": rr,
                    "Bars_Ago": offset,
                    "Signal_Date": res["date"]
                })
                break
    if not records:
        return pd.DataFrame()
    out_df = pd.DataFrame(records)
    tier_order = {"EMA_FIB_CONFLUENCE": 0, "EMA_ONLY": 1}
    out_df["tier_sort"] = out_df["Setup_Tier"].map(tier_order)
    out_df = out_df.sort_values(by=["tier_sort", "RVOL"], ascending=[True, False]).drop(columns=["tier_sort"]).reset_index(drop=True)
    return out_df

@st.cache_data(ttl=300, show_spinner=False)
def get_monday_r1_rejections_cached(
    syms_tuple: tuple,
    touch_tol: float,
    confluence_tol: float,
    open_at_r1_filter: bool,
    strict_monday_date_str: str = "",
) -> pd.DataFrame:
    daily_cache = st.session_state.get("daily_cache_v2", {})
    hourly_cache = st.session_state.get("hourly_cache_v2", {})
    cfg = monday_r1_rejection_scanner.CONFIG.copy()
    cfg["TOUCH_TOL_PCT"] = touch_tol
    cfg["CONFLUENCE_TOL_PCT"] = confluence_tol
    cfg["OPEN_AT_R1_FILTER"] = open_at_r1_filter
    if strict_monday_date_str:
        cfg["STRICT_MONDAY_DATE"] = datetime.date.fromisoformat(strict_monday_date_str)

    records = []
    for sym in syms_tuple:
        df_d = daily_cache.get(sym)
        if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 200:
            continue
        
        # Check hourly cache or fetch 14d 60m data for Monday 1st-hour isolation
        df_1h = hourly_cache.get(sym)
        if df_1h is None or not isinstance(df_1h, pd.DataFrame) or df_1h.empty:
            try:
                yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                df_1h = yf.download(yf_sym, period="14d", interval="60m", auto_adjust=True, progress=False)
                if "hourly_cache_v2" not in st.session_state:
                    st.session_state["hourly_cache_v2"] = {}
                st.session_state["hourly_cache_v2"][sym] = df_1h
            except Exception:
                continue

        res = monday_r1_rejection_scanner.scan_monday_r1_from_data(sym, df_d, df_1h, cfg)
        if res is not None:
            open_vs_r1_pct = round(((res["1h_open"] - res["weekly_r1"]) / res["weekly_r1"]) * 100.0, 2) if res["weekly_r1"] > 0 else 0.0
            records.append({
                "Symbol": res["symbol"],
                "Monday_Date": res["monday_date"],
                "Weekly_R1": res["weekly_r1"],
                "1H_Open": res["1h_open"],
                "Open_vs_R1%": open_vs_r1_pct,
                "1H_High": res["1h_high"],
                "1H_Low": res["1h_low"],
                "1H_Close": res["1h_close"],
                "Entry_Trigger": res["entry_trigger_below"],
                "Stop_Loss": res["stop_loss_above"],
                "Risk_Pts": res["risk_points"],
                "Risk_%": res["risk_pct"],
                "Confluence_Count": res["confluence_count"],
                "Confluences": res["confluences_str"],
                "Pattern": res["pattern_tag"],
                "Candle_Time": res["candle_time"]
            })

    if not records:
        return pd.DataFrame()
    out_df = pd.DataFrame(records)
    out_df = out_df.sort_values(by=["Confluence_Count", "Risk_%"], ascending=[False, True]).reset_index(drop=True)
    return out_df

@st.cache_data(ttl=300, show_spinner=False)
def get_monday_s1_bounces_cached(
    syms_tuple: tuple,
    touch_tol: float,
    confluence_tol: float,
    open_at_s1_filter: bool,
    strict_monday_date_str: str = "",
) -> pd.DataFrame:
    daily_cache = st.session_state.get("daily_cache_v2", {})
    hourly_cache = st.session_state.get("hourly_cache_v2", {})
    cfg = monday_s1_bounce_scanner.CONFIG.copy()
    cfg["TOUCH_TOL_PCT"] = touch_tol
    cfg["CONFLUENCE_TOL_PCT"] = confluence_tol
    cfg["OPEN_AT_S1_FILTER"] = open_at_s1_filter
    if strict_monday_date_str:
        cfg["STRICT_MONDAY_DATE"] = datetime.date.fromisoformat(strict_monday_date_str)

    records = []
    for sym in syms_tuple:
        df_d = daily_cache.get(sym)
        if df_d is None or not isinstance(df_d, pd.DataFrame) or len(df_d) < 200:
            continue
        
        # Check hourly cache or fetch 14d 60m data for Monday 1st-hour isolation
        df_1h = hourly_cache.get(sym)
        if df_1h is None or not isinstance(df_1h, pd.DataFrame) or df_1h.empty:
            try:
                yf_sym = f"{sym}.NS" if not sym.endswith(".NS") else sym
                df_1h = yf.download(yf_sym, period="14d", interval="60m", auto_adjust=True, progress=False)
                if "hourly_cache_v2" not in st.session_state:
                    st.session_state["hourly_cache_v2"] = {}
                st.session_state["hourly_cache_v2"][sym] = df_1h
            except Exception:
                continue

        res = monday_s1_bounce_scanner.scan_monday_s1_from_data(sym, df_d, df_1h, cfg)
        if res is not None:
            open_vs_s1_pct = round(((res["1h_open"] - res["weekly_s1"]) / res["weekly_s1"]) * 100.0, 2) if res["weekly_s1"] > 0 else 0.0
            records.append({
                "Symbol": res["symbol"],
                "Monday_Date": res["monday_date"],
                "Weekly_S1": res["weekly_s1"],
                "1H_Open": res["1h_open"],
                "Open_vs_S1%": open_vs_s1_pct,
                "1H_High": res["1h_high"],
                "1H_Low": res["1h_low"],
                "1H_Close": res["1h_close"],
                "Entry_Trigger": res["entry_trigger_above"],
                "Stop_Loss": res["stop_loss_below"],
                "Risk_Pts": res["risk_points"],
                "Risk_%": res["risk_pct"],
                "Confluence_Count": res["confluence_count"],
                "Confluences": res["confluences_str"],
                "Pattern": res["pattern_tag"],
                "Candle_Time": res["candle_time"]
            })

    if not records:
        return pd.DataFrame()
    out_df = pd.DataFrame(records)
    out_df = out_df.sort_values(by=["Confluence_Count", "Risk_%"], ascending=[False, True]).reset_index(drop=True)
    return out_df

@st.cache_data(ttl=300, show_spinner=False)
def get_monday_open_r1_s1_raw_cached(
    syms_tuple: tuple,
    open_tol_pct: float = 0.005,
    strict_monday_date_str: str = "",
) -> pd.DataFrame:
    """
    Evaluates Monday's 09:15-10:15 AM IST 1H opening bar strictly for stocks whose
    Monday 1H Open opened at/beyond Weekly R1 (>= R1 * (1 - open_tol_pct))
    or at/below Weekly S1 (<= S1 * (1 + open_tol_pct)), independent of close confirmation.
    """
    daily_cache = st.session_state.get("daily_cache_v2", {})
    hourly_cache = st.session_state.get("hourly_cache_v2", {})
    strict_date = datetime.date.fromisoformat(strict_monday_date_str) if strict_monday_date_str else None
    records = []

    for sym in syms_tuple:
        df_d = daily_cache.get(sym)
        df_1h = hourly_cache.get(sym)
        if df_d is None or df_1h is None or len(df_d) < 200 or df_1h.empty:
            continue
        try:
            d_1h = monday_r1_rejection_scanner.standardize_columns(df_1h.copy())
            if d_1h.index.tz is None:
                d_1h.index = d_1h.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
            else:
                d_1h.index = d_1h.index.tz_convert("Asia/Kolkata")
            dow = d_1h.index.day_of_week
            mon_bars = d_1h[(dow == 0) & (d_1h.index.hour == 9)]
            if strict_date is not None and not mon_bars.empty:
                mon_bars = mon_bars[mon_bars.index.date == strict_date]
            if mon_bars.empty:
                continue

            candle = mon_bars.iloc[-1]
            mon_ts = mon_bars.index[-1]
            r_lvls = monday_r1_rejection_scanner.get_daily_and_weekly_levels(df_d, mon_ts)
            s_lvls = monday_s1_bounce_scanner.get_daily_and_weekly_support_levels(df_d, mon_ts)
            if not r_lvls or not s_lvls:
                continue

            w_r1 = float(r_lvls["Weekly_R1"])
            w_s1 = float(s_lvls["Weekly_S1"])
            o = float(candle["Open"])
            h = float(candle["High"])
            l = float(candle["Low"])
            c = float(candle["Close"])

            if o >= w_r1 * (1.0 - open_tol_pct):
                bias = "🔴 Opened at/above Weekly R1"
                level_px = w_r1
                diff_pct = ((o - w_r1) / w_r1) * 100.0
                status = "✅ R1 Rejection Confirmed" if c < w_r1 and ((c < o) or ((h - max(o, c)) >= abs(c - o))) else "⚠️ Held Above / Testing R1"
            elif o <= w_s1 * (1.0 + open_tol_pct):
                bias = "🟢 Opened at/below Weekly S1"
                level_px = w_s1
                diff_pct = ((o - w_s1) / w_s1) * 100.0
                status = "✅ S1 Bounce Confirmed" if c > w_s1 and ((c > o) or ((min(o, c) - l) >= abs(c - o))) else "⚠️ Held Below / Testing S1"
            else:
                continue

            records.append({
                "Symbol": sym,
                "Monday_Date": mon_ts.strftime("%Y-%m-%d"),
                "Monday_Open_Bias": bias,
                "Level_Type": "Weekly R1" if "R1" in bias else "Weekly S1",
                "Weekly_Level": round(level_px, 2),
                "1H_Open": round(o, 2),
                "Open_vs_Level%": round(diff_pct, 2),
                "1H_High": round(h, 2),
                "1H_Low": round(l, 2),
                "1H_Close": round(c, 2),
                "1H_Action_Status": status,
                "Candle_Time": mon_ts.strftime("%Y-%m-%d %H:%M:%S"),
            })
        except Exception:
            continue

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(by=["Level_Type", "Open_vs_Level%"], ascending=[True, False]).reset_index(drop=True)

@st.cache_data(ttl=300, show_spinner=False)
def get_monday_daily_open_r1_s1_cached(
    syms_tuple: tuple,
    strict_monday_date_str: str = "",
) -> pd.DataFrame:
    """
    Evaluates new-week Monday's Daily Open strictly against prior trading day (Friday)
    Daily R1 and Daily S1:
      - Monday Daily Open > Daily R1
      - Monday Daily Open < Daily S1
    """
    daily_cache = st.session_state.get("daily_cache_v2", {})
    hourly_cache = st.session_state.get("hourly_cache_v2", {})
    strict_date = datetime.date.fromisoformat(strict_monday_date_str) if strict_monday_date_str else None
    records = []

    for sym in syms_tuple:
        df_d = daily_cache.get(sym)
        df_1h = hourly_cache.get(sym)
        res = monday_r1_rejection_scanner.scan_monday_daily_open_r1_s1_from_data(
            symbol=sym,
            df_d=df_d,
            df_1h=df_1h,
            strict_monday_date=strict_date,
        )
        if res is not None:
            records.append({
                "Symbol": res["symbol"],
                "Monday_Date": res["monday_date"],
                "Signal": res["signal_label"],
                "Bias": res["bias"],
                "Daily_Open": res["daily_open"],
                "Daily_R1": res["daily_r1"],
                "Daily_S1": res["daily_s1"],
                "Daily_PP": res["daily_pp"],
                "Dist_vs_Daily_Lvl%": res["dist_daily_level_pct"],
                "Weekly_R1": res["weekly_r1"],
                "Weekly_S1": res["weekly_s1"],
                "Double_Aligned": res["double_aligned"],
                "Prev_Close": res["prev_close"],
                "Day_Close": res["day_close"],
                "Open_Source": res["open_source"],
            })

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        by=["Double_Aligned", "Dist_vs_Daily_Lvl%"], ascending=[False, False]
    ).reset_index(drop=True)

@st.cache_data(ttl=900, show_spinner=False)
def get_monday_backtest_cached(
    syms_tuple: tuple,
    require_r1: bool,
    r1_tol: float,
    min_sig: int,
    enforce_sl: bool
):
    daily_cache = st.session_state.get("daily_cache_v2", {})
    if "backtest_hourly_cache" not in st.session_state:
        st.session_state["backtest_hourly_cache"] = {}
    hourly_cache = st.session_state["backtest_hourly_cache"]
    return monday_1h_red_followthrough_backtest.run_universe_backtest(
        symbols=list(syms_tuple),
        hourly_cache=hourly_cache,
        daily_cache=daily_cache,
        require_r1_rejection=require_r1,
        r1_zone_tolerance=r1_tol,
        min_signals=min_sig,
        enforce_sl_invalidation=enforce_sl
    )

# Refresh Buttons
c_ref1, c_ref2 = st.sidebar.columns([3, 1])
with c_ref1:
    if st.button("🔄 Refresh Data", width="stretch"):
        load_screener_snapshot_cached.clear()
        get_intraday_data_cached.clear()
        get_v2_data.clear()
        get_classical_patterns_cached.clear()
        get_sector_rs_ranking_cached.clear()
        get_sector_rotation_summary_cached.clear()
        get_ema_fib_confluence_cached.clear()
        get_monday_r1_rejections_cached.clear()
        get_monday_s1_bounces_cached.clear()
        get_monday_backtest_cached.clear()
        st.session_state.pop("backtest_hourly_cache", None)
        st.session_state["force_live_rescan_once"] = True
with c_ref2:
    if st.button("⚡ Reset", help="Hard reset all caches including 1Y Daily data"):
        st.cache_data.clear()
        st.session_state.pop("backtest_hourly_cache", None)
        st.session_state["force_live_rescan_once"] = True

# ----------------- Data Ingestion (Two-Tier Snapshot First + Live Fallback) -----------------
_snap_loaded = False
_force_live = bool(st.session_state.pop("force_live_rescan_once", False))
raw_df = pd.DataFrame()
base_meta: Dict[str, Any] = {}

if (
    use_precomputed_snapshot
    and not _force_live
    and universe_choice == "Full F&O Universe (180+)"
    and parquet_store_engine.SCREENER_SNAPSHOT_PARQUET.exists()
):
    try:
        _snap_mtime = float(parquet_store_engine.SCREENER_SNAPSHOT_PARQUET.stat().st_mtime)
    except OSError:
        _snap_mtime = 0.0
    _snap_df, _snap_meta = load_screener_snapshot_cached(
        str(parquet_store_engine.SCREENER_SNAPSHOT_PARQUET),
        str(parquet_store_engine.FUNNEL_META_JSON),
        _snap_mtime,
    )
    _sp = (_snap_meta or {}).get("snapshot_params", {})
    _params_ok = (
        not _snap_df.empty
        and str(_sp.get("universe_choice", "")) == str(universe_choice)
        and int(_sp.get("universe_symbols_count", 0) or 0) == len(selected_symbols)
        and str(_sp.get("timeframe", timeframe)) == str(timeframe)
        and str(_sp.get("stage0_primary_regime", "Both")).lower() == str(stage0_cfg["primary_regime"]).lower()
        and bool(_sp.get("stage0_strict_align", True)) == bool(stage0_cfg["strict_align"])
        and bool(_sp.get("stage0_require_slope", True)) == bool(stage0_cfg["require_slope"])
        and bool(_sp.get("stage0_bypass_early_dist", False)) == bool(stage0_cfg["bypass_early_dist"])
        and abs(float(_sp.get("stage0_slope_threshold_pct", 0.25)) - float(stage0_cfg["slope_threshold_pct"])) < 1e-6
    )
    if _params_ok:
        _sel_set = {str(s).strip().upper() for s in selected_symbols}
        if "Symbol" in _snap_df.columns:
            raw_df = _snap_df[_snap_df["Symbol"].astype(str).str.upper().isin(_sel_set)].copy().reset_index(drop=True)
        else:
            raw_df = _snap_df.copy()
        base_meta = dict(_snap_meta or {})
        base_meta["snapshot_mode"] = True
        _snap_loaded = True

if not _snap_loaded:
    _scan_skel = st.empty()
    with _scan_skel.container():
        ui_theme.render_skeleton_cards(
            count=6,
            cols=3,
            height_px=86,
            caption=f"Scanning market data for {len(selected_symbols)} F&O symbols (Stage 0 30W Gate + Architecture V2.0)...",
        )
    raw_df, base_meta = get_v2_data(
        selected_symbols,
        timeframe,
        bench_key,
        min_sq_bars=bb_kc_min_bars,
        req_kc=bb_kc_require_kc,
        d_cb=darvas_confirm_bars,
        d_vm=darvas_vol_mult,
        d_max_h=darvas_max_box_pct,
        s0_regime=stage0_cfg["primary_regime"],
        s0_strict=stage0_cfg["strict_align"],
        s0_slope=stage0_cfg["require_slope"],
        s0_slope_thr=stage0_cfg["slope_threshold_pct"],
        s0_bypass=stage0_cfg["bypass_early_dist"],
    )
    _scan_skel.empty()
    base_meta["snapshot_mode"] = False
    if "intraday_cache" in base_meta:
        st.session_state["intraday_cache_v2"] = base_meta["intraday_cache"]
    if "daily_cache" in base_meta:
        st.session_state["daily_cache_v2"] = base_meta["daily_cache"]

def _cb_set_stage0_off():
    st.session_state["sv2_stage0_primary_regime"] = "Off (Show All Stocks)"
    st.session_state["triage_regime_select"] = "Off (Show All Stocks)"


def _cb_relax_strict_align():
    st.session_state["sv2_stage0_strict_align"] = False


def _cb_disable_slope_gate():
    st.session_state["sv2_stage0_require_slope"] = False


if raw_df.empty:
    if base_meta.get("stage0_active") and (base_meta.get("stage0_skipped_0a", 0) + base_meta.get("stage0_skipped_0b", 0)) > 0:
        ui_theme.render_empty_state_card(
            title=f"All {len(selected_symbols)} symbols filtered by Stage 0 ({stage0_cfg['primary_regime']})",
            message=(
                f"Stage 0A Sector skips: <b>{base_meta.get('stage0_skipped_0a', 0)}</b> &bull; "
                f"Stage 0B Stock skips: <b>{base_meta.get('stage0_skipped_0b', 0)}</b>.<br>"
                "Use a quick action below to relax the 30-Week SMA gate and view candidates."
            ),
            icon="🛡️",
        )
        _rec1, _rec2, _rec3 = st.columns(3)
        with _rec1:
            st.button("🔓 Switch 30W Gate Off", key="btn_rec_s0_off", on_click=_cb_set_stage0_off, width="stretch")
        with _rec2:
            st.button("🧩 Uncheck Strict Sector Align", key="btn_rec_s0_unstrict", on_click=_cb_relax_strict_align, width="stretch")
        with _rec3:
            st.button("📐 Disable 4W Slope Filter", key="btn_rec_s0_noslope", on_click=_cb_disable_slope_gate, width="stretch")
    else:
        ui_theme.render_empty_state_card(
            title="No Market Data Returned",
            message="Please check market connectivity or switch Universe preset in the sidebar.",
            icon="⚠️",
        )
    st.stop()

if base_meta.get("stage0_active"):
    st.info(
        f"🛡️ **Stage 0 Dual 30-Week SMA Gatekeeper Active ({stage0_cfg['primary_regime']} | Strict Align: {stage0_cfg['strict_align']}):** "
        f"**{len(raw_df)}** stocks cleared Stage 0 "
        f"(Short-circuited `{base_meta.get('stage0_skipped_0a', 0)}` by Sector 30W & `{base_meta.get('stage0_skipped_0b', 0)}` by Stock 30W before Stage 1 scans)."
    )

_stage0_active_flag = dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg["primary_regime"]) != "OFF"
_stage0_dir_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_cfg["primary_regime"])
raw_df = dual_30w_sma_gatekeeper_engine.suppress_opposite_direction_columns(
    raw_df,
    stage0_cfg["primary_regime"],
    bypass_stage3_early_dist=stage0_cfg["bypass_early_dist"],
)
_stage0_ref_df = raw_df.copy() if not raw_df.empty else pd.DataFrame()
_stage0_passed_syms = (
    set(_stage0_ref_df["Symbol"].astype(str).str.strip().str.upper())
    if (not _stage0_ref_df.empty and "Symbol" in _stage0_ref_df.columns)
    else set()
)


def _filter_by_stage0_syms(df_in: pd.DataFrame | None, sym_col: str = "Symbol") -> pd.DataFrame:
    """Enforce active Stage 0 30W SMA regime across standalone secondary scanners (H&S, 100 EMA, Monday R1/S1)."""
    if df_in is None or df_in.empty:
        return pd.DataFrame() if df_in is None else df_in.copy()
    if not _stage0_active_flag or sym_col not in df_in.columns:
        return df_in
    return df_in[df_in[sym_col].astype(str).str.strip().str.upper().isin(_stage0_passed_syms)].copy().reset_index(drop=True)

# Vectorized Filter Execution
all_df, bull_df, bear_df, stats = apply_screener_v2_filters(
    raw_df,
    bypass_52w_proximity=bypass_52w,
    h1_option_filter=h1_filter,
    require_rvol=require_rvol,
    require_high_delivery=require_delivery,
    oi_buildup_filter=oi_filter,
    pcr_squeeze_filter=pcr_filter,
    money_zone_setup_filter=money_zone_filter,
    mtf_confluence_filter=mtf_confluence,
    fib_confluence_filter=fib_confluence_filter,
    rs_filter=rs_option,
    coiled_spring_filter="Coiled Spring (NR7 or BB Squeeze)" if require_coiled_spring else "All",
    oi_2d_filter=oi_2d_filter,
    swing_high_conviction_filter="High-Conviction Swing Only" if require_high_conviction else "All",
    range_pos_filter=range_pos_choice,
    darvas_filter=darvas_signal_mode,
)
all_df = ensure_decimal_columns(all_df)
if _stage0_dir_bias == "BULL":
    bear_df = bear_df.iloc[0:0].copy()
    stats["bearish_count"] = 0
elif _stage0_dir_bias == "BEAR":
    bull_df = bull_df.iloc[0:0].copy()
    stats["bullish_count"] = 0

# Top-Down Sector Rotation Annotation & Optional Gatekeeper (Spec Section 6)
rot_pipeline_res = get_sector_rotation_summary_cached(
    rot_bench_ticker,
    req_slope=stage0_cfg["require_slope"],
    slope_thr=stage0_cfg["slope_threshold_pct"],
)
rot_summary_df = rot_pipeline_res.get("summary_df", pd.DataFrame())
if not rot_summary_df.empty:
    pre_gate_cnt = len(all_df)
    all_df = sector_rotation_engine.annotate_stocks_with_sector_rotation(all_df, rot_summary_df, symbol_col="Symbol")
    bull_df = sector_rotation_engine.annotate_stocks_with_sector_rotation(bull_df, rot_summary_df, symbol_col="Symbol")
    bear_df = sector_rotation_engine.annotate_stocks_with_sector_rotation(bear_df, rot_summary_df, symbol_col="Symbol")
    all_df = darvas_box_engine.annotate_darvas_sector_confluence(all_df)

    if sector_gate_mode != "Off (Show All Stocks)":
        all_df = sector_rotation_engine.apply_sector_gatekeeper(all_df, sector_gate_mode)
        bull_df = sector_rotation_engine.apply_sector_gatekeeper(bull_df, sector_gate_mode)
        bear_df = sector_rotation_engine.apply_sector_gatekeeper(bear_df, sector_gate_mode)
        stats["total_scanned"] = len(all_df)
        stats["bullish_count"] = 0 if _stage0_dir_bias == "BEAR" else len(bull_df)
        stats["bearish_count"] = 0 if _stage0_dir_bias == "BULL" else len(bear_df)
        st.info(
            f"🔄 **Top-Down Sector Gatekeeper Active ({sector_gate_mode}):** "
            f"Filtered **{pre_gate_cnt}** stocks down to **{len(all_df)}** stocks aligned with confirmed institutional sector rotation."
        )

def _sync_and_filter_snoozed(df: pd.DataFrame) -> pd.DataFrame:
    """Screener V2 Blueprint Sec 1 & 4.1: Filter snoozed tickers until next session or state upgrade."""
    today_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
    snoozed_set = set(st.session_state.get("snoozed_today", set()))
    snoozed_meta = dict(st.session_state.get("snoozed_today_meta", {}))

    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    keep_snoozed: set = set()
    sym_lookup = df.set_index("Symbol") if "Symbol" in df.columns else pd.DataFrame()
    for sym in list(snoozed_set):
        meta_s = snoozed_meta.get(sym, {})
        if meta_s.get("date") != today_ist:
            snoozed_meta.pop(sym, None)
            continue
        if not sym_lookup.empty and sym in sym_lookup.index:
            row_s = sym_lookup.loc[sym]
            if isinstance(row_s, pd.DataFrame):
                row_s = row_s.iloc[0]
            curr_d_state = str(row_s.get("Darvas_State_D", "FORMING"))
            prev_d_state = str(meta_s.get("darvas_state", "FORMING"))
            curr_m_state = str(row_s.get("Master_Structural_State", ""))
            prev_m_state = str(meta_s.get("master_state", ""))
            curr_sc = float(row_s.get("Master_Confluence_Score", 0.0) or 0.0)
            prev_sc = float(meta_s.get("score", 0.0) or 0.0)
            upgraded = (
                (prev_d_state in ("FORMING", "INSIDE_BOX", "NONE") and curr_d_state in ("BREAKOUT", "BREAKDOWN", "RETEST_HOLD_LONG", "RETEST_HOLD_SHORT"))
                or (curr_m_state != prev_m_state and "BREAK" in curr_m_state.upper())
                or (curr_sc >= prev_sc + 10.0)
            )
            if upgraded:
                snoozed_meta.pop(sym, None)
                continue
        keep_snoozed.add(sym)

    st.session_state["snoozed_today"] = keep_snoozed
    st.session_state["snoozed_today_meta"] = snoozed_meta
    if not keep_snoozed or "Symbol" not in df.columns:
        return df.copy()
    return df[~df["Symbol"].isin(keep_snoozed)].copy()


# Part I: NSE F&O Derivatives & Risk Layer Enrichment + Weinstein A/D Breadth Merge
nse_ban_set = get_nse_ban_list_cached()
nse_lot_map = get_nse_lot_sizes_cached()
trading_days_exp = get_nse_trading_days_to_expiry_cached()
_breadth_override_active = bool(st.session_state.get("breadth_throttle_override", False))
_ad_pq_path = getattr(
    parquet_store_engine,
    "MARKET_BREADTH_AD_PARQUET",
    weinstein_ad_breadth_engine.MARKET_BREADTH_AD_PARQUET,
)
_daily_pq_path = parquet_store_engine.DAILY_MULTI_PARQUET
_ad_pq_mtime = _ad_pq_path.stat().st_mtime if _ad_pq_path.exists() else 0.0
_daily_pq_mtime = _daily_pq_path.stat().st_mtime if _daily_pq_path.exists() else 0.0
_ad_df_v2, _ad_sum_v2 = get_weinstein_ad_breadth_cached(_ad_pq_mtime, _daily_pq_mtime)
if (_ad_df_v2 is None or _ad_df_v2.empty) and isinstance(base_meta.get("daily_cache"), dict) and base_meta.get("daily_cache"):
    _ad_df_v2, _ad_sum_v2 = weinstein_ad_breadth_engine.load_or_compute_market_breadth_ad(
        daily_cache=base_meta.get("daily_cache"),
    )
_nifty_struct_v2 = None
if _ad_sum_v2.get("ad_available") and (not _ad_sum_v2.get("nifty_structure_state") or _ad_sum_v2.get("nifty_structure_state") == "NEUTRAL"):
    _n_ohlc_st = get_nifty50_pulse_ohlc_cached()
    if _n_ohlc_st is not None and not _n_ohlc_st.empty:
        _nifty_struct_v2 = weinstein_ad_breadth_engine.compute_nifty_structure_matrix(_n_ohlc_st)
base_meta = {
    **base_meta,
    "market_breadth": weinstein_ad_breadth_engine.merge_ad_breadth_into_market_breadth(
        base_meta.get("market_breadth"),
        _ad_sum_v2,
        nifty_struct=_nifty_struct_v2,
    ),
}
all_df = fno_derivatives_risk_layer.enrich_screener_v2_with_risk_layer(
    all_df,
    daily_cache=base_meta.get("daily_cache", {}),
    ban_list=nse_ban_set,
    lot_sizes=nse_lot_map,
    trading_days_to_expiry=trading_days_exp,
    max_risk_inr=risk_max_inr,
    rollover_days=risk_rollover_days,
    market_breadth_info=base_meta.get("market_breadth"),
    override_breadth_throttle=_breadth_override_active,
    stage0_primary_regime=stage0_cfg["primary_regime"],
    bypass_stage3_early_dist=stage0_cfg["bypass_early_dist"],
)
all_df = stage3_52w_high_50ema_short_engine.annotate_stage3_confluence_and_risk(
    all_df,
    ban_list=nse_ban_set,
    lot_sizes=nse_lot_map,
    trading_days_to_expiry=trading_days_exp,
    max_risk_inr=risk_max_inr,
    rollover_days=max(8, int(risk_rollover_days)),
)
all_df = dual_30w_sma_gatekeeper_engine.suppress_opposite_direction_columns(
    all_df,
    stage0_cfg["primary_regime"],
    bypass_stage3_early_dist=stage0_cfg["bypass_early_dist"],
)
all_df = master_confluence_dedup.enrich_master_confluence_df(
    all_df,
    stage0_primary_regime=stage0_cfg["primary_regime"],
    bypass_stage3_early_dist=stage0_cfg["bypass_early_dist"],
)
if (not _snap_loaded) or ("confluence_score" not in all_df.columns) or ("playbook" not in all_df.columns):
    all_df = confluence_screener_engine.enrich_confluence_playbook_df(
        all_df,
        daily_cache=base_meta.get("daily_cache", {}),
        allow_early_dist_override=stage0_cfg["bypass_early_dist"],
    )

# Persist compact snapshot atomically on Full Universe live scan only (never overwrite with subset scans)
if not _snap_loaded and not all_df.empty and universe_choice == "Full F&O Universe (180+)":
    try:
        _hc_tmp = int((pd.to_numeric(all_df["Master_Confluence_Score"], errors="coerce").fillna(0.0) >= 65.0).sum())
        _save_meta = {
            **{k: v for k, v in base_meta.items() if k not in ("intraday_cache", "daily_cache")},
            "funnel_counts": {
                "total_fno": int(base_meta.get("total_universe_count", len(selected_symbols))),
                "cleared_sectors": int(base_meta.get("stage0a_passed_count", len(selected_symbols))),
                "aligned_30w": int(base_meta.get("stage0b_passed_count", len(raw_df))),
                "high_confluence": _hc_tmp,
            },
            "snapshot_params": {
                "universe_choice": universe_choice,
                "universe_symbols_count": int(len(selected_symbols)),
                "timeframe": timeframe,
                "stage0_primary_regime": stage0_cfg["primary_regime"],
                "stage0_strict_align": stage0_cfg["strict_align"],
                "stage0_require_slope": stage0_cfg["require_slope"],
                "stage0_slope_threshold_pct": stage0_cfg["slope_threshold_pct"],
                "stage0_bypass_early_dist": bool(stage0_cfg["bypass_early_dist"]),
            },
        }
        parquet_store_engine.save_screener_snapshot(all_df, _save_meta)
    except Exception:
        pass

# Spec Section 8 & Blueprint Sec 1: Pinned Live Breadth Throttle Pill + Override Popover
dual_30w_sma_gatekeeper_engine.render_live_breadth_throttle_pill(
    base_meta.get("market_breadth"),
    override_key="breadth_throttle_override",
)

# ----------------- Top Hero KPI Row (4 Clean Primary Metrics) -----------------
ui_theme.render_bento_kpi_grid(
    [
        {"label": "Total Scanned", "value": stats.get("total_scanned", 0), "color": "#64B5F6"},
        {"label": "Bullish Breakouts", "value": stats.get("bullish_count", 0), "color": "#00E676"},
        {"label": "Bearish Breakdowns", "value": stats.get("bearish_count", 0), "color": "#FF5252"},
        {"label": "⭐ High-Conviction", "value": stats.get("swing_high_conviction_count", 0), "color": "#FFD54F"},
    ],
    desktop_cols=4,
    mobile_cols=2,
    margin_bottom="10px",
)

with st.expander("📊 More Strategy & Fib Counts (12 Metrics)", expanded=False):
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "MTF Confluences", "value": stats.get("mtf_confluence_count", 0), "color": "#AB47BC"},
            {"label": "RVOL ≥ 1.5x", "value": stats.get("rvol_count", 0), "color": "#FF9800"},
            {"label": "Monday Money Zone", "value": stats.get("forward_mz_count", 0), "color": "#00E5FF"},
            {"label": "MTF Fib Clusters", "value": stats.get("fib_clusters_count", 0), "color": "#FFD54F"},
            {"label": "VP + Golden Pocket", "value": stats.get("vol_fib_count", 0), "color": "#FFB300"},
            {"label": "15m Wick Rejection", "value": stats.get("fib_rejection_count", 0), "color": "#26A69A"},
        ],
        desktop_cols=6,
        mobile_cols=2,
        margin_bottom="8px",
    )
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "Golden Pivots", "value": stats.get("golden_pivot_count", 0), "color": "#66BB6A"},
            {"label": "Camarilla Traps", "value": stats.get("camarilla_trap_count", 0), "color": "#FF7043"},
            {"label": "Weekly CPR & Fib Exp", "value": stats.get("weekly_cpr_fib_count", 0), "color": "#AB47BC"},
            {"label": "⚡ Coiled Springs", "value": stats.get("coiled_spring_count", 0), "color": "#00E5FF"},
            {"label": "🚀 RS Outperforming", "value": stats.get("rs_outperforming_count", 0), "color": "#00E676"},
            {"label": "📈 2D Long Buildup", "value": stats.get("long_buildup_2d_count", 0), "color": "#AB47BC"},
        ],
        desktop_cols=6,
        mobile_cols=2,
        margin_bottom="4px",
    )

@st.dialog("📈 Quick Deep Dive & Guardrails", width="large")
def _render_quick_inspect_dialog(sym: str, df_source: pd.DataFrame, s0_cfg: Dict[str, Any]):
    """Tap-to-Inspect Quick Deep Dive modal without switching across tabs."""
    row_s = None
    if df_source is not None and not df_source.empty and "Symbol" in df_source.columns and sym in df_source["Symbol"].values:
        row_s = df_source[df_source["Symbol"] == sym].iloc[0]
        dual_30w_sma_gatekeeper_engine.render_stage0_deep_dive_warnings(row_s)
        _stk_atr_m = row_s.get("Stock_30W_ATR_Mult", np.nan)
        _sec_atr_m = row_s.get("Sector_30W_ATR_Mult", np.nan)
        _p_sec_lbl = str(row_s.get("Parent_Sector", "Sector") or "Sector").replace("NIFTY_", "").replace("_", " ").title()
        if pd.notna(_stk_atr_m) or pd.notna(_sec_atr_m):
            _fig_dlg_rb = dual_30w_sma_gatekeeper_engine.build_rubber_band_gauge_figure(
                stock_atr_mult=_stk_atr_m,
                sector_atr_mult=_sec_atr_m,
                stock_label=sym,
                sector_label=_p_sec_lbl,
                stock_dist_pct=row_s.get("Stock_30W_Dist%"),
                sector_dist_pct=row_s.get("Sector_30W_Dist%"),
                compact=True,
            )
            st.plotly_chart(_fig_dlg_rb, key=f"dlg_rb_gauge_{sym}", width="stretch", config={"displayModeBar": False, "scrollZoom": False})

    df_d = parquet_store_engine.load_ticker_history_lazy(sym, parquet_path=parquet_store_engine.DAILY_MULTI_PARQUET, engine="polars")
    if df_d is None or df_d.empty:
        df_d = st.session_state.get("daily_cache_v2", {}).get(sym)
    if df_d is not None and not df_d.empty:
        c_slice = df_d.tail(180).copy()
        fig_d = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24])
        fig_d.add_trace(go.Candlestick(
            x=c_slice.index, open=c_slice["Open"], high=c_slice["High"], low=c_slice["Low"], close=c_slice["Close"],
            name=sym, increasing_line_color="#00E676", decreasing_line_color="#FF5252",
        ), row=1, col=1)
        dual_30w_sma_gatekeeper_engine.add_slope_colored_30w_sma_ribbon(
            fig_d, df_daily_full=df_d, plot_index=c_slice.index,
            slope_lookback_weeks=4, slope_threshold_pct=float(s0_cfg.get("slope_threshold_pct", 0.25)),
            chop_band_pct=1.5, row=1, col=1,
        )
        fig_d.add_trace(go.Bar(x=c_slice.index, y=c_slice["Volume"], name="Volume", marker_color="#455A64"), row=2, col=1)
        fig_d.update_layout(
            title=f"{sym} • Daily 180-Bar + 30W Ribbon",
            template="plotly_dark",
            height=430,
            margin=dict(l=8, r=8, t=34, b=12),
            xaxis_rangeslider_visible=False,
            dragmode=False,
            legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5, font=dict(size=9)),
        )
        st.plotly_chart(fig_d, key=f"dlg_chart_{sym}", width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    else:
        st.info("Daily OHLCV unavailable in local cache; open Tab 4 (Interactive Chart) to download on-demand.")

    _dc1, _dc2, _dc3, _dc4 = st.columns(4, gap="small")
    with _dc1:
        st.link_button("📈 TradingView ↗", f"https://www.tradingview.com/chart/?symbol=NSE:{sym}", width="stretch")
    with _dc2:
        if row_s is not None and float(row_s.get("Plan_Entry", 0.0) or 0.0) > 0:
            if st.button("📌 Track Setup", key=f"dlg_track_{sym}", width="stretch"):
                res_log = trade_journal_engine.log_trade_setup({
                    "symbol": sym,
                    "direction": str(row_s.get("Risk_Direction", row_s.get("Master_Direction", "BULLISH"))),
                    "setup_type": str(row_s.get("Primary_Setup_Type", "Quick Inspect")),
                    "score": float(row_s.get("Master_Confluence_Score", 0.0) or 0.0),
                    "entry": float(row_s.get("Plan_Entry", 0.0) or 0.0),
                    "sl": float(row_s.get("Plan_SL", 0.0) or 0.0),
                    "t1": float(row_s.get("Plan_T1", 0.0) or 0.0),
                    "t2": float(row_s.get("Plan_T2", 0.0) or 0.0),
                    "contract_series": str(row_s.get("Contract_Series", "CURRENT_MONTH")),
                    "ivp_tag": str(row_s.get("IVP_Tag", "Normal IV")),
                    "lots": max(1, int(row_s.get("Recommended_Lots", 1) or 1)),
                })
                st.toast(f"Logged #{res_log['trade_id']} ({sym})!")
        else:
            st.caption("No trade plan")
    with _dc3:
        if st.button(f"💤 Snooze", key=f"dlg_snooze_{sym}", width="stretch"):
            _s_set = set(st.session_state.get("snoozed_today", set()))
            _s_meta = dict(st.session_state.get("snoozed_today_meta", {}))
            _s_set.add(sym)
            _s_meta[sym] = {
                "date": datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d"),
                "darvas_state": str(row_s.get("Darvas_State_D", "FORMING")) if row_s is not None else "FORMING",
                "master_state": str(row_s.get("Master_Structural_State", "")) if row_s is not None else "",
                "score": float(row_s.get("Master_Confluence_Score", 0.0) or 0.0) if row_s is not None else 0.0,
            }
            st.session_state["snoozed_today"] = _s_set
            st.session_state["snoozed_today_meta"] = _s_meta
            st.rerun()
    with _dc4:
        if st.button("🎯 Full Chart Tab", key=f"dlg_focus_{sym}", width="stretch"):
            st.session_state["selected_ticker"] = sym
            st.toast(f"Selected {sym} for Charts tab.")


# ----------------- Gatekeeper Funnel Micro-Bar & Top 5 Leaderboard (Parallel Fragment) -----------------
@st.fragment(parallel=True)
def render_funnel_and_leaderboard_fragment(df_full: pd.DataFrame, meta_info: Dict[str, Any], raw_count: int, total_sel: int):
    f_counts = meta_info.get("funnel_counts", {})
    n_total = int(f_counts.get("total_fno", meta_info.get("total_universe_count", total_sel)) or total_sel)
    n_sec = int(f_counts.get("cleared_sectors", meta_info.get("stage0a_passed_count", max(0, n_total - int(meta_info.get("stage0_skipped_0a", 0))))))
    n_30w = int(f_counts.get("aligned_30w", meta_info.get("stage0b_passed_count", raw_count)))
    active_all_df = _sync_and_filter_snoozed(df_full)
    top5_master_df = master_confluence_dedup.get_top5_master_leaderboard(active_all_df, min_score=65.0, top_n=5)
    n_hc = int((pd.to_numeric(active_all_df["Master_Confluence_Score"], errors="coerce").fillna(0.0) >= 65.0).sum()) if ("Master_Confluence_Score" in active_all_df.columns and not active_all_df.empty) else 0

    # Blueprint Sec 1: Clickable 1-line Gatekeeper Funnel Micro-Bar
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.2, 1.35, 1.35, 1.45, 1.15])
    with fc1:
        if st.button(f"📊 {n_total} F&O", key="funnel_btn_total", width="stretch", help="All selected F&O symbols"):
            st.session_state["funnel_inspect_stage"] = None
    with fc2:
        if st.button(f"→ {n_sec} Cleared Sectors", key="funnel_btn_0a", width="stretch", help="Click to inspect tickers excluded at Stage 0A (Sector 30W)"):
            st.session_state["funnel_inspect_stage"] = None if st.session_state.get("funnel_inspect_stage") == "stage0a" else "stage0a"
    with fc3:
        if st.button(f"→ {n_30w} Aligned 30W", key="funnel_btn_0b", width="stretch", help="Click to inspect tickers excluded at Stage 0B (Stock 30W)"):
            st.session_state["funnel_inspect_stage"] = None if st.session_state.get("funnel_inspect_stage") == "stage0b" else "stage0b"
    with fc4:
        if st.button(f"→ {n_hc} High-Confluence", key="funnel_btn_hc", width="stretch", help="Click to inspect Aligned 30W tickers below Score 65"):
            st.session_state["funnel_inspect_stage"] = None if st.session_state.get("funnel_inspect_stage") == "low_conf" else "low_conf"
    with fc5:
        snoozed_cnt = len(st.session_state.get("snoozed_today", set()))
        if snoozed_cnt > 0:
            if st.button(f"💤 Unsnooze ({snoozed_cnt})", key="btn_unsnooze_all", width="stretch", help="Restore all snoozed tickers to Leaderboard"):
                st.session_state["snoozed_today"] = set()
                st.session_state["snoozed_today_meta"] = {}
                st.rerun(scope="fragment")
        else:
            snap_tag = "⚡ Parquet <10ms" if meta_info.get("snapshot_mode") else "🔄 Live Scan"
            st.caption(f"`{snap_tag}`")

    insp_stage = st.session_state.get("funnel_inspect_stage")
    if insp_stage == "stage0a":
        ex_0a = meta_info.get("stage0a_excluded", [])
        st.markdown("**🔍 Stage 0A Filtered-Out Tickers (Misaligned Sector 30W SMA):**")
        if ex_0a:
            st.dataframe(pd.DataFrame(ex_0a), key="funnel_excl_0a_grid", width="stretch", height=200, hide_index=True)
        else:
            st.info("No tickers filtered at Stage 0A (or Stage 0A short-circuit is OFF).")
    elif insp_stage == "stage0b":
        ex_0b = meta_info.get("stage0b_excluded", [])
        st.markdown("**🔍 Stage 0B Filtered-Out Tickers (Stock 30W SMA / 4W Slope Mismatch):**")
        if ex_0b:
            st.dataframe(pd.DataFrame(ex_0b), key="funnel_excl_0b_grid", width="stretch", height=200, hide_index=True)
        else:
            st.info("No tickers filtered at Stage 0B.")
    elif insp_stage == "low_conf":
        low_df = pd.DataFrame(meta_info.get("low_confluence_excluded", []))
        if low_df.empty and not active_all_df.empty and "Master_Confluence_Score" in active_all_df.columns:
            low_sub = active_all_df[pd.to_numeric(active_all_df["Master_Confluence_Score"], errors="coerce").fillna(0.0) < 65.0]
            keep_c = [c for c in ("Symbol", "Parent_Sector", "Master_Confluence_Score", "Aligned_Regime", "Stock_30W_Dist%") if c in low_sub.columns]
            low_df = low_sub[keep_c].head(60)
        st.markdown("**🔍 Aligned 30W Tickers Below Score 65 Threshold:**")
        if not low_df.empty:
            st.dataframe(low_df, key="funnel_excl_hc_grid", width="stretch", height=200, hide_index=True)
        else:
            st.info("All Stage 0 aligned stocks currently qualify with Score ≥ 65.")

    st.markdown("#### 🏆 Master Confluence Top 5 Setups Leaderboard (Score ≥ 65)")
    view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
    if not top5_master_df.empty:
        lb_cols = [
            "Symbol", "LTP", "Chg%", "Aligned_Regime", "Stock_30W_Slope%", "Stock_30W_SMA", "Stock_30W_Dist%",
            "Playbook_Tag", "Sub_Stage", "Clear_Air_Tag", "Stage1_Base_Weeks",
            "Stock_30W_ATR_Mult", "Weekly_Confirm_Status", "Chop_Zone_Badge", "Freshness_Tag", "ATR%_14D", "UD_Vol_Ratio_50D", "Extended_Flag",
            "Master_Confluence_Score", "Master_Direction",
            "Master_Structural_State", "Darvas_Stack_State_D", "Darvas_Upgrade_Signal_D",
            "Darvas_Trap_SL_D", "Darvas_Trap_Target_D", "Master_Score_Breakdown",
            "Plan_Entry", "Plan_SL", "Plan_T1", "Sizing_Status",
        ]
        avail_lb_cols = [c for c in lb_cols if c in top5_master_df.columns]
        if view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(top5_master_df, max_cards=5, selected_sym=st.session_state.get("selected_ticker"))
            _btn_cols = st.columns(min(5, len(top5_master_df)), gap="small")
            for idx_b, (_, r_b) in enumerate(top5_master_df.iterrows()):
                sym_b = str(r_b["Symbol"])
                with _btn_cols[idx_b]:
                    if st.button(f"📈 {sym_b}", key=f"lb_card_insp_{sym_b}", width="stretch"):
                        st.session_state["selected_ticker"] = sym_b
                        st.session_state["inspect_dialog_sym"] = sym_b
                        st.rerun(scope="app")
        else:
            disp_lb_cols = (
                ui_theme.get_compact_table_columns("leaderboard", avail_lb_cols)
                if view_mode == "📋 Compact (6 Cols)"
                else avail_lb_cols
            )
            st.caption("Tap any row and click Quick Inspect (or switch to Tab 4). Matrix: Structure (30) + Location (25) + Volatility (20) + Macro Flow (15) + Derivatives (10).")
            lb_event = st.dataframe(
                top5_master_df[disp_lb_cols],
                key="confluence_leaderboard_grid",
                on_select="rerun",
                selection_mode="single-row",
                width="stretch",
                height=225,
                hide_index=True,
            )
            if getattr(lb_event, "selection", None) and lb_event.selection.rows:
                sel_idx = lb_event.selection.rows[0]
                if 0 <= sel_idx < len(top5_master_df):
                    st.session_state["selected_ticker"] = str(top5_master_df.iloc[sel_idx]["Symbol"])
            _insp_sym = st.session_state.get("selected_ticker")
            if not _insp_sym or _insp_sym not in top5_master_df["Symbol"].values:
                _insp_sym = str(top5_master_df.iloc[0]["Symbol"])
            if st.button(f"📈 Quick Inspect: {_insp_sym}", key="btn_lb_quick_inspect"):
                st.session_state["selected_ticker"] = _insp_sym
                st.session_state["inspect_dialog_sym"] = _insp_sym
                st.rerun(scope="app")
    else:
        ui_theme.render_empty_state_card(
            title="No Top-5 Setups Reaching Confluence ≥ 65",
            message="All aligned setups are below Score 65 or snoozed for today. Adjust Stage 0 / Snooze above to inspect candidates.",
            icon="🏆",
        )


if st.session_state.get("sv2_watchlist_first", False) and not all_df.empty:
    try:
        _tg_wl_syms = telegram_bot_watchlist.get_watchlist_for_chat() or []
    except Exception:
        _tg_wl_syms = []
    try:
        _em_wl_syms = spot_fut_email_alerts.load_email_alert_config().get("watchlist_symbols", []) or []
    except Exception:
        _em_wl_syms = []
    _default_wl = list(dict.fromkeys([*(_tg_wl_syms), *(_em_wl_syms)]))
    if not _default_wl:
        _default_wl = list(TOP_30_LIQUID[:5])

    _wl_options = sorted(set(get_fo_universe()) | set(all_df["Symbol"].astype(str).tolist()) | set(_default_wl))
    if "sv2_focus_watchlist_syms" not in st.session_state:
        st.session_state["sv2_focus_watchlist_syms"] = [s for s in _default_wl if s in _wl_options]

    _active_wl = [s for s in st.session_state.get("sv2_focus_watchlist_syms", []) if s in _wl_options]
    st.markdown(
        f'<div class="watchlist-focus-bar">'
        f'<strong style="color:#FDE047;">⭐ Watchlist-First Focus Mode</strong> '
        f'<span style="color:#CBD5E1; font-size:0.84rem;">({len(_active_wl)} symbol(s) pinned from Telegram/Email & Quick Focus)</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    _wfc1, _wfc2, _wfc3 = st.columns([1.4, 1.4, 1.2], gap="small")
    with _wfc1:
        with st.popover(f"✏️ Edit Focus Watchlist ({len(_active_wl)})", width="stretch"):
            st.multiselect(
                "Pinned Watchlist Symbols",
                options=_wl_options,
                key="sv2_focus_watchlist_syms",
                help="Syncs locally for instant triage across tables & Signal Cards.",
            )
    with _wfc2:
        st.checkbox(
            "🎯 Filter All Tabs to Watchlist Only",
            key="sv2_wl_strict_filter",
            help="When enabled, narrows Leaderboard and downstream strategy tabs to your watchlist symbols.",
        )
    with _wfc3:
        _wl_inspect_cand = [s for s in _active_wl if s in all_df["Symbol"].values]
        if _wl_inspect_cand and st.button(f"📈 Inspect: {_wl_inspect_cand[0]}", key="btn_wl_quick_inspect", width="stretch"):
            st.session_state["selected_ticker"] = _wl_inspect_cand[0]
            st.session_state["inspect_dialog_sym"] = _wl_inspect_cand[0]
            st.rerun()

    _wl_df = all_df[all_df["Symbol"].isin(_active_wl)].copy()
    if not _wl_df.empty:
        if "Master_Confluence_Score" in _wl_df.columns:
            _wl_df = _wl_df.sort_values(by="Master_Confluence_Score", ascending=False)
        _wl_view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
        if _wl_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(_wl_df, max_cards=15, selected_sym=st.session_state.get("selected_ticker"))
        else:
            _wl_cols = [
                "Symbol", "LTP", "Chg%", "Aligned_Regime", "Master_Confluence_Score",
                "MTF_Signal", "Plan_Entry", "Plan_SL", "Plan_T1", "Sizing_Status",
            ]
            _avail_wl_cols = [c for c in _wl_cols if c in _wl_df.columns]
            _disp_wl_cols = (
                ui_theme.get_compact_table_columns("leaderboard", _avail_wl_cols)
                if _wl_view_mode == "📋 Compact (6 Cols)"
                else _avail_wl_cols
            )
            st.dataframe(
                _wl_df[_disp_wl_cols],
                key="sv2_watchlist_focus_grid",
                width="stretch",
                height=min(280, max(140, 48 + len(_wl_df) * 35)),
                hide_index=True,
            )
    else:
        ui_theme.render_empty_state_card(
            title="No Pinned Watchlist Symbols in Active Scan",
            message="Switch Universe to Full F&O (180+) or relax Stage 0 Gate to view all pinned watchlist stocks.",
            icon="⭐",
        )

    if st.session_state.get("sv2_wl_strict_filter", False) and _active_wl:
        all_df = _wl_df.copy()

render_funnel_and_leaderboard_fragment(all_df, base_meta, len(raw_df), len(selected_symbols))

if st.session_state.get("inspect_dialog_sym"):
    _dlg_sym = st.session_state.pop("inspect_dialog_sym")
    _render_quick_inspect_dialog(_dlg_sym, all_df, stage0_cfg)

# ----------------- 1-Line Quick Search & Filter Bar Above Main Tabs -----------------
if not all_df.empty:
    _qf1, _qf2 = st.columns([1.4, 2.6], gap="small")
    with _qf1:
        sv2_quick_search = st.text_input(
            "Search Ticker",
            value="",
            placeholder="🔍 Search ticker (e.g. RELIANCE, TCS)...",
            key="sv2_quick_search",
            label_visibility="collapsed",
        ).strip().upper()
    with _qf2:
        sv2_dir_filter = st.segmented_control(
            "Quick Filter",
            options=["All", "🟢 Bullish", "🔴 Bearish", "🔥 Score ≥ 70", "🪙 .70 / .75"],
            default="All",
            required=True,
            key="sv2_dir_filter",
            label_visibility="collapsed",
        ) or "All"

    if sv2_quick_search:
        all_df = all_df[all_df["Symbol"].astype(str).str.upper().str.contains(sv2_quick_search, na=False)].copy()
    if sv2_dir_filter == "🟢 Bullish" and not all_df.empty:
        _b_mask = (all_df.get("Bullish_Breakout", False) == True) | (
            all_df.get("Master_Direction", pd.Series("", index=all_df.index)).astype(str).str.upper().str.contains("BULL|LONG")
        )
        all_df = all_df[_b_mask].copy()
    elif sv2_dir_filter == "🔴 Bearish" and not all_df.empty:
        _s_mask = (all_df.get("Bearish_Breakdown", False) == True) | (
            all_df.get("Master_Direction", pd.Series("", index=all_df.index)).astype(str).str.upper().str.contains("BEAR|SHORT")
        )
        all_df = all_df[_s_mask].copy()
    elif sv2_dir_filter == "🔥 Score ≥ 70" and not all_df.empty and "Master_Confluence_Score" in all_df.columns:
        all_df = all_df[pd.to_numeric(all_df["Master_Confluence_Score"], errors="coerce").fillna(0.0) >= 70.0].copy()
    elif sv2_dir_filter == "🪙 .70 / .75" and not all_df.empty:
        all_df = ensure_decimal_columns(all_df)
        if "Has_Exact_Decimal_70_75" in all_df.columns:
            all_df = all_df[all_df["Has_Exact_Decimal_70_75"] == True].copy()

# ----------------- Main View Tabs (Short Clean Labels) -----------------
tab1, tab_playbooks, tab_30w_slope, tab3, tab_mon_r1_s1, tab_fib, tab2, tab_swing, tab_market_pulse, tab_risk, tab4, tab5 = st.tabs([
    "🎯 Breakouts",
    "🧩 Playbooks",
    "📐 30W Slope",
    "🔮 Money Zone",
    "📅 Mon R1/S1",
    "📐 Fibonacci",
    "📊 Vol & OI",
    "🚀 Swing",
    "📡 Market Pulse",
    "🛡️ Risk & Journal",
    "📈 Charts",
    "📜 Spec"
], key="main_v2_tabs", on_change="rerun")

# =====================================================================
# TAB 30W SLOPE: UNFILTERED 30-WEEK MOVING AVERAGE & SLOPE (ALL STOCKS)
# =====================================================================
with tab_30w_slope:
    st.markdown("#### 📐 Unfiltered 30-Week Moving Average & Slope Checker (No Strategy Filters)")
    st.caption(
        "Displays exact **30W SMA**, **30W Slope % (4W)**, **Slope Trend** (`RISING` / `FALLING` / `FLAT`), and distance for "
        "**every stock** in the active universe plus any custom NSE symbol — **zero** Stage 0, Sector, Volume, or Breakout exclusions."
    )

    _s30_c1, _s30_c2, _s30_c3 = st.columns([1.9, 1.3, 1.8], gap="small")
    with _s30_c1:
        _custom_slope_raw = st.text_input(
            "Search NSE Stock(s) (any symbol, comma-separated)",
            value="",
            placeholder="e.g. RELIANCE or TCS, CDSL (empty = all)",
            key="unfiltered_30w_custom_syms",
            help="Leave empty to view the full active universe. Enter specific symbol(s) (even non-F&O) to view ONLY those stock(s).",
        )
    with _s30_c2:
        _stage_filter_opt = st.selectbox(
            "Stage Filter",
            options=["All Stages", "Stage 1", "Stage 2", "Stage 3", "Stage 4"],
            index=0,
            key="unfiltered_30w_stage_filter",
            help="Filter stocks by Stan Weinstein 30W SMA Stage (Stage 1: Basing, Stage 2: Advancing, Stage 3: Topping, Stage 4: Declining).",
        )
    with _s30_c3:
        _slope_dir_opt = st.segmented_control(
            "Slope Filter",
            options=["All (Unfiltered)", "📈 Rising", "📉 Falling", "➖ Flat"],
            default="All (Unfiltered)",
            required=True,
            key="unfiltered_30w_dir_filter",
        ) or "All (Unfiltered)"

    _custom_syms_list: list[str] = []
    for _tok in str(_custom_slope_raw or "").replace(";", ",").split(","):
        _clean_t = _tok.replace(".NS", "").strip().upper()
        if _clean_t and _clean_t not in _custom_syms_list:
            _custom_syms_list.append(_clean_t)

    _base_daily_map: Dict[str, pd.DataFrame] = {}
    if isinstance(st.session_state.get("daily_cache_v2"), dict):
        _base_daily_map.update(st.session_state["daily_cache_v2"])
    if len(_base_daily_map) < len(selected_symbols) and parquet_store_engine.DAILY_MULTI_PARQUET.exists():
        try:
            _pq_d_mtime = float(parquet_store_engine.DAILY_MULTI_PARQUET.stat().st_mtime)
        except OSError:
            _pq_d_mtime = 0.0
        _pq_d_map = load_daily_map_from_parquet_cached(str(parquet_store_engine.DAILY_MULTI_PARQUET), _pq_d_mtime)
        for _k_s, _v_df in _pq_d_map.items():
            if _k_s not in _base_daily_map:
                _base_daily_map[_k_s] = _v_df

    _missing_for_1y = [s for s in selected_symbols if str(s).replace(".NS", "").strip().upper() not in _base_daily_map]
    _df_1y_slope = get_daily_1y_data_cached(tuple(selected_symbols)) if _missing_for_1y else None

    _universe_clean_syms = [str(x).replace(".NS", "").strip().upper() for x in selected_symbols]
    _all_known_fo = {str(x).replace(".NS", "").strip().upper() for x in get_fo_universe()} | set(_universe_clean_syms)
    _compact_known_map: Dict[str, str] = {
        "".join(ch for ch in s if ch.isalnum()): s for s in sorted(_all_known_fo)
    }
    _compact_known_map.update({
        "STATEBANK": "SBIN",
        "STATEBANKOFINDIA": "SBIN",
        "TATAMOTORS": "TMPV",
        "ZOMATO": "ETERNAL",
        "KOTAKBANK": "KOTAKBANK",
        "KOTAKMAHINDRABANK": "KOTAKBANK",
        "LT": "LT",
        "LARSENTOURBO": "LT",
        "MM": "M&M",
    })
    _matched_search_syms: list[str] = []
    _fetch_custom_syms: list[str] = []
    if _custom_syms_list:
        for _q_tok in _custom_syms_list:
            _q_compact = "".join(ch for ch in _q_tok if ch.isalnum())
            _resolved_tok = (
                _q_tok if _q_tok in _all_known_fo
                else _compact_known_map.get(_q_compact, "")
            )
            if _resolved_tok:
                if _resolved_tok not in _matched_search_syms:
                    _matched_search_syms.append(_resolved_tok)
                if _resolved_tok not in _base_daily_map and _resolved_tok not in _universe_clean_syms:
                    _fetch_custom_syms.append(_resolved_tok)
            else:
                _sub_hits = [
                    u for u in sorted(_all_known_fo)
                    if (_q_tok in u) or (_q_compact and len(_q_compact) >= 3 and _q_compact in "".join(c for c in u if c.isalnum()))
                ]
                if _sub_hits:
                    for _h in _sub_hits:
                        if _h not in _matched_search_syms:
                            _matched_search_syms.append(_h)
                        if _h not in _base_daily_map and _h not in _universe_clean_syms:
                            _fetch_custom_syms.append(_h)
                else:
                    _clean_custom = "".join(_q_tok.split())
                    if _clean_custom not in _matched_search_syms:
                        _matched_search_syms.append(_clean_custom)
                    if _clean_custom not in _base_daily_map:
                        _fetch_custom_syms.append(_clean_custom)
        _now_ist_30w = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
        _today_ist_30w = _now_ist_30w.date()
        _past_close_30w = (_now_ist_30w.hour, _now_ist_30w.minute) >= (15, 35)
        for _chk_s in _matched_search_syms:
            _df_chk = _base_daily_map.get(_chk_s)
            _needs_fresh = _df_chk is None or _df_chk.empty
            if (not _needs_fresh) and _past_close_30w and _now_ist_30w.weekday() < 5:
                try:
                    _last_dt = pd.to_datetime(_df_chk.index[-1]).date()
                    if _last_dt < _today_ist_30w:
                        _needs_fresh = True
                except Exception:
                    pass
            if _needs_fresh and _chk_s not in _fetch_custom_syms:
                _fetch_custom_syms.append(_chk_s)
        if _fetch_custom_syms:
            _fresh_custom_map = fetch_custom_daily_1y_cached(tuple(_fetch_custom_syms))
            for _fk, _fv in _fresh_custom_map.items():
                if isinstance(_fv, pd.DataFrame) and not _fv.empty:
                    _base_daily_map[_fk] = _fv
        _all_check_syms = _matched_search_syms
    else:
        _all_check_syms = _universe_clean_syms

    _ltp_map_30w = (
        dict(zip(raw_df["Symbol"].astype(str).str.upper(), raw_df["LTP"]))
        if (not raw_df.empty and "Symbol" in raw_df.columns and "LTP" in raw_df.columns)
        else {}
    )
    _slope_all_df = dual_30w_sma_gatekeeper_engine.build_unfiltered_30w_slope_table(
        symbols=_all_check_syms,
        df_1y=_df_1y_slope,
        daily_map=_base_daily_map,
        slope_threshold_pct=float(stage0_cfg.get("slope_threshold_pct", 0.25)),
        live_ltp_map=_ltp_map_30w,
    )

    if _slope_all_df.empty:
        st.info("ℹ️ Daily price history not available yet for these symbols. Verify market feed or type an NSE symbol above.")
    else:
        _slope_view = _slope_all_df.copy()
        if _stage_filter_opt != "All Stages" and "Weinstein_Stage" in _slope_view.columns:
            _slope_view = _slope_view[_slope_view["Weinstein_Stage"] == _stage_filter_opt].copy()
        if _slope_dir_opt.startswith("📈"):
            _slope_view = _slope_view[_slope_view["Stock_30W_Slope"] == "RISING"].copy()
        elif _slope_dir_opt.startswith("📉"):
            _slope_view = _slope_view[_slope_view["Stock_30W_Slope"] == "FALLING"].copy()
        elif _slope_dir_opt.startswith("➖"):
            _slope_view = _slope_view[_slope_view["Stock_30W_Slope"] == "FLAT"].copy()

        _n_tot_30w = len(_slope_view)
        _n_rise_30w = int((_slope_view["Stock_30W_Slope"] == "RISING").sum()) if not _slope_view.empty else 0
        _n_fall_30w = int((_slope_view["Stock_30W_Slope"] == "FALLING").sum()) if not _slope_view.empty else 0
        _n_flat_30w = int((_slope_view["Stock_30W_Slope"] == "FLAT").sum()) if not _slope_view.empty else 0

        ui_theme.render_bento_kpi_grid(
            [
                {"label": "Matching Stocks", "value": _n_tot_30w, "color": "#60A5FA"},
                {"label": "📈 Rising 30W Slope", "value": _n_rise_30w, "color": "#10B981"},
                {"label": "📉 Falling 30W Slope", "value": _n_fall_30w, "color": "#FB7185"},
                {"label": "➖ Flat 30W Slope", "value": _n_flat_30w, "color": "#94A3B8"},
            ],
            desktop_cols=4,
            mobile_cols=2,
            margin_bottom="10px",
        )

        if not _slope_view.empty:
            _slope_view = _slope_view.sort_values(
                by=["Stock_30W_Slope%"], ascending=[False], na_position="last"
            ).reset_index(drop=True)

        _slope_fmt = {
            "LTP": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "Stock_30W_Slope%": "{:+.2f}%",
            "Stock_30W_SMA": "₹{:.2f}",
            "Stock_30W_Dist%": "{:+.2f}%",
        }
        _slope_view_mode = str(st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0]) or _VIEW_MODE_OPTS[0])
        _is_slope_mobile = bool(
            st.session_state.get("sv2_mobile_preset", False)
            or st.session_state.get("tab4_compact_chart", False)
            or _slope_view_mode == "📱 Signal Cards"
        )
        if _slope_view.empty:
            st.info(f"ℹ️ No stocks match Stage `{_stage_filter_opt}` and Slope `{_slope_dir_opt}`. Switch Stage Filter back to `All Stages` or adjust Slope Filter above.")
        elif _slope_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(_slope_view, max_cards=30, selected_sym=st.session_state.get("unfiltered_30w_chart_sym"))
        else:
            _disp_slope_cols = (
                ui_theme.get_compact_table_columns("slope_30w", list(_slope_view.columns))
                if _slope_view_mode == "📋 Compact (6 Cols)"
                else list(_slope_view.columns)
            )
            _disp_slope_df = _slope_view[_disp_slope_cols].copy()
            _slope_col_cfg = {
                "Symbol": st.column_config.Column("Symbol", pinned=True),
                "LTP": st.column_config.Column("Close / LTP"),
                "30W Position": st.column_config.Column("Position"),
                "Weinstein_Stage": st.column_config.Column("Stage"),
                "Aligned_Regime": st.column_config.Column("30W Regime"),
                "Stock_30W_Slope%": st.column_config.Column("30W Slope %"),
                "Stock_30W_Slope": st.column_config.Column("Slope Trend"),
                "Stock_30W_SMA": st.column_config.Column("30W SMA"),
                "Stock_30W_Dist%": st.column_config.Column("30W Dist %"),
                "Parent_Sector": st.column_config.Column("Sector"),
            }
            st.dataframe(
                _disp_slope_df.style.format({k: v for k, v in _slope_fmt.items() if k in _disp_slope_df.columns}, na_rep="N/A"),
                key="unfiltered_30w_slope_grid",
                width="stretch",
                height=min(560, max(240, 56 + len(_disp_slope_df) * 35)),
                hide_index=True,
                column_config={k: v for k, v in _slope_col_cfg.items() if k in _disp_slope_df.columns},
            )

        st.download_button(
            "📥 Export Unfiltered 30W Slope Table (CSV)",
            data=_slope_view.to_csv(index=False).encode("utf-8"),
            file_name=f"unfiltered_30w_sma_slope_{datetime.date.today()}.csv",
            mime="text/csv",
            key="dl_unfiltered_30w_slope_csv",
        )

        if not _slope_view.empty:
            _chart_sym_30w = st.selectbox(
                "📈 Inspect 30W Moving Average Slope Chart for Any Stock:",
                options=_slope_view["Symbol"].tolist(),
                index=0,
                key="unfiltered_30w_chart_sym",
            )
            _df_ch_30w = _base_daily_map.get(_chart_sym_30w)
            if (_df_ch_30w is None or _df_ch_30w.empty) and _df_1y_slope is not None and not _df_1y_slope.empty:
                _df_ch_30w = screener_v2_engine._slice_ticker_frame(
                    _df_1y_slope, f"{_chart_sym_30w}.NS", single_ticker_universe=(len(selected_symbols) == 1)
                )
            if _df_ch_30w is not None and not _df_ch_30w.empty:
                _c_sl = _df_ch_30w.tail(200).copy()
                _fig_30w = make_subplots(rows=1, cols=1)
                _fig_30w.add_trace(
                    go.Candlestick(
                        x=_c_sl.index, open=_c_sl["Open"], high=_c_sl["High"], low=_c_sl["Low"], close=_c_sl["Close"],
                        name=_chart_sym_30w, increasing_line_color="#00E676", decreasing_line_color="#FF5252",
                    )
                )
                dual_30w_sma_gatekeeper_engine.add_slope_colored_30w_sma_ribbon(
                    _fig_30w,
                    df_daily_full=_df_ch_30w,
                    plot_index=_c_sl.index,
                    slope_lookback_weeks=4,
                    slope_threshold_pct=float(stage0_cfg.get("slope_threshold_pct", 0.25)),
                )
                _fig_30w.update_layout(
                    title=f"{_chart_sym_30w} • Daily Candles + Slope-Colored 30W Moving Average",
                    template="plotly_dark",
                    height=340 if _is_slope_mobile else 420,
                    margin=dict(l=8, r=8, t=34, b=12),
                    xaxis_rangeslider_visible=False,
                )
                st.plotly_chart(
                    _fig_30w,
                    key=f"unfiltered_30w_ribbon_{_chart_sym_30w}",
                    width="stretch",
                    config=ui_theme.get_mobile_chart_config(compact=_is_slope_mobile),
                )

# =====================================================================
# TAB PLAYBOOKS: CONFLUENCE SCREENER & SWING PLAYBOOK ENGINE (SPEC SEC 5)
# =====================================================================
with tab_playbooks:
    def _load_lazy_200(sym_k: str):
        d_df = parquet_store_engine.load_ticker_history_lazy(
            sym_k,
            parquet_path=parquet_store_engine.DAILY_MULTI_PARQUET,
            engine="polars",
            allow_1d_fallback=True,
        )
        if d_df is None or d_df.empty:
            d_df = st.session_state.get("daily_cache_v2", {}).get(sym_k)
        return d_df.tail(200).copy() if (d_df is not None and not d_df.empty) else None

    def _render_pb_drawer_with_sizer(picked_row: pd.Series, ohlcv_200):
        tabs.confluence_screener._render_default_execution_drawer(picked_row, ohlcv_200)
        lot_sz = int(picked_row.get("Lot_Size", 0) or 0)
        rec_lots = int(picked_row.get("Recommended_Lots", 0) or 0)
        c_series = str(picked_row.get("Contract_Series", "CURRENT_MONTH") or "CURRENT_MONTH")
        sizing_st = str(picked_row.get("Sizing_Status", "OK") or "OK")
        r_lot = float(picked_row.get("Risk_Per_Lot_INR", 0.0) or 0.0)
        ui_theme.render_bento_kpi_grid(
            [
                {"label": "Contract Series", "value": c_series, "color": "#94A3B8"},
                {"label": "NSE Lot Size", "value": f"{lot_sz:,}" if lot_sz > 0 else "N/A", "color": "#60A5FA"},
                {"label": "Recommended Lots", "value": f"{rec_lots}", "sub": sizing_st, "color": "#10B981" if rec_lots > 0 else "#F59E0B"},
                {"label": "Risk / Lot", "value": f"₹{r_lot:,.0f}" if r_lot > 0 else "N/A", "color": "#F8FAFC"},
            ],
            desktop_cols=4,
            mobile_cols=2,
            margin_bottom="8px",
        )

    _d_map_pb: Dict[str, pd.DataFrame] = dict(_base_daily_map) if isinstance(locals().get("_base_daily_map"), dict) else {}
    if isinstance(st.session_state.get("daily_cache_v2"), dict):
        for _ks_pb, _vdf_pb in st.session_state["daily_cache_v2"].items():
            _k_clean = str(_ks_pb).replace(".NS", "").strip().upper()
            if _k_clean not in _d_map_pb and isinstance(_vdf_pb, pd.DataFrame) and not _vdf_pb.empty:
                _d_map_pb[_k_clean] = _vdf_pb
    _df_1y_ref = locals().get("_df_1y_slope")
    if _df_1y_ref is not None and isinstance(_df_1y_ref, pd.DataFrame) and not _df_1y_ref.empty:
        _single_u = len(selected_symbols) == 1
        for _s_pb in selected_symbols:
            _sc_pb = str(_s_pb).replace(".NS", "").strip().upper()
            if _sc_pb not in _d_map_pb:
                _sl_pb = screener_v2_engine._slice_ticker_frame(_df_1y_ref, f"{_sc_pb}.NS", single_ticker_universe=_single_u)
                if _sl_pb is not None and not _sl_pb.empty:
                    _d_map_pb[_sc_pb] = _sl_pb

    _s_gates_pb = base_meta.get("sector_gates") or {}
    if not _s_gates_pb:
        try:
            _s_gates_pb = dual_30w_sma_gatekeeper_engine.load_sector_gates_parquet()
        except Exception:
            _s_gates_pb = {}

    _pb_tab_df = confluence_screener_engine.build_dual_direction_confluence_universe(
        symbols=list(selected_symbols),
        base_df=all_df,
        daily_map=_d_map_pb,
        sector_gates=_s_gates_pb,
        lot_sizes=nse_lot_map,
        max_risk_inr=float(risk_max_inr),
        allow_early_dist_override=bool(stage0_cfg["bypass_early_dist"]),
    )
    _mkt_b_dict = base_meta.get("market_breadth") or {}
    _mkt_breadth_pct = float(_mkt_b_dict.get("fno_breadth_pct", 50.0) or 50.0)
    tabs.confluence_screener.render_confluence_screener_tab(
        snapshot_df=_pb_tab_df,
        market_breadth_pct=_mkt_breadth_pct,
        load_ohlcv_fn=_load_lazy_200,
        render_deep_dive_fn=_render_pb_drawer_with_sizer,
        ad_breadth_summary=_mkt_b_dict,
    )

# =====================================================================
# TAB 1: CORE MTF BREAKOUTS
# =====================================================================
with tab1:
    _t1_h1, _t1_h2 = st.columns([4, 1])
    with _t1_h1:
        st.markdown("#### 1. Core Multi-Timeframe Strategy Matrix")
    with _t1_h2:
        with st.popover("ℹ️ Rules", width="stretch"):
            st.caption("Captures 1H Initial Balance at 10:15 AM IST, 15m Anchored VWAP from 09:15 AM, and evaluates Options A, B, and C.")

    mtf_cols = [
        "Symbol", "LTP", "Chg%", "Aligned_Regime", "Stock_30W_Slope%", "Stock_30W_SMA", "Stock_30W_Dist%",
        "Weekly_Confirm_Status", "Chop_Zone_Badge", "Freshness_Tag", "ATR%_14D", "UD_Vol_Ratio_50D", "Extended_Flag",
        "Parent_Sector", "Sector_30W_Regime", "Stage0_Matrix_Verdict", "Sector_Quadrant", "Sector_Breadth%",
        "PDH", "PDL", "IB_Close", "IB_High", "IB_Low",
        "VWAP", "Dist_VWAP%", "MTF_VWAP_Status", "Opt_A_Status", "Opt_B_Status", "Opt_C_Status",
        "MTF_Signal", "Sector_Gate_Status"
    ]
    avail_mtf_cols = [c for c in mtf_cols if c in all_df.columns]
    view_df = all_df[avail_mtf_cols].copy() if not all_df.empty else pd.DataFrame(columns=avail_mtf_cols)

    # Format dataframe
    mtf_fmt = {
        "LTP": "₹{:.2f}",
        "Chg%": "{:+.2f}%",
        "Stock_30W_Slope%": "{:+.2f}%",
        "Stock_30W_SMA": "₹{:.2f}",
        "Stock_30W_Dist%": "{:+.2f}%",
        "Sector_Breadth%": "{:.1f}%",
        "PDH": "₹{:.2f}",
        "PDL": "₹{:.2f}",
        "IB_Close": "₹{:.2f}",
        "IB_High": "₹{:.2f}",
        "IB_Low": "₹{:.2f}",
        "VWAP": "₹{:.2f}",
        "Dist_VWAP%": "{:+.2f}%"
    }
    mtf_view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
    if mtf_view_mode == "📱 Signal Cards":
        ui_theme.render_signal_cards_grid(all_df if not all_df.empty else view_df, max_cards=30, selected_sym=st.session_state.get("selected_ticker"))
    else:
        disp_mtf_cols = (
            ui_theme.get_compact_table_columns("core_mtf", avail_mtf_cols)
            if mtf_view_mode == "📋 Compact (6 Cols)"
            else avail_mtf_cols
        )
        disp_mtf_df = view_df[disp_mtf_cols].copy()
        st.dataframe(
            disp_mtf_df.style.format({k: v for k, v in mtf_fmt.items() if k in disp_mtf_df.columns}, na_rep="—"),
            key="core_mtf_grid",
            width="stretch",
            height=480
        )

    csv_data = view_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Export MTF Data (CSV)", csv_data, "mtf_screener_v2.csv", "text/csv")


# =====================================================================
# TAB 2: VOLUME & F&O DERIVATIVES VALIDATIONS
# =====================================================================
with tab2:
    st.markdown("#### 2. Advanced Data Validations (Volume & F&O Derivatives)")
    st.caption("Filters out false breakouts using Relative Volume (RVOL ≥ 1.5), Delivery % > 50%, Derivatives OI Buildup (1D & 2D Rolling), and Put-Call Ratio (PCR).")

    # Interactive View Focus Selector (Eliminates off-screen clipping)
    c_tab2_view, c_tab2_slider = st.columns([3, 2])
    with c_tab2_view:
        tab2_view_mode = st.radio(
            "📋 Table View Mode:",
            [
                "🎯 Derivatives & OI Focus (Direct View)",
                "🏷️ Spot vs Future Pricing Matrix (.70/.75 Decimals)",
                "📜 Complete Matrix (Volume + Delivery + OI + PCR)",
                "📈 Past Historical OI Trend (T-0 to T-5 Days)"
            ],
            index=0,
            horizontal=True,
            help="Switch between focused Derivatives view, Spot vs Future dual pricing (.70/.75 precision), Complete Matrix, or Multi-Day Past OI Tracker."
        )

    if tab2_view_mode == "🎯 Derivatives & OI Focus (Direct View)":
        st.caption("⚡ **Direct View:** Clean layout showing only Derivatives, OI Buildup, and PCR columns without needing horizontal scrolling.")
        deriv_cols = [
            "Symbol", "LTP", "Chg%", "OI_Change%", "OI_2D_Change%", "OI_Buildup", "OI_Buildup_2D", "PCR", "PCR_Condition"
        ]
        available_deriv = [c for c in deriv_cols if c in all_df.columns]
        deriv_df = all_df[available_deriv].copy() if not all_df.empty else pd.DataFrame(columns=available_deriv)
        deriv_fmt = {
            "LTP": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "OI_Change%": "{:+.2f}%",
            "OI_2D_Change%": "{:+.2f}%",
            "PCR": "{:.2f}"
        }
        deriv_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            deriv_df, source_df=all_df, currency="₹", fmt_dict=deriv_fmt,
        )

        st.dataframe(
            deriv_df.style.format(deriv_fmt, na_rep="N/A"),
            width="stretch",
            height=450
        )

    elif tab2_view_mode == "🏷️ Spot vs Future Pricing Matrix (.70/.75 Decimals)":
        st.caption("⚡ **Spot vs Future Dual Pricing & Exact .70 / .75 Decimal Scanner:** Strictly identifies stocks whose Spot price or Future price ends in exact .70 or .75 decimal paise (e.g., ₹11049.70 or ₹11049.75), separated across Intraday (High/Low) and Market Closing with 1H Opening Breakout/Breakdown direction.")

        # Dedicated Filter Selector: Defaults to strictly showing ONLY exact .70 / .75 decimal qualifying stocks
        c_p_flt, c_p_desc = st.columns([3, 2])
        with c_p_flt:
            p_filter_mode = st.selectbox(
                "🎯 Decimal & Range Filter Mode (Strict View):",
                [
                    "🎯 Exact .70 / .75 Decimals (Spot or Future - Strict)",
                    "🔥 Closing .70 / .75 Decimals Only (Spot Close or Fut Close)",
                    "📍 Intraday .70 / .75 Decimals Only (High / Low)",
                    "🚀 Bullish 1H Breakouts (> 10:15 AM High)",
                    "🔻 Bearish 1H Breakdowns (< 10:15 AM Low)",
                    "⭐ Range Ratio >= 0.75 (Intraday or 1H Close)",
                    "🟢 Range Ratio >= 0.70 (Intraday or 1H Close)",
                    "🌐 Show All Scanned Stocks (Unfiltered)"
                ],
                index=0,
                help="By default, strictly displays ONLY stocks whose Spot or Future price ends in exact .70 or .75 decimal paise."
            )

        # Apply strict filtering
        if p_filter_mode == "🎯 Exact .70 / .75 Decimals (Spot or Future - Strict)":
            p_mask = _get_bool_s(all_df, "Has_Exact_Decimal_70_75")
        elif p_filter_mode == "🔥 Closing .70 / .75 Decimals Only (Spot Close or Fut Close)":
            p_mask = _get_bool_s(all_df, "Has_Close_Decimal_70_75")
        elif p_filter_mode == "📍 Intraday .70 / .75 Decimals Only (High / Low)":
            p_mask = _get_bool_s(all_df, "Has_Intra_Decimal_70_75")
        elif p_filter_mode == "🚀 Bullish 1H Breakouts (> 10:15 AM High)":
            p_mask = all_df["One_Hour_Break_Status"].astype(str).str.contains("Bullish") if "One_Hour_Break_Status" in all_df.columns else pd.Series(False, index=all_df.index)
        elif p_filter_mode == "🔻 Bearish 1H Breakdowns (< 10:15 AM Low)":
            p_mask = all_df["One_Hour_Break_Status"].astype(str).str.contains("Bearish") if "One_Hour_Break_Status" in all_df.columns else pd.Series(False, index=all_df.index)
        elif p_filter_mode == "⭐ Range Ratio >= 0.75 (Intraday or 1H Close)":
            c1 = all_df["Intra_Range_Pos"] >= 0.75 if "Intra_Range_Pos" in all_df.columns else pd.Series(False, index=all_df.index)
            c2 = all_df["Close_vs_1H_Range_Pos"] >= 0.75 if "Close_vs_1H_Range_Pos" in all_df.columns else pd.Series(False, index=all_df.index)
            p_mask = c1 | c2
        elif p_filter_mode == "🟢 Range Ratio >= 0.70 (Intraday or 1H Close)":
            c1 = all_df["Intra_Range_Pos"] >= 0.70 if "Intra_Range_Pos" in all_df.columns else pd.Series(False, index=all_df.index)
            c2 = all_df["Close_vs_1H_Range_Pos"] >= 0.70 if "Close_vs_1H_Range_Pos" in all_df.columns else pd.Series(False, index=all_df.index)
            p_mask = c1 | c2
        else:
            p_mask = pd.Series(True, index=all_df.index)

        pricing_filtered = all_df[p_mask].copy() if not all_df.empty else pd.DataFrame(columns=all_df.columns)

        # Summary Metrics
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Exact .70 / .75 Matches", int(_get_bool_s(all_df, "Has_Exact_Decimal_70_75").sum()), f"of {len(all_df)} scanned")
        pm2.metric("Closing .70 / .75", int(_get_bool_s(all_df, "Has_Close_Decimal_70_75").sum()), "Spot/Fut Close")
        pm3.metric("1H Bullish Breakouts", int(all_df["One_Hour_Break_Status"].astype(str).str.contains("Bullish").sum() if "One_Hour_Break_Status" in all_df.columns else 0))
        pm4.metric("1H Bearish Breakdowns", int(all_df["One_Hour_Break_Status"].astype(str).str.contains("Bearish").sum() if "One_Hour_Break_Status" in all_df.columns else 0))

        pricing_cols = [
            "Symbol", "Spot_Close", "Spot_Decimal", "Fut_Close", "Fut_Decimal", "Decimal_Match_Tag",
            "One_Hour_Break_Status", "Chg%",
            "Spot_High", "Spot_Low", "Fut_High", "Fut_Low",
            "Intra_Range_Pos", "Intra_Range_Tag",
            "Close_vs_1H_Range_Pos",
            "Fut_Basis", "Fut_Basis%", "Days_To_Expiry"
        ]
        available_pricing = [c for c in pricing_cols if c in pricing_filtered.columns]
        pricing_df = pricing_filtered[available_pricing].copy() if not pricing_filtered.empty else pd.DataFrame(columns=available_pricing)
        pricing_fmt = {
            "Spot_Close": "₹{:.2f}",
            "Fut_Close": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "Spot_High": "₹{:.2f}",
            "Spot_Low": "₹{:.2f}",
            "Fut_High": "₹{:.2f}",
            "Fut_Low": "₹{:.2f}",
            "Intra_Range_Pos": "{:.2f}",
            "Close_vs_1H_Range_Pos": "{:.2f}",
            "Fut_Basis": "₹{:+.2f}",
            "Fut_Basis%": "{:+.2f}%"
        }
        pricing_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            pricing_df, source_df=pricing_filtered, currency="₹", fmt_dict=pricing_fmt,
        )

        st.dataframe(
            pricing_df.style.format(pricing_fmt, na_rep="N/A"),
            width="stretch",
            height=450,
            column_config={
                "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                "Spot_Close": st.column_config.TextColumn("Spot Close ₹", width="small"),
                "Spot_Decimal": st.column_config.TextColumn("Spot Dec", help="Paise decimal of Spot Close (.70, .75, etc.)", width="small"),
                "Fut_Close": st.column_config.TextColumn("Fut Close ₹", width="small"),
                "Fut_Decimal": st.column_config.TextColumn("Fut Dec", help="Paise decimal of Future Close (.70, .75, etc.)", width="small"),
                "Decimal_Match_Tag": st.column_config.TextColumn("🎯 Decimal Match", help="Exact .70 or .75 detection across Spot Close, Fut Close, or Intraday High/Low", width="medium"),
                "One_Hour_Break_Status": st.column_config.TextColumn("1H Breakout Status", help="Direction after 10:15 AM: Bullish breakout above 1H High, Bearish breakdown below 1H Low, or Inside range.", width="medium"),
                "Chg%": st.column_config.TextColumn("Day Chg %", width="small"),
                "Intra_Range_Pos": st.column_config.NumberColumn("Intra Range Pos", help="Live intraday position ((LTP - Day Low) / (Day High - Day Low)).", format="%.2f"),
                "Close_vs_1H_Range_Pos": st.column_config.NumberColumn("Close vs 1H Pos", help="Position relative to 1H range ((Close - 1H Low) / (1H High - 1H Low)).", format="%.2f"),
                "Fut_Basis": st.column_config.TextColumn("Basis (₹)", width="small"),
                "Fut_Basis%": st.column_config.TextColumn("Basis %", width="small"),
                "Days_To_Expiry": st.column_config.NumberColumn("Days Expiry", width="small")
            }
        )

    elif tab2_view_mode == "📈 Past Historical OI Trend (T-0 to T-5 Days)":
        with c_tab2_slider:
            past_oi_days = st.slider(
                "Scroll Past Lookback Period (Days):",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
                help="Slide to dynamically inspect past OI change % over 1, 2, 3, 4, or 5 trading sessions."
            )

        st.markdown(f"##### 📊 Past Historical OI Change % (Tracking past {past_oi_days} days & individual sessions)")
        
        # Pick the appropriate cumulative OI column based on slider
        slider_col_map = {1: "OI_1D%", 2: "OI_2D%", 3: "OI_3D%", 4: "OI_3D%", 5: "OI_5D%"}
        active_slider_col = slider_col_map.get(past_oi_days, "OI_2D%")

        hist_cols = [
            "Symbol", "LTP", "Chg%", active_slider_col, "OI_Change%", "OI_T1%", "OI_T2%", "OI_T3%", "OI_T4%", "OI_Buildup_2D"
        ]
        available_hist = [c for c in hist_cols if c in all_df.columns]
        hist_df = all_df[available_hist].copy() if not all_df.empty else pd.DataFrame(columns=available_hist)

        # Rename active slider col for user clarity
        rename_map = {
            active_slider_col: f"Selected Past {past_oi_days}D OI%",
            "OI_Change%": "Today (T0) OI%",
            "OI_T1%": "T-1 Day OI%",
            "OI_T2%": "T-2 Day OI%",
            "OI_T3%": "T-3 Day OI%",
            "OI_T4%": "T-4 Day OI%",
            "OI_Buildup_2D": "2D Buildup Category"
        }
        hist_display_df = hist_df.rename(columns=rename_map)
        hist_fmt = {
            "LTP": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            f"Selected Past {past_oi_days}D OI%": "{:+.2f}%",
            "Today (T0) OI%": "{:+.2f}%",
            "T-1 Day OI%": "{:+.2f}%",
            "T-2 Day OI%": "{:+.2f}%",
            "T-3 Day OI%": "{:+.2f}%",
            "T-4 Day OI%": "{:+.2f}%"
        }
        hist_display_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            hist_display_df, source_df=all_df, currency="₹", fmt_dict=hist_fmt,
        )

        st.dataframe(
            hist_display_df.style.format(hist_fmt, na_rep="N/A"),
            width="stretch",
            height=450
        )

    else:
        # Complete Matrix
        fo_cols = [
            "Symbol", "LTP", "Chg%", "RVOL", "Volume_SMA30", 
            "Delivery%", "OI_Change%", "OI_2D_Change%", "OI_Buildup", "OI_Buildup_2D", "PCR", "PCR_Condition"
        ]
        available_fo_cols = [c for c in fo_cols if c in all_df.columns]
        view_fo_df = all_df[available_fo_cols].copy() if not all_df.empty else pd.DataFrame(columns=available_fo_cols)

        fmt_dict = {
            "LTP": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "RVOL": "{:.2f}x",
            "Volume_SMA30": "{:,}",
            "Delivery%": "{:.1f}%",
            "OI_Change%": "{:+.2f}%",
            "OI_2D_Change%": "{:+.2f}%",
            "PCR": "{:.2f}"
        }

        view_fo_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            view_fo_df, source_df=all_df, currency="₹", fmt_dict=fmt_dict,
        )

        st.dataframe(
            view_fo_df.style.format({k: v for k, v in fmt_dict.items() if k in view_fo_df.columns}, na_rep="N/A"),
            width="stretch",
            height=480,
            column_config={
                "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                "LTP": st.column_config.TextColumn("LTP", width="small"),
                "Chg%": st.column_config.TextColumn("Chg%", width="small"),
                "RVOL": st.column_config.TextColumn("RVOL", width="small"),
                "Volume_SMA30": st.column_config.TextColumn("Vol 30D Avg", width="small"),
                "Delivery%": st.column_config.TextColumn("Delivery%", width="small"),
                "OI_Change%": st.column_config.TextColumn("OI 1D%", width="small"),
                "OI_2D_Change%": st.column_config.TextColumn("OI 2D%", width="small"),
                "OI_Buildup": st.column_config.TextColumn("1D Buildup", width="small"),
                "OI_Buildup_2D": st.column_config.TextColumn("2D Buildup", width="medium"),
                "PCR": st.column_config.TextColumn("PCR", width="small"),
                "PCR_Condition": st.column_config.TextColumn("PCR Status", width="medium"),
            }
        )

        st.markdown("""
        <div style="background: rgba(59, 130, 246, 0.1); border-left: 4px solid #3B82F6; padding: 8px 14px; border-radius: 6px; margin-top: 10px; font-size: 0.88rem; color: #93C5FD;">
            💡 <b>Scroll & Navigation Tip:</b> Drag horizontally inside the table above using your mouse trackpad or the highlighted blue scrollbar at the bottom to view columns past <b>OI Change %</b> (including 2D OI Buildup, PCR, and PCR Condition). Alternatively, switch to <b>🎯 Derivatives & OI Focus</b> above for a zero-scroll direct view.
        </div>
        """, unsafe_allow_html=True)

    _exp_spot_fut = st.expander("🏷️ Spot vs Future Pricing Matrix (Exact .70 / .75 Decimals, Intraday High/Low & Closing)", expanded=False, on_change="rerun")
    with _exp_spot_fut:
        if getattr(_exp_spot_fut, "open", True):
            st.markdown("##### 🏷️ Spot vs Future Dual Pricing (Strict .70 / .75 Decimal Tick Scanner)")
            st.caption("Strict filter view: Displays tick-aligned decimals (.70, .75) for Spot and Future, with separate Intraday Range Location and Closing vs 1H Opening Range Position.")

            c_exp_f, _ = st.columns([3, 2])
            with c_exp_f:
                exp_strict = st.checkbox("🎯 Strict Filter: Show ONLY Exact .70 / .75 Decimals (Spot & Future)", value=True, key="chk_exp_strict_pricing")

            if exp_strict:
                exp_mask = _get_bool_s(all_df, "Has_Exact_Decimal_70_75")
                exp_base_df = all_df[exp_mask].copy() if not all_df.empty else pd.DataFrame(columns=all_df.columns)
            else:
                exp_base_df = all_df.copy()

            exp_pricing_cols = [
                "Symbol", "Spot_Close", "Spot_Decimal", "Fut_Close", "Fut_Decimal", "Decimal_Match_Tag",
                "One_Hour_Break_Status", "Chg%",
                "Spot_High", "Spot_Low", "Fut_High", "Fut_Low",
                "Intra_Range_Pos", "Close_vs_1H_Range_Pos",
                "Fut_Basis", "Fut_Basis%", "Days_To_Expiry"
            ]
            available_exp = [c for c in exp_pricing_cols if c in exp_base_df.columns]
            exp_p_df = exp_base_df[available_exp].copy() if not exp_base_df.empty else pd.DataFrame(columns=available_exp)
            exp_fmt = {
                "Spot_Close": "₹{:.2f}",
                "Fut_Close": "₹{:.2f}",
                "Chg%": "{:+.2f}%",
                "Spot_High": "₹{:.2f}",
                "Spot_Low": "₹{:.2f}",
                "Fut_High": "₹{:.2f}",
                "Fut_Low": "₹{:.2f}",
                "Intra_Range_Pos": "{:.2f}",
                "Close_vs_1H_Range_Pos": "{:.2f}",
                "Fut_Basis": "₹{:+.2f}",
                "Fut_Basis%": "{:+.2f}%"
            }
            exp_p_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                exp_p_df, source_df=exp_base_df, currency="₹", fmt_dict=exp_fmt,
            )

            st.dataframe(
                exp_p_df.style.format(exp_fmt, na_rep="N/A"),
                key="spot_fut_pricing_grid",
                width="stretch",
                height=380,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                    "Intra_Range_Pos": st.column_config.NumberColumn("Intra Range Pos", format="%.2f"),
                    "One_Hour_Break_Status": st.column_config.TextColumn("1H Breakout Status", width="medium"),
                    "Close_vs_1H_Range_Pos": st.column_config.NumberColumn("Close vs 1H Pos", format="%.2f")
                }
            )

    with st.expander("📧 Email Alert Watchlist & On-Demand Trigger (Spot & Future Exact .70 / .75 Rule)", expanded=True):
        st.caption(
            "Option A Rule: Triggers ONLY when at least one selected stock ends in exact `.70` or `.75` paise "
            "across Spot Close, Future Close, Spot High/Low, or Future High/Low (Cost-of-Carry model). "
            "Scheduled Mon–Fri IST checks: `10:16 AM`, `12:30 PM`, `02:00 PM` (Intraday) and `03:35 PM` (Closing)."
        )

        saved_email_cfg = spot_fut_email_alerts.load_email_alert_config()
        all_fo_opts = sorted(set(get_fo_universe()) | set(saved_email_cfg.get("watchlist_symbols", [])))

        if "email_watch_syms_v2" not in st.session_state:
            st.session_state["email_watch_syms_v2"] = [
                s for s in saved_email_cfg.get("watchlist_symbols", TOP_30_LIQUID) if s in all_fo_opts
            ]
        if "email_recip_v2" not in st.session_state:
            st.session_state["email_recip_v2"] = ", ".join(
                saved_email_cfg.get("recipient_emails", [spot_fut_email_alerts.DEFAULT_RECIPIENT_EMAIL])
            )

        b_pre1, b_pre2, _ = st.columns([1.2, 1.3, 2.5])
        with b_pre1:
            if st.button("📋 Preset: Top 30 Liquid", key="btn_email_top30"):
                st.session_state["email_watch_syms_v2"] = [s for s in TOP_30_LIQUID if s in all_fo_opts]
        with b_pre2:
            if st.button("🎯 Preset: Screened Stocks", key="btn_email_screened"):
                st.session_state["email_watch_syms_v2"] = [
                    s for s in all_df["Symbol"].tolist() if s in all_fo_opts
                ][:50]

        em_c1, em_c2 = st.columns([2, 1.3])
        with em_c1:
            selected_email_syms = st.multiselect(
                "Select F&O Stocks for .70 / .75 Email Alerts",
                options=all_fo_opts,
                key="email_watch_syms_v2",
                help="Only these selected stocks are monitored for Spot/Future .70 and .75 High/Low/Close hits.",
            )
        with em_c2:
            email_recip_input = st.text_input(
                "Recipient Email(s)",
                key="email_recip_v2",
                help="Defaults to krrunalraval@gmail.com. Separate multiple emails with commas.",
            )
            email_sess_choice = st.selectbox(
                "Manual Alert Label",
                options=["Intraday Snapshot", "Closing Summary"],
                index=0,
                key="email_sess_choice_v2",
            )

        preview_email_df = spot_fut_email_alerts.extract_exact_70_75_matches(
            all_df, watchlist_symbols=selected_email_syms
        )
        if not preview_email_df.empty:
            st.success(
                f"🎯 **{len(preview_email_df)} of {len(selected_email_syms)} selected stock(s)** currently hit `.70 / .75` "
                "(Spot/Future High, Low, or Close)."
            )
            _em_fmt = {
                "Chg%": "{:+.2f}%",
                "Spot_Close": "₹{:.2f}", "Spot_High": "₹{:.2f}", "Spot_Low": "₹{:.2f}",
                "Fut_Close": "₹{:.2f}", "Fut_High": "₹{:.2f}", "Fut_Low": "₹{:.2f}",
            }
            _em_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                preview_email_df[[
                    "Symbol", "Chg%", "Matched_Fields", "Match_Session",
                    "Spot_Close", "Spot_High", "Spot_Low",
                    "Fut_Close", "Fut_High", "Fut_Low", "One_Hour_Break_Status"
                ]],
                source_df=all_df, currency="₹", fmt_dict=_em_fmt,
            )
            st.dataframe(
                _em_view.style.format(_em_fmt, na_rep="N/A"),
                width="stretch",
                height=min(320, max(160, 48 + len(preview_email_df) * 35)),
                hide_index=True,
            )
        else:
            st.info(
                f"ℹ️ Currently **0 of {len(selected_email_syms)} selected stock(s)** match `.70 / .75`. "
                "Per your setting, automated emails only trigger when >= 1 selected stock hits `.70` or `.75`."
            )

        ac_c1, ac_c2 = st.columns([1, 1])
        with ac_c1:
            if st.button("💾 Save Watchlist & Recipient Email", width="stretch", key="btn_save_email_cfg"):
                saved_res = spot_fut_email_alerts.save_email_alert_config(
                    watchlist_symbols=selected_email_syms,
                    recipient_emails=email_recip_input,
                    only_when_triggered=True,
                )
                st.success(
                    f"✅ Saved {len(saved_res['watchlist_symbols'])} stock(s) for "
                    f"`{', '.join(saved_res['recipient_emails'])}` ({saved_res['updated_at_ist']})."
                )
        with ac_c2:
            if st.button("📧 Send Email Alert Now", width="stretch", key="btn_send_email_now"):
                try:
                    spot_fut_email_alerts.save_email_alert_config(
                        watchlist_symbols=selected_email_syms,
                        recipient_emails=email_recip_input,
                        only_when_triggered=True,
                    )
                    send_res = spot_fut_email_alerts.run_spot_fut_70_75_email_scan(
                        watchlist_symbols=selected_email_syms,
                        recipients=email_recip_input,
                        session_label=email_sess_choice,
                        precomputed_df=all_df,
                        only_when_triggered=True,
                        send_email=True,
                        skip_holiday_check=True,
                    )
                    if send_res.get("dispatched"):
                        st.success(
                            f"✅ Email alert sent to **{', '.join(send_res['recipients'])}** "
                            f"for **{send_res['matched_count']} matched stock(s)**!"
                        )
                    else:
                        st.warning(
                            f"ℹ️ Email skipped (`status={send_res.get('status')}`): 0 selected stocks matched `.70 / .75` right now."
                        )
                except Exception as email_err:
                    st.error(f"⚠️ Could not send email: {email_err}")

    _exp_tg_two = st.expander("📱 Telegram Two-Scenario Bot (.70 / .75 Watchlist & Intraday Spot/Future High-Low)", expanded=False, on_change="rerun")
    with _exp_tg_two:
        if getattr(_exp_tg_two, "open", True):
            st.caption(
                "**Scenario 1 (Watchlist):** Stocks selected directly in Telegram (`@fbreakot_bot` via `/add`, `/start` buttons, or below) "
                "checked for exact `.70 / .75` across Spot & Future High / Low / Close.  \n"
                "**Scenario 2 (Intraday F&O H/L):** All scanned F&O stocks hitting exact `.70 / .75` on Intraday Spot High/Low or Future High/Low."
            )

            tg_cfg = telegram_bot_watchlist.load_telegram_watchlist_config()
            tg_all_opts = sorted(set(get_fo_universe()) | set(tg_cfg.get("watchlist_symbols", [])))
            if "tg_watch_syms_v2" not in st.session_state:
                st.session_state["tg_watch_syms_v2"] = [
                    s for s in tg_cfg.get("watchlist_symbols", []) if s in tg_all_opts
                ]

            tg_btn_c1, tg_btn_c2, tg_btn_c3 = st.columns([1.2, 1.3, 1.5])
            with tg_btn_c1:
                if st.button("🔄 Sync from Telegram Bot", key="btn_tg_sync_updates"):
                    try:
                        n_upd = telegram_bot_watchlist.process_pending_telegram_updates(timeout=0)
                        refreshed_wl = telegram_bot_watchlist.get_watchlist_for_chat()
                        st.session_state["tg_watch_syms_v2"] = [s for s in refreshed_wl if s in tg_all_opts]
                        st.success(f"✅ Synced {n_upd} Telegram update(s). Watchlist has {len(refreshed_wl)} stock(s).")
                    except Exception as sync_err:
                        st.warning(f"ℹ️ Sync skipped: {sync_err}")
            with tg_btn_c2:
                if st.button("📋 Copy Email Watchlist -> TG", key="btn_tg_copy_email"):
                    copied = telegram_bot_watchlist.load_email_watchlist_into_telegram()
                    st.session_state["tg_watch_syms_v2"] = [s for s in copied if s in tg_all_opts]
                    st.success(f"✅ Copied {len(copied)} stock(s) into Telegram Watchlist.")
            with tg_btn_c3:
                st.caption(
                    f"Authorized Telegram chats: **{len(tg_cfg.get('authorized_chat_ids', []))}** | "
                    f"Updated: `{tg_cfg.get('updated_at_ist') or 'Not yet saved'}`"
                )

            selected_tg_syms = st.multiselect(
                "Scenario 1 — Telegram Watchlist Stocks (also editable in Telegram via /start or /add)",
                options=tg_all_opts,
                key="tg_watch_syms_v2",
            )

            tg_scenarios = telegram_bot_watchlist.extract_telegram_two_scenarios(
                all_df, watchlist_symbols=selected_tg_syms
            )
            s1_tg_df = tg_scenarios["scenario1_watchlist_df"]
            s2_tg_df = tg_scenarios["scenario2_intraday_df"]
            ohol_tg = telegram_bot_watchlist.extract_open_high_low_matches(
                all_df, watchlist_symbols=selected_tg_syms
            )
            ohol_low_df = pd.DataFrame() if _stage0_dir_bias == "BEAR" else ohol_tg["open_eq_low_df"]
            ohol_high_df = pd.DataFrame() if _stage0_dir_bias == "BULL" else ohol_tg["open_eq_high_df"]

            tg_sc1_col, tg_sc2_col = st.columns(2)
            with tg_sc1_col:
                st.markdown(f"**📋 Scenario 1: Watchlist .70 / .75 ({len(s1_tg_df)} / {len(selected_tg_syms)})**")
                if not s1_tg_df.empty:
                    st.dataframe(
                        dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                            s1_tg_df[[
                                "Symbol", "Chg%", "Matched_Fields",
                                "Spot_High", "Spot_Low", "Spot_Close",
                                "Fut_High", "Fut_Low", "Fut_Close"
                            ]],
                            source_df=all_df, currency="₹", preformatted=True,
                        ),
                        key="tg_scenario1_grid",
                        width="stretch",
                        height=220,
                        hide_index=True,
                    )
                else:
                    st.info("No Scenario 1 Watchlist `.70 / .75` hits right now.")

            with tg_sc2_col:
                st.markdown(f"**⚡ Scenario 2: Intraday F&O H/L .70 / .75 ({len(s2_tg_df)} / {len(all_df)})**")
                if not s2_tg_df.empty:
                    st.dataframe(
                        dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                            s2_tg_df[[
                                "Symbol", "Chg%", "Matched_Fields",
                                "Spot_High", "Spot_Low",
                                "Fut_High", "Fut_Low", "One_Hour_Break_Status"
                            ]],
                            source_df=all_df, currency="₹", preformatted=True,
                        ),
                        key="tg_scenario2_grid",
                        width="stretch",
                        height=220,
                        hide_index=True,
                    )
                else:
                    st.info("No Scenario 2 Intraday H/L `.70 / .75` hits right now.")

            ohol_c1, ohol_c2 = st.columns(2)
            with ohol_c1:
                st.markdown(f"**🟢 Open = Low (Bullish: {len(ohol_low_df)} / {len(all_df)})**")
                if not ohol_low_df.empty:
                    st.dataframe(
                        dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                            ohol_low_df[["Symbol", "Chg%", "Day_Open", "Day_High", "Day_Low", "LTP", "One_Hour_Break_Status"]],
                            source_df=all_df, currency="₹", preformatted=True,
                        ),
                        key="tg_open_low_grid",
                        width="stretch",
                        height=200,
                        hide_index=True,
                    )
                else:
                    st.info("No Open = Low stocks right now.")
            with ohol_c2:
                st.markdown(f"**🔴 Open = High (Bearish: {len(ohol_high_df)} / {len(all_df)})**")
                if not ohol_high_df.empty:
                    st.dataframe(
                        dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                            ohol_high_df[["Symbol", "Chg%", "Day_Open", "Day_High", "Day_Low", "LTP", "One_Hour_Break_Status"]],
                            source_df=all_df, currency="₹", preformatted=True,
                        ),
                        key="tg_open_high_grid",
                        width="stretch",
                        height=200,
                        hide_index=True,
                    )
                else:
                    st.info("No Open = High stocks right now.")

            tg_act1, tg_act2 = st.columns(2)
            with tg_act1:
                if st.button("💾 Save Telegram Watchlist", width="stretch", key="btn_save_tg_wl"):
                    saved_tg = telegram_bot_watchlist._set_watchlist_for_chat(selected_tg_syms)
                    st.success(f"✅ Saved {len(saved_tg['watchlist_symbols'])} stock(s) to Telegram Watchlist.")
            with tg_act2:
                if st.button("📤 Send .70/.75 & Open=H/L to Telegram Now", width="stretch", key="btn_send_tg_both"):
                    try:
                        telegram_bot_watchlist._set_watchlist_for_chat(selected_tg_syms)
                        tg_send_res = telegram_bot_watchlist.run_telegram_two_scenario_scan(
                            precomputed_df=all_df,
                            send_alert=True,
                            skip_holiday_check=True,
                            include_scenario1=True,
                            include_scenario2=True,
                            include_open_hl=True,
                            include_empty_notices=True,
                        )
                        if tg_send_res.get("dispatched"):
                            st.success(
                                f"✅ Sent S1 ({tg_send_res['scenario1_count']}), "
                                f"S2 ({tg_send_res['scenario2_count']}), "
                                f"Open=Low ({tg_send_res.get('open_eq_low_count', 0)}), "
                                f"Open=High ({tg_send_res.get('open_eq_high_count', 0)}) to Telegram!"
                            )
                        else:
                            st.warning("⚠️ No Telegram target chat configured (`TELEGRAM_CHAT_ID` unset and no authorized chat yet). Send `/start` to your bot first.")
                    except Exception as tg_err:
                        st.error(f"⚠️ Could not send Telegram alert: {tg_err}")


# =====================================================================
# TAB 2 POSITION: WEEKLY PIVOT & MONEY ZONE MATRIX
# =====================================================================
with tab3:
    st.markdown("#### 2. Weekly Pivot, Money Zone Matrix & 3-Week Follow-Through Backtest")
    st.caption("Module: `Weekly_Pivot_Money_Zone` + `Monday_1H_FollowThrough_Backtest` | Forward-looking Friday-for-Monday CPR/Camarilla/Value Area watchlist & 2-year 3-week follow-through leaderboard. Live Monday R1/S1 Strict Open scanning is in **Tab 3: 📅 Monday R1 & S1 (Strict Open)**.")

    _mz_seg_opts = [
        "🔮 Part I: Weekly Pivot & Money Zone Matrix (Forward Watchlist)",
        "📊 Part II: Monday 1H Red & 3-Week Follow-Through Backtest Leaderboard",
    ]
    _mz_view = st.segmented_control(
        "Money Zone View",
        options=_mz_seg_opts,
        default=_mz_seg_opts[0],
        required=True,
        key="mz_sub_seg",
        label_visibility="collapsed",
    ) or _mz_seg_opts[0]

    if _mz_view == _mz_seg_opts[0]:
        st.markdown("##### 🔮 Friday-for-Monday Forward Watchlist (Weekly CPR & Money Zone Matrix)")
        st.info("💡 **Execution Matrix:** Forward-looking calculations (run on Friday afternoons / weekends) to generate the high-conviction watchlist for the upcoming week.")

        mz_cols = [
            "Symbol", "LTP", "Aligned_Regime", "Next_W_Pivot", "Next_W_High_CPR", "Next_W_Low_CPR", "Next_W_CPR_Width%",
            "Next_W_Cam_H4", "Next_W_VAH", "Next_W_VAL", "Watchlist_Setups"
        ]
        avail_mz_cols = [c for c in mz_cols if c in all_df.columns] if not all_df.empty else mz_cols
        view_mz = all_df[avail_mz_cols].copy() if not all_df.empty else pd.DataFrame(columns=avail_mz_cols)
        mz_fmt = {
            "LTP": "₹{:.2f}",
            "Next_W_Pivot": "₹{:.2f}",
            "Next_W_High_CPR": "₹{:.2f}",
            "Next_W_Low_CPR": "₹{:.2f}",
            "Next_W_CPR_Width%": "{:.3f}%",
            "Next_W_Cam_H4": "₹{:.2f}",
            "Next_W_VAH": "₹{:.2f}",
            "Next_W_VAL": "₹{:.2f}"
        }
        mz_view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
        if mz_view_mode == "📱 Signal Cards" and not all_df.empty:
            ui_theme.render_signal_cards_grid(all_df, max_cards=25, selected_sym=st.session_state.get("selected_ticker"))
        else:
            disp_mz_cols = (
                ui_theme.get_compact_table_columns("money_zone", avail_mz_cols)
                if mz_view_mode == "📋 Compact (6 Cols)"
                else avail_mz_cols
            )
            view_mz_disp = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                view_mz[disp_mz_cols], source_df=all_df, currency="₹", fmt_dict=mz_fmt,
            )
            st.dataframe(
                view_mz_disp.style.format({k: v for k, v in mz_fmt.items() if k in view_mz_disp.columns}, na_rep="N/A"),
                width="stretch",
                height=450
            )

        # Strategy breakdown cards
        st.markdown("---")
        st.subheader("📋 Monday Strategy Execution Rules")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown("""
            **🌀 Volatility Squeeze**
            - **Condition:** Next VAH < Curr VAH & Next VAL > Curr VAL (Inside Value)
            - **Execution:** 1H close above Weekly R1 / VAH
            """)
        with s2:
            st.markdown("""
            **🎯 Narrow CPR**
            - **Condition:** Next CPR Width < 0.5% of LTP
            - **Execution:** Breakout above High_CPR with RVOL > 1.5
            """)
        with s3:
            st.markdown("""
            **📈 Trend Continuation**
            - **Condition:** Next CPR > Curr CPR & Next POC > Curr POC
            - **Execution:** Pullback to POC/CPR, bounce validated by 15m VWAP crossover
            """)
        with s4:
            st.markdown("""
            **⚡ Camarilla Alignment**
            - **Condition:** Weekly Cam H4 within 0.2% of Weekly VAH
            - **Execution:** LTP crosses H4 + 0.15% buffer
            """)

    else:
        if True:
            st.markdown("##### 📊 Monday 1st-Hour Red Candle & 3-Week Short Follow-Through Backtest Leaderboard")
            st.caption("Module: `Monday_1H_Red_FollowThrough_Backtest` | Evaluates 2-year historical performance (~100 Mondays) of Monday 10:15 AM short entries across Week 1 (same week), Week 2, and Week 3. Decouples intraday signal detection from forward tracking.")

            # Controls & Filter Row
            c_bt1, c_bt2, c_bt3, c_bt4 = st.columns([1.5, 1, 1, 1])
            with c_bt1:
                bt_req_r1 = st.toggle(
                    "Require Weekly R1 Rejection",
                    value=False,
                    key="bt_req_r1_v2",
                    help="If enabled, restricts backtested signals strictly to Mondays where 1H tested Weekly R1 and closed below. If off, tests all Monday 1H red candles."
                )
            with c_bt2:
                bt_min_sig = st.slider(
                    "Min Signals:",
                    min_value=2,
                    max_value=20,
                    value=3,
                    step=1,
                    key="bt_min_sig_v2",
                    help="Filters out tickers with fewer historical Monday trade signals."
                )
            with c_bt3:
                bt_r1_tol = st.slider(
                    "R1 Zone Tol %:",
                    min_value=0.05,
                    max_value=1.00,
                    value=0.20,
                    step=0.05,
                    key="bt_r1_tol_v2",
                    help="Proximity buffer below Weekly R1 to qualify as a resistance test."
                ) / 100.0
            with c_bt4:
                bt_enforce_sl = st.toggle(
                    "Enforce Hard SL Invalidation",
                    value=False,
                    key="bt_enforce_sl_v2",
                    help="Invalidates W2/W3 follow-through if Week 1 High breaches Monday's 1st-hour High."
                )

            with st.spinner("Executing 2-Year 3-Week Follow-Through Backtest across F&O Universe..."):
                leaderboard_df, signals_map = get_monday_backtest_cached(
                    tuple(selected_symbols),
                    bt_req_r1,
                    bt_r1_tol,
                    bt_min_sig,
                    bt_enforce_sl
                )
            if _stage0_dir_bias == "BULL":
                leaderboard_df = pd.DataFrame()
                st.info("🛡️ **Hidden under Stage 0 (`Bullish > 30W SMA`):** Monday 1H Red Candle Short Follow-Through Backtest only runs for Short (`Bearish < 30W SMA` / `Both` / `Off`) modes.")
            else:
                leaderboard_df = _filter_by_stage0_syms(leaderboard_df, sym_col="Ticker")

            if not leaderboard_df.empty and not rot_summary_df.empty:
                leaderboard_df = sector_rotation_engine.annotate_stocks_with_sector_rotation(
                    leaderboard_df, rot_summary_df, symbol_col="Ticker"
                )
                if "bearish" in sector_gate_mode.lower() or "dual" in sector_gate_mode.lower():
                    leaderboard_df = sector_rotation_engine.apply_sector_gatekeeper(
                        leaderboard_df, "Bearish Gatekeeper (Weakening/Lagging + Breadth < 40%)"
                    )

            if not leaderboard_df.empty:
                # Metric KPI Cards
                tot_tested = len(leaderboard_df)
                avg_w1_wr = round(float(leaderboard_df["W1_Win_Rate_%"].mean()), 1)
                avg_w1_ret = round(float(leaderboard_df["W1_Avg_Ret_%"].mean()), 2)
                avg_w1_drop = round(float(leaderboard_df["W1_Avg_Max_Drop_%"].mean()), 2)
                best_ticker = leaderboard_df.iloc[0]["Ticker"]
                best_wr = leaderboard_df.iloc[0]["W1_Win_Rate_%"]

                ui_theme.render_bento_kpi_grid(
                    [
                        {"label": "Tested F&O Tickers", "value": f"{tot_tested} Stocks", "color": "#00E5FF"},
                        {"label": "Average W1 Short Win Rate", "value": f"{avg_w1_wr}%", "color": "#00E676" if avg_w1_wr >= 50 else "#FF5252"},
                        {"label": "Avg W1 Close Drop (Profit)", "value": f"+{avg_w1_ret}% (MFE: +{avg_w1_drop}%)", "color": "#FFD54F"},
                        {"label": "Top Consistent Winner", "value": f"{best_ticker} ({best_wr}%)", "color": "#AB47BC", "val_style": "font-size: 1.15rem;"},
                    ],
                    desktop_cols=4,
                    mobile_cols=2,
                )

                # Search filter
                search_bt = st.text_input("🔍 Search Stock in Backtest Leaderboard:", "", key="search_bt_v2").strip().upper()
                filtered_lb = leaderboard_df
                if search_bt:
                    filtered_lb = filtered_lb[filtered_lb["Ticker"].str.contains(search_bt)]

                h_bt_tbl = min(500, max(260, 55 + len(filtered_lb) * 38))
                st.dataframe(
                    filtered_lb.style.format({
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
                    key="monday_followthrough_bt_grid",
                    width="stretch",
                    height=h_bt_tbl,
                    column_config={
                        "Ticker": st.column_config.TextColumn("Ticker", width="small"),
                        "Total_Signals": st.column_config.NumberColumn("Total Mondays", help="Count of qualifying Monday 1st-hour red setups over 2-year window.", width="small"),
                        "W1_Win_Rate_%": st.column_config.TextColumn("W1 Win Rate", help="Same-week short win rate (Friday close < Monday 10:15 entry).", width="small"),
                        "W1_Avg_Ret_%": st.column_config.TextColumn("W1 Avg Drop %", help="Mean close-to-close short return (positive = profitable drop).", width="small"),
                        "W1_Avg_Max_Drop_%": st.column_config.TextColumn("W1 Max Drop (MFE)", help="Mean Maximum Favorable Excursion (intraday low drop) during Week 1.", width="small"),
                        "W2_Win_Rate_%": st.column_config.TextColumn("W2 Win Rate", help="Next-week Friday close short win rate.", width="small"),
                        "W2_Avg_Ret_%": st.column_config.TextColumn("W2 Avg Ret %", help="Next-week mean return from Monday entry.", width="small"),
                        "W2_Continuation_%": st.column_config.TextColumn("W2 Cont %", help="Percentage of Week 1 winners that remained in profit through Week 2.", width="small"),
                        "W3_Win_Rate_%": st.column_config.TextColumn("W3 Win Rate", help="Third-week Friday close short win rate.", width="small"),
                        "W3_Avg_Ret_%": st.column_config.TextColumn("W3 Avg Ret %", help="Third-week mean return from Monday entry.", width="small"),
                        "W3_Continuation_%": st.column_config.TextColumn("W3 Cont %", help="Percentage of Week 2 winners that remained in profit through Week 3.", width="small")
                    }
                )

                # CSV Download
                csv_bt = filtered_lb.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Export 3-Week Follow-Through Backtest Leaderboard (CSV)",
                    data=csv_bt,
                    file_name=f"Monday_1H_3Week_FollowThrough_Backtest_{base_meta.get('live_date', 'today')}.csv",
                    mime="text/csv",
                    width="stretch",
                    key="btn_dl_bt_v2"
                )

                # Trade-by-trade drilldown
                st.markdown("---")
                st.markdown("##### 🔬 Trade-by-Trade Historical Drill-Down")
                st.caption("Inspect individual Monday signals, entry prices, and multi-week returns for any selected F&O stock.")
                ticker_list = filtered_lb["Ticker"].tolist()
                if ticker_list:
                    sel_ticker = st.selectbox("Select Ticker for Detailed Trade Log:", ticker_list, index=0, key="sel_bt_ticker_v2")
                    stock_signals = signals_map.get(sel_ticker, pd.DataFrame())
                    if not stock_signals.empty:
                        st.dataframe(
                            stock_signals.style.format({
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
                            key="monday_followthrough_drill_grid",
                            width="stretch",
                            height=min(400, 55 + len(stock_signals) * 38)
                        )
            else:
                st.info("ℹ️ No stocks met the backtest criteria with the current minimum signal threshold. Try reducing 'Min Signals' or loosening R1 tolerance.")

        # Documentation expander
        with st.expander("📖 Developer Documentation: 3-Week Short Follow-Through Backtest Architecture"):
            st.markdown(r"""
            #### 1. Architecture & Execution Flow
            - **Decoupled Timeframes:** Uses 1-Hour candles strictly to identify Monday 09:15–10:15 AM red bars and anchor entry at 10:15 AM Open (`Open.shift(-1)`). Forward multi-week returns are measured against completed Friday closes (`W-FRI`).
            - **Zero Look-Ahead Guarantee:** Weekly pivots ($W\_P = (H_w + L_w + C_w)/3$) and Resistance 1 ($W\_R1 = 2W\_P - L_w$) are strictly shifted by 1 week (`shift(1)`) before aligning with Monday intraday bars.
            - **Short Follow-Through Formulas:**
              $$\text{Close Return } (W_w) = \frac{\text{Entry} - W_w\text{ Close}}{\text{Entry}} \times 100$$
              $$\text{Max Drop / MFE } (W_w) = \frac{\text{Entry} - W_w\text{ Low}}{\text{Entry}} \times 100$$
              $$\text{Bearish Outcome } (W_w) = (W_w\text{ Close} < \text{Entry})$$
            - **Continuation Rates:**
              - $W_2\text{ Continuation } \% = \frac{\sum (W_1\text{ Red} \land W_2\text{ Red})}{\sum W_1\text{ Red}} \times 100$
              - $W_3\text{ Continuation } \% = \frac{\sum (W_2\text{ Red} \land W_3\text{ Red})}{\sum W_2\text{ Red}} \times 100$
            """)


# =====================================================================
# TAB 3 POSITION: DEDICATED MONDAY R1 & S1 (STRICT OPEN) SCANNER
# =====================================================================
with tab_mon_r1_s1:
    st.markdown("#### 3. 📅 Monday Weekly R1 & S1 Scanner (Strict Monday Open)")
    st.caption(
        "Evaluates strictly the **Monday 09:15–10:15 AM IST 1H opening candle** for stocks that opened **at/beyond Weekly R1** "
        "(Bearish Rejection setups) or **at/below Weekly S1** (Bullish Bounce setups)."
    )

    ist_today_date = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    c_mon_top1, c_mon_top2, c_mon_top3 = st.columns([1.4, 1, 1])
    with c_mon_top1:
        strict_today_only = st.toggle(
            f"Restrict Strictly to Today's Monday ({ist_today_date.strftime('%Y-%m-%d')})",
            value=False,
            key="mon_r1_s1_strict_today",
            help="When ON, filters strictly to today's Monday 09:15 AM bar (empty on Tue-Fri or pre-market). When OFF, uses the latest Monday 09:15 AM bar."
        )
    with c_mon_top2:
        strict_mon_open_default = st.toggle(
            "Strict Monday Open at R1 / S1",
            value=True,
            key="mon_r1_s1_strict_open",
            help="ON (Default): Strictly requires Monday 1H Open >= R1*0.995 (for R1) or 1H Open <= S1*1.005 (for S1)."
        )
    with c_mon_top3:
        open_band_pct = st.slider(
            "Open Proximity Buffer %",
            min_value=0.10,
            max_value=2.00,
            value=0.50,
            step=0.10,
            key="mon_r1_s1_open_buf",
            help="Allowable buffer around Weekly R1/S1 when evaluating raw Monday Opens (default 0.50%)."
        ) / 100.0

    strict_date_arg = ist_today_date.isoformat() if strict_today_only else ""

    _mon_seg_opts = [
        "⚡ Daily Open > Daily R1 / < Daily S1 (Monday)",
        "🧭 Weekly R1 & S1 Combined View",
        "🔴 Monday Weekly R1 Open Rejection (Short)",
        "🟢 Monday Weekly S1 Open Bounce (Long)"
    ]
    _mon_view = st.segmented_control(
        "Monday Scanner View",
        options=_mon_seg_opts,
        default=_mon_seg_opts[0],
        required=True,
        key="mon_r1_s1_seg",
        label_visibility="collapsed",
    ) or _mon_seg_opts[0]

    if _mon_view == _mon_seg_opts[0]:
        st.markdown("##### ⚡ New-Week Monday: Strict Daily Open > Daily R1 & Daily Open < Daily S1")
        st.caption(
            "Computes prior day (Friday) Daily Pivots ($PP_d = (PDH+PDL+PDC)/3$, $R1_d = 2PP_d - PDL$, $S1_d = 2PP_d - PDH$) "
            "and flags stocks whose Monday opening price satisfies **`Daily Open > Daily R1`** or **`Daily Open < Daily S1`**."
        )

        daily_open_df = get_monday_daily_open_r1_s1_cached(
            tuple(selected_symbols),
            strict_date_arg,
        )
        daily_open_df = _filter_by_stage0_syms(daily_open_df, sym_col="Symbol")
        daily_open_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
            daily_open_df, stage0_cfg["primary_regime"], direction_cols=["Bias", "Signal"],
        )

        above_cnt = int((daily_open_df["Bias"] == "ABOVE_DAILY_R1").sum()) if not daily_open_df.empty else 0
        below_cnt = int((daily_open_df["Bias"] == "BELOW_DAILY_S1").sum()) if not daily_open_df.empty else 0
        dbl_cnt = int(daily_open_df["Double_Aligned"].sum()) if not daily_open_df.empty else 0
        mon_dt_lbl = daily_open_df["Monday_Date"].iloc[0] if not daily_open_df.empty else ("Today" if strict_today_only else "Latest Mon")

        dm1, dm2, dm3, dm4 = st.columns(4)
        dm1.metric("🟢 Daily Open > Daily R1", above_cnt)
        dm2.metric("🔴 Daily Open < Daily S1", below_cnt)
        dm3.metric("🔥 Daily + Weekly Aligned", dbl_cnt)
        dm4.metric("📅 Evaluated Monday Date", mon_dt_lbl)

        daily_filter_mode = st.radio(
            "Filter Monday Daily Open Condition:",
            options=[
                "All (> Daily R1 or < Daily S1)",
                "🟢 Daily Open > Daily R1 Only",
                "🔴 Daily Open < Daily S1 Only",
                "🔥 Double Aligned Only (Matches Daily & Weekly R1/S1)",
            ],
            horizontal=True,
            key="mon_daily_r1_s1_filter_radio",
        )

        view_daily_mon = daily_open_df.copy()
        if not view_daily_mon.empty:
            if daily_filter_mode.startswith("🟢"):
                view_daily_mon = view_daily_mon[view_daily_mon["Bias"] == "ABOVE_DAILY_R1"]
            elif daily_filter_mode.startswith("🔴"):
                view_daily_mon = view_daily_mon[view_daily_mon["Bias"] == "BELOW_DAILY_S1"]
            elif daily_filter_mode.startswith("🔥"):
                view_daily_mon = view_daily_mon[view_daily_mon["Double_Aligned"] == True]

        if not view_daily_mon.empty:
            disp_cols = [
                "Symbol", "Monday_Date", "Signal", "Daily_Open", "Daily_R1", "Daily_S1",
                "Dist_vs_Daily_Lvl%", "Daily_PP", "Weekly_R1", "Weekly_S1",
                "Double_Aligned", "Prev_Close", "Day_Close", "Open_Source"
            ]
            d_mon_fmt = {
                "Daily_Open": "₹{:.2f}",
                "Daily_R1": "₹{:.2f}",
                "Daily_S1": "₹{:.2f}",
                "Daily_PP": "₹{:.2f}",
                "Dist_vs_Daily_Lvl%": "{:+.2f}%",
                "Weekly_R1": "₹{:.2f}",
                "Weekly_S1": "₹{:.2f}",
                "Prev_Close": "₹{:.2f}",
                "Day_Close": "₹{:.2f}",
            }
            dmon_view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
            if dmon_view_mode == "📱 Signal Cards":
                _dm_cards = view_daily_mon.copy()
                if "LTP" not in _dm_cards.columns and "Day_Close" in _dm_cards.columns:
                    _dm_cards["LTP"] = _dm_cards["Day_Close"]
                if "Plan_Entry" not in _dm_cards.columns and "Daily_PP" in _dm_cards.columns:
                    _dm_cards["Plan_Entry"] = _dm_cards["Daily_PP"]
                if "Plan_SL" not in _dm_cards.columns and "Daily_S1" in _dm_cards.columns:
                    _dm_cards["Plan_SL"] = _dm_cards["Daily_S1"]
                if "Plan_T1" not in _dm_cards.columns and "Daily_R1" in _dm_cards.columns:
                    _dm_cards["Plan_T1"] = _dm_cards["Daily_R1"]
                if "MTF_Signal" not in _dm_cards.columns and "Signal" in _dm_cards.columns:
                    _dm_cards["MTF_Signal"] = _dm_cards["Signal"]
                ui_theme.render_signal_cards_grid(_dm_cards, max_cards=25, selected_sym=st.session_state.get("selected_ticker"))
            else:
                _dm_cols = (
                    ui_theme.get_compact_table_columns("mon_r1_s1", disp_cols)
                    if dmon_view_mode == "📋 Compact (6 Cols)"
                    else disp_cols
                )
                view_d_mon_tbl = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    view_daily_mon[_dm_cols], source_df=_stage0_ref_df if not _stage0_ref_df.empty else all_df, currency="₹", fmt_dict=d_mon_fmt,
                )
                st.dataframe(
                    view_d_mon_tbl.style.format({k: v for k, v in d_mon_fmt.items() if k in view_d_mon_tbl.columns}, na_rep="N/A"),
                    width="stretch",
                    height=min(520, max(240, 55 + len(view_daily_mon) * 36)),
                    hide_index=True,
                )
            csv_d_mon = view_daily_mon[disp_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Monday Daily Open > R1 / < S1 CSV",
                data=csv_d_mon,
                file_name=f"Monday_Daily_Open_R1_S1_{base_meta.get('live_date', 'today')}.csv",
                mime="text/csv",
                key="btn_dl_mon_daily_r1_s1",
            )
        else:
            st.info("ℹ️ No F&O stocks currently match the Monday Daily Open > Daily R1 or < Daily S1 condition.")

    elif _mon_view == _mon_seg_opts[2]:
        st.markdown("##### 🔴 Monday Weekly R1 1st-Hour (09:15–10:15 AM IST) Open & Rejection Scanner")
        col_mr1, col_mr2, col_mr3 = st.columns([1, 1, 1])
        with col_mr1:
            touch_tol_pct = st.slider(
                "Touch Tolerance % (Section 2)",
                min_value=0.05,
                max_value=1.00,
                value=0.20,
                step=0.05,
                key="mr1_touch_tol_tab3",
                help="Allowable shortfall below Weekly R1 when 1st-hour high reverses just shy of exact touch (default 0.2%)."
            ) / 100.0
        with col_mr2:
            conf_tol_pct = st.slider(
                "Confluence Band % (Section 2)",
                min_value=0.25,
                max_value=2.00,
                value=0.75,
                step=0.05,
                key="mr1_conf_tol_tab3",
                help="Maximum percentage band around Weekly R1 within which secondary resistances qualify as a confluence cluster."
            ) / 100.0
        with col_mr3:
            gap_filter = st.toggle(
                "Strict Open >= R1 Filter",
                value=strict_mon_open_default,
                key="mr1_gap_filter_tab3",
                help="Section 7: Restricts signals strictly to stocks that opened right at or above Weekly R1 (Open >= R1 * 0.995)."
            )

        mr1_df = get_monday_r1_rejections_cached(
            tuple(selected_symbols),
            touch_tol_pct,
            conf_tol_pct,
            gap_filter,
            strict_date_arg,
        )
        if _stage0_dir_bias == "BULL":
            mr1_df = pd.DataFrame()
            st.info("🛡️ **Hidden under Stage 0 (`Bullish > 30W SMA`):** Monday Weekly R1 Rejections are Short setups. Switch Primary Regime to `Bearish < 30W SMA` or `Both` to view Short R1 setups.")
        else:
            mr1_df = _filter_by_stage0_syms(mr1_df, sym_col="Symbol")

        if not mr1_df.empty and not rot_summary_df.empty:
            mr1_df = sector_rotation_engine.annotate_stocks_with_sector_rotation(
                mr1_df, rot_summary_df, symbol_col="Symbol"
            )
            if "bearish" in sector_gate_mode.lower() or "dual" in sector_gate_mode.lower():
                mr1_df = sector_rotation_engine.apply_sector_gatekeeper(
                    mr1_df, "Bearish Gatekeeper (Weakening/Lagging + Breadth < 40%)"
                )

        multi_conf_count = int((mr1_df["Confluence_Count"] >= 2).sum()) if not mr1_df.empty else 0
        mon_date_lbl_r1 = mr1_df["Monday_Date"].iloc[0] if not mr1_df.empty else ("Today" if strict_today_only else "Latest Mon")
        ui_theme.render_bento_kpi_grid(
            [
                {"label": "R1 Open Rejections", "value": len(mr1_df), "color": "#FF5252"},
                {"label": "Multi-Confluence (≥ 2)", "value": multi_conf_count, "color": "#FFD54F"},
                {"label": "Evaluated Monday Date", "value": mon_date_lbl_r1, "color": "#00E5FF", "val_style": "font-size: 1.15rem;"},
                {"label": "Strict Open >= R1", "value": "ON" if gap_filter else "OFF", "color": "#AB47BC", "val_style": "font-size: 1.15rem;"},
            ],
            desktop_cols=4,
            mobile_cols=2,
        )

        if not mr1_df.empty:
            search_mr1 = st.text_input("🔍 Search Symbol or Confluence Level in Monday R1:", "", key="search_mr1_tab3").strip().upper()
            filtered_mr1 = mr1_df
            if search_mr1:
                filtered_mr1 = filtered_mr1[
                    filtered_mr1["Symbol"].str.contains(search_mr1) |
                    filtered_mr1["Confluences"].str.upper().str.contains(search_mr1)
                ]

            mr1_fmt = {
                "Weekly_R1": "₹{:.2f}",
                "1H_Open": "₹{:.2f}",
                "Open_vs_R1%": "{:+.2f}%",
                "1H_High": "₹{:.2f}",
                "1H_Low": "₹{:.2f}",
                "1H_Close": "₹{:.2f}",
                "Entry_Trigger": "₹{:.2f}",
                "Stop_Loss": "₹{:.2f}",
                "Risk_Pts": "₹{:.2f}",
                "Risk_%": "{:.2f}%"
            }
            filtered_mr1_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(
                    filtered_mr1, _stage0_ref_df if not _stage0_ref_df.empty else all_df
                ),
                currency="₹",
                fmt_dict=mr1_fmt,
            )
            h_mr1_tbl = min(500, max(260, 55 + len(filtered_mr1_view) * 38))
            st.dataframe(
                filtered_mr1_view.style.format(mr1_fmt, na_rep="N/A"),
                width="stretch",
                height=h_mr1_tbl,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                    "Monday_Date": st.column_config.TextColumn("Monday Date", width="small"),
                    "Weekly_R1": st.column_config.TextColumn("Weekly R1", width="small"),
                    "1H_Open": st.column_config.TextColumn("Mon Open", width="small"),
                    "Open_vs_R1%": st.column_config.TextColumn("Open vs R1%", width="small"),
                    "1H_Close": st.column_config.TextColumn("1H Close", width="small"),
                    "Entry_Trigger": st.column_config.TextColumn("Entry (< 1H Low)", width="small"),
                    "Stop_Loss": st.column_config.TextColumn("Stop Loss (> 1H High)", width="small"),
                    "Risk_%": st.column_config.TextColumn("Risk %", width="small"),
                    "Confluence_Count": st.column_config.NumberColumn("Confluences", width="small"),
                    "Confluences": st.column_config.TextColumn("Overlapping Resistances", width="large"),
                    "Pattern": st.column_config.TextColumn("Rejection Anatomy", width="medium"),
                    "Candle_Time": st.column_config.TextColumn("1H Candle Time (IST)", width="medium")
                }
            )
            csv_mr1 = filtered_mr1.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Monday Weekly R1 Rejection Setups (CSV)",
                data=csv_mr1,
                file_name=f"Monday_Weekly_R1_Rejections_{base_meta.get('live_date', 'today')}.csv",
                mime="text/csv",
                width="stretch",
                key="btn_dl_r1_tab3"
            )
        else:
            st.info("ℹ️ No Monday Weekly R1 Open Rejection setups match the current strict open criteria.")

        with st.expander("📖 Developer Documentation: Monday Weekly R1 1st-Hour Rejection & Resistance Confluence Architecture"):
            st.markdown(r"""
            #### 1. System Overview & Strict No-Lookahead Guarantee
            - **Run Window:** Mondays at/after 10:16 AM IST once the 09:15–10:15 AM 60-minute candle is finalized.
            - **Strict No-Lookahead Guarantee:** All pivot, swing, and moving-average levels are computed strictly prior to Monday (`date < target_monday.date()`). Monthly pivots further filter for prior completed month (`to_period("M") < target_monday.to_period("M")`).

            #### 2. Multi-Timeframe Resistance Calculations (9 Derived Levels)
            - **Weekly R1 (Primary Anchor):** $P_w = (H_w + L_w + C_w) / 3$; $R_1 = 2 P_w - L_w$.
            - **PWH, PDH, Weekly Cam H3/H4, Monthly PP/R1, 100 & 200 Daily EMAs.**

            #### 3. Core Rejection & Strict Open Criteria
            1. **Strict Monday Open:** `1H_Open >= Weekly_R1 * 0.995` (enabled by default in Tab 3).
            2. **Test or Pierce Weekly R1:** $H \ge \text{Weekly\_R1} \times (1 - \text{TOUCH\_TOL\_PCT})$.
            3. **Close Below Weekly R1:** $C < \text{Weekly\_R1}$.
            4. **Bearish Rejection Structure:** Red candle ($C < O$) OR upper rejection wick $\ge$ real body.
            """)

    elif _mon_view == _mon_seg_opts[3]:
        st.markdown("##### 🟢 Monday Weekly S1 1st-Hour (09:15–10:15 AM IST) Open & Support Bounce Scanner")
        col_ms1, col_ms2, col_ms3 = st.columns([1, 1, 1])
        with col_ms1:
            touch_tol_s1 = st.slider(
                "Touch Tolerance % (Section 2)",
                min_value=0.05,
                max_value=1.00,
                value=0.20,
                step=0.05,
                key="s1_touch_tol_v2",
                help="Allowable shortfall above Weekly S1 when 1st-hour low reverses just shy of exact touch (default 0.2%)."
            ) / 100.0
        with col_ms2:
            conf_tol_s1 = st.slider(
                "Confluence Band % (Section 2)",
                min_value=0.25,
                max_value=2.00,
                value=0.75,
                step=0.05,
                key="s1_conf_tol_v2",
                help="Maximum percentage band around Weekly S1 within which secondary supports qualify as a confluence cluster."
            ) / 100.0
        with col_ms3:
            gap_filter_s1 = st.toggle(
                "Strict Open <= S1 Filter",
                value=strict_mon_open_default,
                key="s1_gap_filter_v2",
                help="Section 7: Restricts signals strictly to stocks that opened right at or below Weekly S1 (Open <= S1 * 1.005)."
            )

        ms1_df = get_monday_s1_bounces_cached(
            tuple(selected_symbols),
            touch_tol_s1,
            conf_tol_s1,
            gap_filter_s1,
            strict_date_arg,
        )
        if _stage0_dir_bias == "BEAR":
            ms1_df = pd.DataFrame()
            st.info("🛡️ **Hidden under Stage 0 (`Bearish < 30W SMA`):** Monday Weekly S1 Bounces are Long setups. Switch Primary Regime to `Bullish > 30W SMA` or `Both` to view Long S1 setups.")
        else:
            ms1_df = _filter_by_stage0_syms(ms1_df, sym_col="Symbol")

        multi_conf_s1 = int((ms1_df["Confluence_Count"] >= 2).sum()) if not ms1_df.empty else 0
        mon_date_lbl_s1 = ms1_df["Monday_Date"].iloc[0] if not ms1_df.empty else ("Today" if strict_today_only else "Latest Mon")
        ui_theme.render_bento_kpi_grid(
            [
                {"label": "S1 Open Bounces", "value": len(ms1_df), "color": "#00E676"},
                {"label": "Multi-Support Confluence (≥ 2)", "value": multi_conf_s1, "color": "#FFD54F"},
                {"label": "Evaluated Monday Date", "value": mon_date_lbl_s1, "color": "#00E5FF", "val_style": "font-size: 1.15rem;"},
                {"label": "Strict Open <= S1", "value": "ON" if gap_filter_s1 else "OFF", "color": "#AB47BC", "val_style": "font-size: 1.15rem;"},
            ],
            desktop_cols=4,
            mobile_cols=2,
        )

        if not ms1_df.empty:
            search_ms1 = st.text_input("🔍 Search Symbol or Confluence Level in Monday S1 Bounces:", "", key="search_ms1_v2").strip().upper()
            filtered_ms1 = ms1_df
            if search_ms1:
                filtered_ms1 = filtered_ms1[
                    filtered_ms1["Symbol"].str.contains(search_ms1) |
                    filtered_ms1["Confluences"].str.upper().str.contains(search_ms1)
                ]

            ms1_fmt = {
                "Weekly_S1": "₹{:.2f}",
                "1H_Open": "₹{:.2f}",
                "Open_vs_S1%": "{:+.2f}%",
                "1H_High": "₹{:.2f}",
                "1H_Low": "₹{:.2f}",
                "1H_Close": "₹{:.2f}",
                "Entry_Trigger": "₹{:.2f}",
                "Stop_Loss": "₹{:.2f}",
                "Risk_Pts": "₹{:.2f}",
                "Risk_%": "{:.2f}%"
            }
            filtered_ms1_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(
                    filtered_ms1, _stage0_ref_df if not _stage0_ref_df.empty else all_df
                ),
                currency="₹",
                fmt_dict=ms1_fmt,
            )
            h_ms1_tbl = min(500, max(260, 55 + len(filtered_ms1_view) * 38))
            st.dataframe(
                filtered_ms1_view.style.format(ms1_fmt, na_rep="N/A"),
                width="stretch",
                height=h_ms1_tbl,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                    "Monday_Date": st.column_config.TextColumn("Monday Date", width="small"),
                    "Weekly_S1": st.column_config.TextColumn("Weekly S1", width="small"),
                    "1H_Open": st.column_config.TextColumn("Mon Open", width="small"),
                    "Open_vs_S1%": st.column_config.TextColumn("Open vs S1%", width="small"),
                    "1H_Close": st.column_config.TextColumn("1H Close", width="small"),
                    "Entry_Trigger": st.column_config.TextColumn("Entry (> 1H High)", width="small"),
                    "Stop_Loss": st.column_config.TextColumn("Stop Loss (< 1H Low)", width="small"),
                    "Risk_%": st.column_config.TextColumn("Risk %", width="small"),
                    "Confluence_Count": st.column_config.NumberColumn("Confluences", width="small"),
                    "Confluences": st.column_config.TextColumn("Overlapping Supports", width="large"),
                    "Pattern": st.column_config.TextColumn("Bounce Anatomy", width="medium"),
                    "Candle_Time": st.column_config.TextColumn("1H Candle Time (IST)", width="medium")
                }
            )
            csv_ms1 = filtered_ms1.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Monday Weekly S1 Bounce Setups (CSV)",
                data=csv_ms1,
                file_name=f"Monday_Weekly_S1_Bounces_{base_meta.get('live_date', 'today')}.csv",
                mime="text/csv",
                width="stretch",
                key="btn_dl_s1_v2"
            )
        else:
            st.info("ℹ️ No Monday Weekly S1 Support Bounce setups match the current strict open criteria.")

        with st.expander("📖 Developer Documentation: Monday Weekly S1 1st-Hour Support Bounce & Confluence Architecture"):
            st.markdown(r"""
            #### 1. System Overview & Strict No-Lookahead Guarantee
            - **Run Window:** Mondays at/after 10:16 AM IST once the 09:15–10:15 AM 60-minute candle is finalized.
            - **Weekly S1 (Primary Anchor):** $P_w = (H_w + L_w + C_w) / 3$; $S_1 = 2 P_w - H_w$.

            #### 2. Core Support Bounce & Strict Open Criteria
            1. **Strict Monday Open:** `1H_Open <= Weekly_S1 * 1.005` (enabled by default in Tab 3).
            2. **Test or Undercut Weekly S1:** $L \le \text{Weekly\_S1} \times (1 + \text{TOUCH\_TOL\_PCT})$.
            3. **Close Back Above Weekly S1:** $C > \text{Weekly\_S1}$.
            4. **Bullish Reversal Structure:** Green candle ($C > O$) OR lower rejection wick $\ge$ real body.
            """)

    elif _mon_view == _mon_seg_opts[1]:
        mr1_df = pd.DataFrame() if _stage0_dir_bias == "BULL" else _filter_by_stage0_syms(
            get_monday_r1_rejections_cached(
                tuple(selected_symbols), 0.0020, 0.0075, strict_mon_open_default, strict_date_arg
            ),
            sym_col="Symbol",
        )
        ms1_df = pd.DataFrame() if _stage0_dir_bias == "BEAR" else _filter_by_stage0_syms(
            get_monday_s1_bounces_cached(
                tuple(selected_symbols), 0.0020, 0.0075, strict_mon_open_default, strict_date_arg
            ),
            sym_col="Symbol",
        )
        st.markdown("##### ⚡ Unified Strict Monday Open Matrix (R1 & S1 Qualifying Stocks)")
        show_open_only_unconfirmed = st.checkbox(
            "Include All Monday Opens Near/Beyond R1 or S1 (Before 1H Rejection/Bounce Confirmation)",
            value=False,
            key="mon_comb_include_unconfirmed",
            help="When unchecked, shows strictly Confirmed R1 Rejections (Open >= R1) and Confirmed S1 Bounces (Open <= S1). When checked, shows EVERY stock that opened at/beyond Weekly R1 or S1 on Monday."
        )

        if show_open_only_unconfirmed:
            comb_df = _filter_by_stage0_syms(
                get_monday_open_r1_s1_raw_cached(
                    tuple(selected_symbols),
                    open_band_pct,
                    strict_date_arg,
                ),
                sym_col="Symbol",
            )
            comb_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
                comb_df, stage0_cfg["primary_regime"], direction_cols=["Level_Type"],
            )
            cm1, cm2, cm3 = st.columns(3)
            r1_open_cnt = int((comb_df["Level_Type"] == "Weekly R1").sum()) if not comb_df.empty else 0
            s1_open_cnt = int((comb_df["Level_Type"] == "Weekly S1").sum()) if not comb_df.empty else 0
            cm1.metric("🔴 Opened at/above Weekly R1", r1_open_cnt)
            cm2.metric("🟢 Opened at/below Weekly S1", s1_open_cnt)
            cm3.metric("📅 Total Monday R1/S1 Opens", len(comb_df))

            if not comb_df.empty:
                comb_fmt = {
                    "Weekly_Level": "₹{:.2f}",
                    "1H_Open": "₹{:.2f}",
                    "Open_vs_Level%": "{:+.2f}%",
                    "1H_High": "₹{:.2f}",
                    "1H_Low": "₹{:.2f}",
                    "1H_Close": "₹{:.2f}",
                }
                comb_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(
                        comb_df, _stage0_ref_df if not _stage0_ref_df.empty else all_df
                    ),
                    currency="₹",
                    fmt_dict=comb_fmt,
                )
                st.dataframe(
                    comb_view.style.format(comb_fmt, na_rep="N/A"),
                    width="stretch",
                    height=min(520, max(240, 55 + len(comb_df) * 36)),
                    hide_index=True,
                )
                csv_comb = comb_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export All Monday R1/S1 Open Matches (CSV)",
                    data=csv_comb,
                    file_name=f"Monday_Strict_Open_R1_S1_{base_meta.get('live_date', 'today')}.csv",
                    mime="text/csv",
                    key="btn_dl_mon_comb_raw",
                )
            else:
                st.info("ℹ️ No stocks opened at/beyond Weekly R1 or Weekly S1 on the evaluated Monday.")
        else:
            comb_rows = []
            if not mr1_df.empty:
                r1_part = mr1_df.copy()
                r1_part.insert(1, "Setup_Side", "🔴 R1 Open Rejection (Short)")
                r1_part = r1_part.rename(columns={"Weekly_R1": "Weekly_Level", "Open_vs_R1%": "Open_vs_Level%"})
                comb_rows.append(r1_part)
            if not ms1_df.empty:
                s1_part = ms1_df.copy()
                s1_part.insert(1, "Setup_Side", "🟢 S1 Open Bounce (Long)")
                s1_part = s1_part.rename(columns={"Weekly_S1": "Weekly_Level", "Open_vs_S1%": "Open_vs_Level%"})
                comb_rows.append(s1_part)

            cm1, cm2, cm3 = st.columns(3)
            cm1.metric("🔴 Confirmed R1 Open Rejections", len(mr1_df))
            cm2.metric("🟢 Confirmed S1 Open Bounces", len(ms1_df))
            cm3.metric("📅 Total Strict Monday R1/S1", len(mr1_df) + len(ms1_df))

            if comb_rows:
                unified_df = pd.concat(comb_rows, ignore_index=True)
                unified_cols = [
                    c for c in [
                        "Symbol", "Setup_Side", "Monday_Date", "Weekly_Level", "1H_Open",
                        "Open_vs_Level%", "1H_High", "1H_Low", "1H_Close",
                        "Entry_Trigger", "Stop_Loss", "Risk_%", "Confluence_Count",
                        "Confluences", "Pattern", "Candle_Time"
                    ] if c in unified_df.columns
                ]
                unified_df = unified_df[unified_cols].sort_values(
                    by=["Confluence_Count", "Risk_%"], ascending=[False, True]
                ).reset_index(drop=True)
                uni_fmt = {
                    "Weekly_Level": "₹{:.2f}",
                    "1H_Open": "₹{:.2f}",
                    "Open_vs_Level%": "{:+.2f}%",
                    "1H_High": "₹{:.2f}",
                    "1H_Low": "₹{:.2f}",
                    "1H_Close": "₹{:.2f}",
                    "Entry_Trigger": "₹{:.2f}",
                    "Stop_Loss": "₹{:.2f}",
                    "Risk_%": "{:.2f}%",
                }
                unified_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(
                        unified_df, _stage0_ref_df if not _stage0_ref_df.empty else all_df
                    ),
                    currency="₹",
                    fmt_dict=uni_fmt,
                )
                st.dataframe(
                    unified_view.style.format(uni_fmt, na_rep="N/A"),
                    width="stretch",
                    height=min(520, max(260, 55 + len(unified_df) * 36)),
                    hide_index=True,
                )
                csv_uni = unified_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export Combined Strict Monday R1/S1 Setups (CSV)",
                    data=csv_uni,
                    file_name=f"Monday_Confirmed_Strict_Open_R1_S1_{base_meta.get('live_date', 'today')}.csv",
                    mime="text/csv",
                    key="btn_dl_mon_comb_conf",
                )
            else:
                st.info(
                    "ℹ️ No Confirmed Strict-Open R1 Rejections or S1 Bounces found on the evaluated Monday. "
                    "Enable the checkbox above to view raw Monday Opens near R1/S1 prior to 1H close confirmation."
                )


# =====================================================================
# TAB FIB: ADVANCED FIBONACCI & HIGH BETA CONFLUENCE (POINTS 1 - 10)
# =====================================================================
with tab_fib:
    st.markdown("#### 📐 Advanced Fibonacci Retracement & High Beta F&O Confluence Engine")
    st.caption("Module: `Fibonacci_Screener_V2` | Implements Multi-Timeframe (MTF) clustering, Blue Sky extensions, Volume Profile confluence, and institutional price action.")

    _fib_seg_opts = [
        "Part I: Advanced Fibonacci (Points 1-4)",
        "Part II: High Beta F&O Confluences (Points 5-10)",
        "Part III: 🏛️ 1H Classical Patterns: Head & Shoulders & Inverse H&S",
        "Part IV: ⚡ 100-Day EMA Rejection & Fib Confluence",
        "Full Fibonacci Screener Monitor & CSV Export"
    ]
    _fib_view = st.segmented_control(
        "Fibonacci View",
        options=_fib_seg_opts,
        default=_fib_seg_opts[0],
        required=True,
        key="fib_sub_seg",
        label_visibility="collapsed",
    ) or _fib_seg_opts[0]

    if _fib_view == _fib_seg_opts[0]:
        st.markdown("##### Part I: Golden Pocket (0.618), MTF Clusters, Extensions, VP Confluence & Wick Rejections")
        p1_cols = [
            "Symbol", "LTP", "Chg%", "Swing_Type_1H", "Fib_0618_1H",
            "Ext_Target_1", "Ext_Target_2", "Dist_To_Ext_1%", "Ext_Setup_Tag", "Is_Ext_Breakout",
            "Is_Golden_Pocket_Confluence", "Is_Golden_Pocket", "Is_Golden_Zone_Pullback",
            "Is_Cluster_Active", "Cluster_Bias", "Cluster_Level_Price",
            "Cluster_Target_1", "Cluster_Target_2", "Cluster_Labels",
            "Vol_Fib_Confluence_Flag", "Confluence_Node_Type", "Confluence_Node_Price",
            "Is_Fib_Rejection", "Rejection_Level", "Rejection_Wick%", "Rejection_Tag"
        ]
        available_p1_cols = [c for c in p1_cols if c in all_df.columns]
        p1_df = all_df[available_p1_cols].copy()

        # Quick Highlights
        cl_active_df = p1_df[p1_df.get("Is_Cluster_Active", False) == True]
        ext_active_df = p1_df[p1_df.get("Is_Ext_Breakout", False) == True]
        vp_gp_active_df = p1_df[p1_df.get("Vol_Fib_Confluence_Flag", False) == True]
        wick_active_df = p1_df[p1_df.get("Is_Fib_Rejection", False) == True]

        col_h1, col_h2, col_h3, col_h4, col_h5, col_h6 = st.columns(6)
        col_h1.metric("⭐ GP Confluence", stats.get("fib_gp_confluence_count", 0))
        col_h2.metric("🟡 At Golden Pocket", stats.get("fib_at_gp_count", 0))
        col_h3.metric("MTF Clusters", len(cl_active_df))
        col_h4.metric("Extension Breakouts", len(ext_active_df))
        col_h5.metric("VP + GP Confluence", len(vp_gp_active_df))
        col_h6.metric("15m Wick Rejection", len(wick_active_df))

        fmt_p1 = {
            "LTP": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "Fib_0618_1H": "₹{:.2f}",
            "Ext_Target_1": "₹{:.2f}",
            "Ext_Target_2": "₹{:.2f}",
            "Dist_To_Ext_1%": "{:+.2f}%",
            "Cluster_Level_Price": "₹{:.2f}",
            "Cluster_Target_1": "₹{:.2f}",
            "Cluster_Target_2": "₹{:.2f}",
            "Confluence_Node_Price": "₹{:.2f}",
            "Rejection_Level": "₹{:.2f}",
            "Rejection_Wick%": "{:.1f}%"
        }
        p1_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            p1_df, source_df=all_df, currency="₹", fmt_dict=fmt_p1,
        )
        h_p1 = min(460, max(260, 55 + len(p1_df) * 36))
        st.dataframe(
            p1_df.style.format({k: v for k, v in fmt_p1.items() if k in p1_df.columns}, na_rep="N/A"),
            width="stretch",
            height=h_p1
        )

    elif _fib_view == _fib_seg_opts[1]:
        st.markdown("##### Part II: Golden Pivots, Camarilla Traps, Prem/Disc Oscillator & Macro Swings")
        p2_cols = [
            "Symbol", "LTP", "Chg%", "Fib_0618_1H",
            "Weekly_Fib_Target_1", "Weekly_Fib_Target_2", "Weekly_CPR_Squeeze_Active", "Weekly_Fib_Exp_Bull", "Weekly_Fib_Exp_Bear",
            "Is_Golden_Pivot_Bullish", "Is_Golden_Pivot_Bearish", "Golden_Pivot_Zone",
            "Is_Camarilla_Trap_Bull", "Is_Camarilla_Trap_Bear", "Camarilla_Trap_Level", "Camarilla_Trap_Tag",
            "Prem_Disc_Status", "Dist_From_POC_ATR",
            "Is_Macro_Anchor_Bull", "Is_Macro_Anchor_Bear", "Macro_Anchor_Zone", "Macro_Anchor_Tag",
            "Is_Inside_Week_GP_Bull", "Is_Inside_Week_GP_Bear", "Inside_Week_GP_Status"
        ]
        available_p2_cols = [c for c in p2_cols if c in all_df.columns]
        p2_df = all_df[available_p2_cols].copy()

        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        col_k1.metric("Golden Pivots", int((all_df.get("Is_Golden_Pivot_Bullish", False) | all_df.get("Is_Golden_Pivot_Bearish", False)).sum()))
        col_k2.metric("Camarilla Traps", int((all_df.get("Is_Camarilla_Trap_Bull", False) | all_df.get("Is_Camarilla_Trap_Bear", False)).sum()))
        col_k3.metric("Macro Anchor Swings", int((all_df.get("Is_Macro_Anchor_Bull", False) | all_df.get("Is_Macro_Anchor_Bear", False)).sum()))
        col_k4.metric("Inside Week @ 0.618", int((all_df.get("Is_Inside_Week_GP_Bull", False) | all_df.get("Is_Inside_Week_GP_Bear", False)).sum()))

        fmt_p2 = {
            "LTP": "₹{:.2f}",
            "Chg%": "{:+.2f}%",
            "Fib_0618_1H": "₹{:.2f}",
            "Weekly_Fib_Target_1": "₹{:.2f}",
            "Weekly_Fib_Target_2": "₹{:.2f}",
            "Golden_Pivot_Zone": "₹{:.2f}",
            "Camarilla_Trap_Level": "₹{:.2f}",
            "Macro_Anchor_Zone": "₹{:.2f}"
        }
        p2_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            p2_df, source_df=all_df, currency="₹", fmt_dict=fmt_p2,
        )
        h_p2 = min(460, max(260, 55 + len(p2_df) * 36))
        st.dataframe(
            p2_df.style.format({k: v for k, v in fmt_p2.items() if k in p2_df.columns}, na_rep="N/A"),
            width="stretch",
            height=h_p2
        )

    elif _fib_view == _fib_seg_opts[2]:
        st.markdown("##### Part III: 🏛️ 1-Hour Classical Price Action Patterns (Head & Shoulders & Inverse H&S)")
        st.caption("Automated quantitative detection of institutional reversal formations on 1-Hour OHLCV data. Evaluates Head prominence, shoulder symmetry, dynamic sloped necklines, volume-confirmed breakdowns/breakouts, and measured-move price targets.")

        # Controls & Filter Row
        c_hs1, c_hs2, c_hs3, c_hs_btn = st.columns([2, 2, 2, 1])
        with c_hs1:
            hs_dir_filter = st.selectbox(
                "🎯 Pattern Direction:",
                [
                    "All Patterns (Bullish & Bearish)",
                    "🔻 Bearish Head & Shoulders (Tops)",
                    "🚀 Bullish Inverse Head & Shoulders (Bottoms)"
                ],
                index=0,
                key="sel_hs_dir"
            )
        with c_hs2:
            hs_stat_filter = st.selectbox(
                "⚡ Signal Status:",
                [
                    "All Signals (Breakouts, Breakdowns & Forming)",
                    "🔥 Confirmed Breakouts / Breakdowns Only",
                    "👀 Forming Only (Watch Neckline)"
                ],
                index=0,
                key="sel_hs_stat"
            )
        with c_hs3:
            hs_order = st.selectbox(
                "🔍 Swing Sensitivity (Lookback Order):",
                [3, 4, 5],
                index=0,
                help="Requires N hourly candles on both sides of each peak. 3 = Sensitive / Responsive intraday (~1 day); 5 = Multi-day structural (~1.5-2 days).",
                key="sel_hs_order"
            )
        with c_hs_btn:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Scan 1H", help="Refresh 1H Classical Pattern Detection", width="stretch", key="btn_rescan_hs"):
                get_classical_patterns_cached.clear()

        with st.spinner(f"Analyzing 1-Hour structural peaks, dynamic necklines & measured targets for {len(selected_symbols)} F&O symbols..."):
            hs_raw_df = _filter_by_stage0_syms(
                get_classical_patterns_cached(tuple(selected_symbols), hs_order),
                sym_col="Symbol",
            )
            hs_raw_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
                hs_raw_df, stage0_cfg["primary_regime"], direction_cols=["Direction"], allow_neutral=False,
            )
        if _stage0_dir_bias == "BULL":
            st.caption("🛡️ **Stage 0 Directional Filter (`Bullish > 30W SMA`):** Auto-hiding Bearish Head & Shoulders Tops (showing Bullish Inverse H&S only).")
        elif _stage0_dir_bias == "BEAR":
            st.caption("🛡️ **Stage 0 Directional Filter (`Bearish < 30W SMA`):** Auto-hiding Bullish Inverse H&S Bottoms (showing Bearish H&S Tops only).")

        hs_filtered = hs_raw_df.copy() if not hs_raw_df.empty else pd.DataFrame()
        if not hs_filtered.empty:
            if hs_dir_filter == "🔻 Bearish Head & Shoulders (Tops)":
                hs_filtered = hs_filtered[hs_filtered["Direction"] == "Bearish"]
            elif hs_dir_filter == "🚀 Bullish Inverse Head & Shoulders (Bottoms)":
                hs_filtered = hs_filtered[hs_filtered["Direction"] == "Bullish"]

            if hs_stat_filter == "🔥 Confirmed Breakouts / Breakdowns Only":
                hs_filtered = hs_filtered[hs_filtered["Status"].str.contains("BREAK", case=False, na=False)]
            elif hs_stat_filter == "👀 Forming Only (Watch Neckline)":
                hs_filtered = hs_filtered[hs_filtered["Status"].str.contains("FORMING", case=False, na=False)]

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        n_total = len(hs_raw_df) if not hs_raw_df.empty else 0
        n_confirmed = int(hs_raw_df["Status"].str.contains("BREAK", case=False, na=False).sum()) if not hs_raw_df.empty else 0
        n_forming = int(hs_raw_df["Status"].str.contains("FORMING", case=False, na=False).sum()) if not hs_raw_df.empty else 0
        max_rr = float(hs_raw_df["R_R"].max()) if not hs_raw_df.empty else 0.0

        col_m1.metric("Total 1H Patterns", n_total, f"Across {len(selected_symbols)} Scanned")
        col_m2.metric("⚡ Confirmed Breaks", n_confirmed, "Neckline Triggered")
        col_m3.metric("👀 Forming (Watchlist)", n_forming, "Approaching Neckline")
        col_m4.metric("⭐ Top Risk-to-Reward", f"{max_rr:.1f}x" if max_rr > 0 else "0.0x", "Reward vs Risk")

        if hs_filtered.empty:
            st.info("ℹ️ No active 1H Head & Shoulders or Inverse H&S setups matching the selected criteria. Try adjusting the swing sensitivity order or selecting 'All Patterns'.")
        else:
            display_hs_cols = [
                "Symbol", "Pattern", "Status", "Current_Price", "Neckline_Now",
                "Target", "Stop_Loss_RS", "Move_Pct", "R_R",
                "LS_Price", "Head_Price", "RS_Price", "Pattern_Height",
                "Bars_Since_RS", "Signal_Time"
            ]
            avail_hs_cols = [c for c in display_hs_cols if c in hs_filtered.columns]
            table_hs_df = dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(
                hs_filtered[avail_hs_cols].copy(), _stage0_ref_df if not _stage0_ref_df.empty else all_df
            )
            hs_fmt = {
                "Current_Price": "₹{:.2f}",
                "Neckline_Now": "₹{:.2f}",
                "Target": "₹{:.2f}",
                "Stop_Loss_RS": "₹{:.2f}",
                "Move_Pct": "{:.2f}%",
                "R_R": "{:.2f}x",
                "LS_Price": "₹{:.2f}",
                "Head_Price": "₹{:.2f}",
                "RS_Price": "₹{:.2f}",
                "Pattern_Height": "₹{:.2f}"
            }
            table_hs_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                table_hs_df, currency="₹", fmt_dict=hs_fmt,
            )

            h_hs_tbl = min(500, max(260, 55 + len(table_hs_df) * 38))
            st.dataframe(
                table_hs_df.style.format(hs_fmt, na_rep="N/A"),
                width="stretch",
                height=h_hs_tbl,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                    "Pattern": st.column_config.TextColumn("Pattern Structure", width="medium"),
                    "Status": st.column_config.TextColumn("Breakout / Breakdown Status", width="medium"),
                    "Current_Price": st.column_config.TextColumn("LTP ₹", width="small"),
                    "Neckline_Now": st.column_config.TextColumn("Neckline ₹", help="Live projected price level of the dynamic sloped neckline.", width="small"),
                    "Target": st.column_config.TextColumn("Target ₹", help="Measured-move target: Neckline - Pattern Height (Bearish) or Neckline + Pattern Height (Bullish).", width="small"),
                    "Stop_Loss_RS": st.column_config.TextColumn("Stop Loss (RS) ₹", help="Invalidation level anchored strictly to the Right Shoulder peak.", width="small"),
                    "Move_Pct": st.column_config.TextColumn("Projected Move %", width="small"),
                    "R_R": st.column_config.TextColumn("Risk-Reward", help="Reward-to-Risk ratio: (Current Price - Target) / (Stop Loss - Current Price).", width="small"),
                }
            )

            # CSV Download
            csv_hs = table_hs_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export 1H Head & Shoulders Setups (CSV)",
                data=csv_hs,
                file_name=f"1H_Head_And_Shoulders_Setups_{base_meta.get('live_date', 'today')}.csv",
                mime="text/csv",
                width="stretch"
            )

        with st.expander("📖 1-Hour Classical Patterns: Technical Architecture & Execution Rules"):
            st.markdown(r"""
            #### 1. Bearish Head & Shoulders (Institutional Top Reversal)
            - **Left Shoulder (LS):** Buyers push price up to a local peak followed by an initial corrective trough ($T_1$).
            - **Head (H):** A stronger rally pushes price above the Left Shoulder making a new high, followed by a second pullback ($T_2$).
            - **Right Shoulder (RS):** Buyers attempt another rally but exhaust below the Head. This lower high proves institutional distribution.
            - **Dynamic Sloped Neckline:** Line connecting $T_1$ and $T_2$ projected forward:
              $$\text{Neckline}(x) = T_1 + \frac{T_2 - T_1}{T_{2\text{ idx}} - T_{1\text{ idx}}} \times (x - T_{1\text{ idx}})$$
            - **Measured Move Target:** $\text{Target} = \text{Neckline} - (H - \text{Neckline}_H)$
            - **Invalidation & Stop Loss:** Anchored strictly to the Right Shoulder high. If price closes above RS, the bearish pattern is completely invalidated.

            #### 2. Bullish Inverse Head & Shoulders (Institutional Bottom Reversal)
            - **Left Shoulder (LS):** Sellers drive price down to a trough followed by an initial relief bounce ($P_1$).
            - **Head (H):** A deeper selloff makes a new swing low, followed by a second relief bounce ($P_2$).
            - **Right Shoulder (RS):** Sellers try to push down again but fail to make a lower low, confirming supply exhaustion.
            - **Measured Move Target:** $\text{Target} = \text{Neckline} + (\text{Neckline}_H - H)$
            - **Invalidation & Stop Loss:** Anchored strictly to the Right Shoulder low.
            """)

    elif _fib_view == _fib_seg_opts[3]:
        st.markdown("##### Part IV: ⚡ 100-Day EMA Rejection & Fibonacci Confluence Scanner")
        st.caption("Algorithmic signal detection of standalone 100-day EMA trend pullbacks (EMA_ONLY) and high-conviction 100 EMA + Fibonacci retracement clusters (EMA_FIB_CONFLUENCE: 0.382 / 0.500 / 0.618). Timeframe: Daily (1D OHLCV).")

        # Controls & Filter Row
        c_ema1, c_ema2, c_ema3, c_ema4, c_ema5 = st.columns([2, 2, 2, 2, 2])
        with c_ema1:
            tier_flt = st.selectbox(
                "🎯 Signal Tier:",
                ["All Signals", "⭐ EMA + Fib Confluence Only", "📌 100 EMA Rejection Only"],
                index=0
            )
        with c_ema2:
            dir_flt = st.selectbox(
                "🧭 Direction:",
                ["All", "🟢 Bullish Rejection", "🔴 Bearish Rejection"],
                index=0
            )
        with c_ema3:
            touch_tol_pct = st.slider("EMA Touch Gap %:", 0.2, 2.0, 0.5, 0.1, help="Max distance when low/high reverses near the 100 EMA.")
        with c_ema4:
            rvol_thresh = st.slider("Min RVOL (20D):", 0.8, 2.5, 1.2, 0.1, help="Relative volume multiple confirming institutional absorption.")
        with c_ema5:
            lookback_sessions = st.selectbox(
                "⏱️ Session Recency:",
                ["Today's EOD Session (T-0)", "Last 3 Sessions (T-0 to T-2)", "Last 5 Sessions (T-0 to T-4)"],
                index=1
            )
        
        lb_bars = 1 if "Today" in lookback_sessions else (3 if "Last 3" in lookback_sessions else 5)

        with st.spinner("Scanning 100-Day EMA Rejections and Fibonacci Confluences across F&O universe..."):
            ema_results_df = _filter_by_stage0_syms(
                get_ema_fib_confluence_cached(
                    tuple(selected_symbols),
                    touch_tol=touch_tol_pct / 100.0,
                    min_rvol=rvol_thresh,
                    min_wick_body=2.0,
                    lookback_bars=lb_bars
                ),
                sym_col="Symbol",
            )
            ema_results_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
                ema_results_df, stage0_cfg["primary_regime"], direction_cols=["Direction"], allow_neutral=False,
            )
        if _stage0_dir_bias == "BULL":
            st.caption("🛡️ **Stage 0 Directional Filter (`Bullish > 30W SMA`):** Auto-hiding Bearish 100-Day EMA Rejections (showing Bullish setups only).")
        elif _stage0_dir_bias == "BEAR":
            st.caption("🛡️ **Stage 0 Directional Filter (`Bearish < 30W SMA`):** Auto-hiding Bullish 100-Day EMA Rejections (showing Bearish setups only).")

        # Apply user filters
        filtered_ema_df = ema_results_df.copy()
        if not filtered_ema_df.empty:
            if "EMA + Fib Confluence Only" in tier_flt:
                filtered_ema_df = filtered_ema_df[filtered_ema_df["Setup_Tier"] == "EMA_FIB_CONFLUENCE"]
            elif "100 EMA Rejection Only" in tier_flt:
                filtered_ema_df = filtered_ema_df[filtered_ema_df["Setup_Tier"] == "EMA_ONLY"]

            if "Bullish" in dir_flt:
                filtered_ema_df = filtered_ema_df[filtered_ema_df["Direction"] == "BULLISH"]
            elif "Bearish" in dir_flt:
                filtered_ema_df = filtered_ema_df[filtered_ema_df["Direction"] == "BEARISH"]

        # Metric KPI cards
        tot_hits = len(filtered_ema_df)
        conf_hits = int((filtered_ema_df["Setup_Tier"] == "EMA_FIB_CONFLUENCE").sum()) if not filtered_ema_df.empty else 0
        ema_hits = int((filtered_ema_df["Setup_Tier"] == "EMA_ONLY").sum()) if not filtered_ema_df.empty else 0
        bull_hits = int((filtered_ema_df["Direction"] == "BULLISH").sum()) if not filtered_ema_df.empty else 0
        bear_hits = int((filtered_ema_df["Direction"] == "BEARISH").sum()) if not filtered_ema_df.empty else 0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("⭐ High-Conviction Confluences", conf_hits, "EMA + Fib 0.382/0.500/0.618")
        k2.metric("📌 Standalone 100 EMA Rejections", ema_hits, "Wick >= 2x Body & >= 50% Range")
        k3.metric("🟢 Bullish Absorption", bull_hits, "Slope > 0 & Support Rebound")
        k4.metric("🔴 Bearish Supply", bear_hits, "Slope < 0 & Resistance Rejection")

        if filtered_ema_df.empty:
            st.info("ℹ️ No symbols currently meet the strict 100-Day EMA rejection and Fibonacci confluence criteria under the chosen parameters. Try adjusting the EMA Touch Gap % or Session Recency above.")
        else:
            disp_cols = [
                "Symbol", "Direction", "Tier_Tag", "Close", "EMA_100", "EMA_Slope", "RVOL",
                "Wick_To_Body", "Entry_Trigger", "Stop_Loss", "Matched_Fib", "Fib_Price",
                "EMA_Fib_Dist%", "Target_1", "Target_2", "Target_3", "R_R", "Bars_Ago", "Signal_Date"
            ]
            avail_cols = [c for c in disp_cols if c in filtered_ema_df.columns]
            tbl_df = dual_30w_sma_gatekeeper_engine.merge_stage0_columns_from_ref(
                filtered_ema_df[avail_cols].copy(), _stage0_ref_df if not _stage0_ref_df.empty else all_df
            )
            ema_fmt = {
                "Close": "₹{:.2f}",
                "EMA_100": "₹{:.2f}",
                "EMA_Slope": "{:+.2f}",
                "RVOL": "{:.2f}x",
                "Wick_To_Body": "{:.2f}x",
                "Entry_Trigger": "₹{:.2f}",
                "Stop_Loss": "₹{:.2f}",
                "Fib_Price": "₹{:.2f}",
                "EMA_Fib_Dist%": "{:.2f}%",
                "Target_1": "₹{:.2f}",
                "Target_2": "₹{:.2f}",
                "Target_3": "₹{:.2f}",
                "R_R": "{:.2f}x"
            }
            tbl_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                tbl_df, currency="₹", fmt_dict=ema_fmt,
            )

            h_ema_tbl = min(500, max(260, 55 + len(tbl_df) * 38))
            st.dataframe(
                tbl_df.style.format(ema_fmt, na_rep="N/A"),
                width="stretch",
                height=h_ema_tbl,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                    "Direction": st.column_config.TextColumn("Direction", width="small"),
                    "Tier_Tag": st.column_config.TextColumn("Signal Tier", width="medium"),
                    "Close": st.column_config.TextColumn("Close ₹", width="small"),
                    "EMA_100": st.column_config.TextColumn("100 EMA ₹", width="small"),
                    "RVOL": st.column_config.TextColumn("RVOL", help="20-day volume relative multiple (>=1.2x confirms institutional absorption).", width="small"),
                    "Wick_To_Body": st.column_config.TextColumn("Wick/Body", help="Rejection wick to candle body ratio (>=2.0).", width="small"),
                    "Entry_Trigger": st.column_config.TextColumn("Entry ₹", help="Next-session execution trigger: High for Bullish, Low for Bearish.", width="small"),
                    "Stop_Loss": st.column_config.TextColumn("Stop Loss ₹", help="Invalidation anchor: Low for Bullish, High for Bearish.", width="small"),
                    "Matched_Fib": st.column_config.TextColumn("Fib Level", help="Overlapping Fib retracement level (0.382, 0.500, 0.618).", width="small"),
                    "Target_2": st.column_config.TextColumn("Target 2 (1.272)", help="Primary profit target anchored to 1.272 extension.", width="small"),
                    "R_R": st.column_config.TextColumn("Risk-Reward", help="Reward-to-Risk ratio to Target 2.", width="small"),
                    "Bars_Ago": st.column_config.NumberColumn("Bars Ago", format="%d", width="small"),
                    "Signal_Date": st.column_config.TextColumn("Date", width="small")
                }
            )

            # CSV Download
            csv_ema = tbl_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export 100-Day EMA & Fib Confluence Setups (CSV)",
                data=csv_ema,
                file_name=f"100_EMA_Fib_Confluence_Setups_{base_meta.get('live_date', 'today')}.csv",
                mime="text/csv",
                width="stretch"
            )

        with st.expander("📖 100-Day EMA & Fibonacci Confluence: Technical Rules & Strategy Architecture"):
            st.markdown(r"""
            #### 1. Signal Classification Tiers
            - **EMA_ONLY:** Price pulls back to the 100-day EMA in the direction of the prevailing EMA slope, printing a qualifying rejection wick closing firmly on the trend side.
            - **EMA_FIB_CONFLUENCE:** High-conviction cluster where the 100-day EMA simultaneously overlaps a key Fibonacci retracement level ($0.382, 0.500, 0.618$) within a $1.5\%$ tolerance.

            #### 2. Rejection Candle Anatomy
            - **Wick Dominance:** Rejection wick must be $\ge 2.0\times$ the real candle body AND occupy $\ge 50\%$ of the total candle high–low range.
            - **Volume Confirmation:** Daily Relative Volume (RVOL) $\ge 1.2\times$ baseline 20-day volume average.
            - **Dual-Close Validation:**
              - Bullish: $\text{Close}_t > \max(\text{EMA}_t, \text{Fib})$ and strictly above the $0.786$ invalidation level.
              - Bearish: $\text{Close}_t < \min(\text{EMA}_t, \text{Fib})$ and strictly below the $0.786$ invalidation level.

            #### 3. Execution Levels & Risk Management
            - **Entry Trigger:** Break of signal candle High (Bullish) or Low (Bearish) on next session.
            - **Stop Loss:** Anchored strictly to the signal candle Low (Bullish) or High (Bearish).
            - **Target 1:** Previous swing high/low ($1.0$).
            - **Target 2:** $1.272$ Fibonacci extension.
            - **Target 3:** $1.618$ Fibonacci extension.
            """)

    elif _fib_view == _fib_seg_opts[4]:
        st.markdown("##### Full Universe Advanced Fibonacci Monitor")
        sym_search = st.text_input("🔍 Search Symbol in Fibonacci Screener", "").strip().upper()
        display_fib_df = all_df
        if sym_search:
            display_fib_df = display_fib_df[display_fib_df["Symbol"].str.contains(sym_search)]

        display_fib_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(display_fib_df, currency="₹")
        h_fib_mon = min(520, max(280, 55 + len(display_fib_df) * 36))
        st.dataframe(display_fib_df, width="stretch", height=h_fib_mon)

        csv_fib = display_fib_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Fibonacci Screener V2.0 Data (CSV)",
            data=csv_fib,
            file_name=f"Fibonacci_Screener_V2_{base_meta.get('live_date', 'today')}.csv",
            mime="text/csv",
            width="stretch"
        )

    # Documentation & Formula Guide
    with st.expander("📖 Developer Documentation: Advanced Fibonacci & Target Specifications Guide"):
        st.markdown(r"""
        ### Part I: Advanced Fibonacci & Target Enhancements
        1. **Fibonacci Cluster (MTF Confluence) Filter:**
           - Detects institutional support/resistance where 1-Hour Macro and 15-Minute Micro Fibonacci levels align within `±0.5%`.
           - `ABS(1H_Fib_Value - 15m_Fib_Value) <= CONFLUENCE_TOLERANCE_PCT`.
        2. **Fibonacci Extension Breakouts & Breakdowns (1.272 & 1.618):**
           - Projects 1st (1.272) and 2nd (1.618) profit-booking targets for both bullish breakouts beyond 1.0 (Swing High / Blue Sky) and bearish breakdowns below 0.0 (Swing Low) with volume confirmation.
           - Upside Breakout Targets: `Ext 1 = Swing_Low + (Range × 1.272)`, `Ext 2 = Swing_Low + (Range × 1.618)`.
           - Downside Breakdown Targets: `Ext 1 = Swing_High - (Range × 1.272)`, `Ext 2 = Swing_High - (Range × 1.618)`.
        3. **Volume Profile + Golden Pocket Confluence:**
           - Flags 0.618 Golden Pocket alignment with Volume Profile Point of Control (POC) or Top 3 High Volume Nodes (HVNs) within `±0.5%`.
        4. **Fibonacci Rejection (Wick) Scanner:**
           - 15-minute candlestick anatomy checking for institutional buying/selling pressure at 0.500 or 0.618 with lower/upper wick $\ge 60\%$ of total range.

        ### Part II: High Beta F&O Confluence Filters
        5. **The 'Golden Pivot' Confluence:** 1H Fib 0.618/0.500 within `±0.5%` of Daily Pivot S1/S2 AND within `±0.5%` of VAL/POC.
        6. **High Beta Camarilla Reversal Trap:** Camarilla L3 overlaps with 1H Fib 0.618; 15m candle breaches L3 then closes back inside Money Zone.
        7. **Institutional Premium/Discount Oscillator:** Measures distance from POC $> 2 \times ATR_{14}$ combined with S3/R3 and Fib -0.618 / 1.618 extensions.
        8. **The Macro Anchor (Monthly Value + Weekly Fib):** 3-15 day swing hold when Weekly Fib aligns with MPOC and Monthly Pivots with Daily candlestick confirmation.
        9. **Weekly CPR Squeeze & Fib Expansion:** Volatility compression (Weekly CPR $< 0.5\%$) projecting targets +1.272 / +1.618 or -0.272 / -0.618.
        10. **Inside Week + Golden Pocket Compression:** Inside Week compression with Close within $\pm 1\%$ of Fib 0.618 and Weekly POC in the bottom 30% (Accumulation) or top 30% (Distribution).
        """)


# =====================================================================
# TAB SWING: HIGH-CONVICTION SWING TRADE OPTIMIZATIONS (DEVELOPER SPEC)
# =====================================================================
with tab_swing:
    st.markdown("#### 🚀 High-Conviction Swing Trade Optimizations")
    st.caption("Module: `Swing_Optimization_Filters` | Multidimensional Confluence: Derivatives 2D OI Buildup (≥5%), 14-Day Relative Strength vs Nifty Total Market, and Volatility Compression (Coiled Spring: NR7 + BB Squeeze).")

    # Swing KPI Row (Responsive Bento Grid)
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "⭐ High-Conviction Swings", "value": stats.get("swing_high_conviction_count", 0), "color": "#FFD54F"},
            {"label": "⚡ Coiled Springs (NR7/BB)", "value": stats.get("coiled_spring_count", 0), "color": "#00E5FF"},
            {"label": "🚀 RS Outperforming (Alpha > 0)", "value": stats.get("rs_outperforming_count", 0), "color": "#00E676"},
            {"label": "📈 2D Long Buildup (OI ≥ 5%)", "value": stats.get("long_buildup_2d_count", 0), "color": "#AB47BC"},
        ],
        desktop_cols=4,
        mobile_cols=2,
    )

    # Sub-views inside Swing Tab (Responsive Segmented Pills replacing deep nested tabs)
    _sw_seg_opts = [
        "⭐ High-Conviction Swing Candidates",
        "💥 BB/KC Squeeze & Momentum",
        "📦 Darvas Box Breakouts",
        "📉 Stage 3: 52W High ➔ 50 EMA Short",
        "⚡ Volatility Compression: Coiled Spring (NR7 + BB Squeeze)",
        "🏛️ Sector RS vs Nifty 750 (Mansfield & Rotation)",
        "📋 Full Universe Swing Optimization Monitor"
    ]
    _sw_view = st.segmented_control(
        "Swing Module View",
        options=_sw_seg_opts,
        default=_sw_seg_opts[0],
        required=True,
        key="swing_sub_seg",
        label_visibility="collapsed",
    ) or _sw_seg_opts[0]

    if _sw_view == _sw_seg_opts[0]:
        st.markdown("##### ⭐ High-Conviction Swing Trade Candidates (Multi-Dimensional Alignment)")
        st.caption("Requires Coiled Spring compression directly at a Fibonacci or Money Zone structural level, validated by Relative Strength vs Nifty Total Market and Derivatives Open Interest buildup.")
        
        high_conv_df = all_df[all_df["Is_Swing_Setup"] == True].copy() if not all_df.empty else pd.DataFrame()
        high_conv_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
            high_conv_df, stage0_cfg["primary_regime"], direction_cols=["Swing_Setup_Tag", "OI_Buildup_2D", "Master_Direction"],
        )
        if not high_conv_df.empty:
            sc_cols = [
                "Symbol", "LTP", "Chg%", "Swing_Setup_Tag", "RS_Alpha%", "Ret_Stock_14D%", "Ret_Index_14D%",
                "RS_Status", "OI_2D_Change%", "OI_Buildup_2D", "Coiled_Spring_Tag", "Swing_Confluence_Reasons"
            ]
            available_sc_cols = [c for c in sc_cols if c in high_conv_df.columns]
            sw_view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
            if sw_view_mode == "📱 Signal Cards":
                ui_theme.render_signal_cards_grid(high_conv_df, max_cards=25, selected_sym=st.session_state.get("selected_ticker"))
            else:
                disp_sc_cols = (
                    ui_theme.get_compact_table_columns("swing", available_sc_cols)
                    if sw_view_mode == "📋 Compact (6 Cols)"
                    else available_sc_cols
                )
                sc_view_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    high_conv_df[disp_sc_cols], source_df=high_conv_df, currency="₹",
                )
                h_sc = min(460, max(260, 55 + len(sc_view_df) * 36))
                st.dataframe(sc_view_df, width="stretch", height=h_sc)
        else:
            st.info("ℹ️ No stocks currently meet the strict High-Conviction Swing multi-dimensional criteria simultaneously. Check the 'Full Universe Swing Monitor' tab below to view all symbol rankings.")

    elif _sw_view == _sw_seg_opts[1]:
        st.markdown("##### 💥 Bollinger Band / Keltner Channel Squeeze & Momentum Oscillator (LazyBear + TTM)")
        st.caption(
            "Tracks BB (SMA 20 ± 2.0σ) compressed inside KC (EMA 20 ± 1.5×ATR20) with 20-period Donchian/SMA Linear Regression "
            "Momentum across 15m / 1H / Daily, discrete transition alerts, Head-Fake rejection, and Structural Confluence Boost (Fib 0.618 / Weekly CPR / PD VAH-VAL-POC)."
        )

        if not all_df.empty and "BB_KC_State_D" in all_df.columns:
            sq_on_cnt = int((all_df["BB_KC_Dot_D"] == "BLACK").sum())
            sq_fire_cnt = int(all_df["BB_KC_Fire_Any"].sum()) if "BB_KC_Fire_Any" in all_df.columns else 0
            sq_conf_cnt = int(all_df["BB_KC_Confluence_Boost"].sum()) if "BB_KC_Confluence_Boost" in all_df.columns else 0
            sq_warn_cnt = int(all_df["BB_KC_Exit_Warn_D"].sum()) if "BB_KC_Exit_Warn_D" in all_df.columns else 0

            bk1, bk2, bk3, bk4 = st.columns(4)
            bk1.metric("⚫ Squeeze ON (Daily)", sq_on_cnt)
            bk2.metric("🔥 Fire Triggers (15m/1H/D)", sq_fire_cnt)
            bk3.metric("🚀 Confluence Boosted", sq_conf_cnt)
            bk4.metric("⚠️ Exit Decel Warnings", sq_warn_cnt)

            bbkc_view_filter = st.radio(
                "Filter BB/KC Squeeze & Momentum Universe",
                options=[
                    "All Universe",
                    "🔥 Release Fire Only (LONG/SHORT_FIRE)",
                    "⚫ Coiled Squeeze ON Only (BULL/BEAR_WATCH)",
                    "🚀 Structural Confluence Boost Only",
                    "⚠️ Momentum Decel Exit Warnings",
                ],
                horizontal=True,
                key="bbkc_view_filter_radio",
            )

            bbkc_df = all_df.copy()
            if bbkc_view_filter.startswith("🔥"):
                bbkc_df = bbkc_df[bbkc_df["BB_KC_Fire_Any"] == True]
            elif bbkc_view_filter.startswith("⚫"):
                bbkc_df = bbkc_df[bbkc_df["BB_KC_Dot_D"] == "BLACK"]
            elif bbkc_view_filter.startswith("🚀"):
                bbkc_df = bbkc_df[bbkc_df["BB_KC_Confluence_Boost"] == True]
            elif bbkc_view_filter.startswith("⚠️"):
                bbkc_df = bbkc_df[bbkc_df["BB_KC_Exit_Warn_D"] == True]
            bbkc_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
                bbkc_df, stage0_cfg["primary_regime"], direction_cols=["BB_KC_Alert_D", "BB_KC_State_D"],
            )

            if not bbkc_df.empty:
                bbkc_df = bbkc_df.sort_values(
                    by=["BB_KC_Fire_Any", "BB_KC_Confluence_Boost", "BB_KC_Squeeze_Bars_D"],
                    ascending=[False, False, False],
                ).reset_index(drop=True)
                bbkc_cols = [
                    "Symbol", "LTP", "Chg%", "BB_KC_State_Summary",
                    "BB_KC_Dot_D", "BB_KC_Squeeze_Bars_D", "BB_KC_State_D",
                    "BB_KC_Mom_D", "BB_KC_Mom_Color_D", "BB_KC_Alert_D",
                    "BB_KC_Exit_Warn_D", "BB_KC_SL_D",
                    "BB_KC_State_1H", "BB_KC_Alert_1H",
                    "BB_KC_State_15m", "BB_KC_Alert_15m",
                    "BB_KC_Confluence_Boost", "BB_KC_Confluence_Anchors",
                ]
                avail_bbkc_cols = [c for c in bbkc_cols if c in bbkc_df.columns]
                bbkc_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    bbkc_df[avail_bbkc_cols], source_df=all_df, currency="₹",
                )
                h_bbkc = min(520, max(260, 55 + len(bbkc_view) * 35))
                st.dataframe(bbkc_view, width="stretch", height=h_bbkc, hide_index=True)

                csv_bbkc = bbkc_df[avail_bbkc_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export BB/KC Squeeze & Momentum CSV",
                    data=csv_bbkc,
                    file_name=f"bb_kc_squeeze_momentum_{datetime.date.today()}.csv",
                    mime="text/csv",
                )
            else:
                st.info("ℹ️ No symbols match the selected BB/KC filter right now.")

            _exp_bbkc_bt = st.expander("🧪 Zero Look-Ahead BB/KC Squeeze Strategy Backtest (`t+1 Open` Execution)", expanded=False, on_change="rerun")
            with _exp_bbkc_bt:
                if getattr(_exp_bbkc_bt, "open", True):
                    bt_col1, bt_col2 = st.columns([2, 1])
                    with bt_col1:
                        bt_sym = st.selectbox(
                            "Select Symbol for 1Y Daily Zero Look-Ahead Backtest",
                            options=all_df["Symbol"].tolist(),
                            index=0,
                            key="bbkc_bt_symbol_select",
                        )
                    with bt_col2:
                        st.caption("Uses 1Y Daily OHLCV (lazy Parquet / cache); signal evaluated at `t` Close, fills strictly at `t+1 Open`.")
                    df_bt_daily = st.session_state.get("daily_cache_v2", {}).get(bt_sym)
                    if df_bt_daily is None or df_bt_daily.empty:
                        df_bt_daily = parquet_store_engine.load_ticker_history_lazy(bt_sym, engine="polars")
                    if df_bt_daily is not None and not df_bt_daily.empty:
                        bt_res = bb_kc_squeeze_momentum_engine.backtest_bb_kc_squeeze_zero_lookahead(
                            df_bt_daily,
                            min_squeeze_bars=bb_kc_min_bars,
                            require_kc_close=bb_kc_require_kc,
                        )
                        m_bt = bt_res["metrics"]
                        bm1, bm2, bm3, bm4 = st.columns(4)
                        bm1.metric("Total Trades", m_bt["total_trades"])
                        bm2.metric("Win Rate", f"{m_bt['win_rate_pct']}%")
                        bm3.metric("Total Return", f"{m_bt['total_return_pct']}%")
                        bm4.metric("Max Drawdown", f"{m_bt['max_drawdown_pct']}%")
                        if not bt_res["trades_df"].empty:
                            st.dataframe(bt_res["trades_df"], key="bbkc_bt_trades_grid", width="stretch", height=240, hide_index=True)
                        else:
                            st.info(f"No historical squeeze releases detected on `{bt_sym}` with Min Squeeze Bars = {bb_kc_min_bars}.")
                    else:
                        st.info("Daily OHLCV cache unavailable for this symbol.")
        else:
            st.warning("BB/KC Squeeze & Momentum columns are not yet populated. Click Refresh Data.")

    elif _sw_view == _sw_seg_opts[2]:
        st.markdown("##### 📦 Darvas Box Breakout & Consolidation Scanner (Zero Look-Ahead)")
        st.caption(
            f"Sequential state machine (`SEEK_TOP` ➔ `SEEK_BOT` ➔ `LOCKED`, `confirm_bars={darvas_confirm_bars}`, "
            f"`Volume ≥ {darvas_vol_mult:.1f}×SMA20`, Tightness ceiling `≤ {darvas_max_box_pct:.1f}%` Daily / `≤ 2.5%` 1H) "
            "with Section 4 Confluence Matrix (BB/KC First Fire, 52W High, Money Zone VAH, Fib 1.272/1.618, Sector Rotation)."
        )

        if not all_df.empty and "Darvas_State_D" in all_df.columns:
            db_brk_cnt = int((all_df["Darvas_Any_Breakout"] == True).sum())
            db_bdn_cnt = int((all_df["Darvas_Any_Breakdown"] == True).sum())
            db_coil_cnt = int((all_df["Darvas_Any_Coiling"] == True).sum())
            db_retest_cnt = int((all_df.get("Darvas_Any_Retest", False) == True).sum())
            db_trap_cnt = int((all_df.get("Darvas_Any_Trap", False) == True).sum())
            db_stack_cnt = int(all_df.get("Darvas_Stack_State_D", pd.Series("NONE", index=all_df.index)).isin(["STACKED_UP", "STACKED_DOWN"]).sum())
            db_conf_cnt = int(((all_df["Darvas_Confluence_Count"] > 0) | (all_df.get("Darvas_Sector_Aligned", False) == True)).sum())

            dc1, dc2, dc3, dc4, dc5, dc6 = st.columns(6)
            dc1.metric("🚀 Volume Breakouts", db_brk_cnt)
            dc2.metric("🔻 Volume Breakdowns", db_bdn_cnt)
            dc3.metric("🌀 Coiling (≤1.5%)", db_coil_cnt)
            dc4.metric("🔁 Retest Holds", db_retest_cnt)
            dc5.metric("⚡ Darvas Traps", db_trap_cnt)
            dc6.metric("🪜 Stacked / ⭐ Conf", f"{db_stack_cnt} / {db_conf_cnt}")

            darvas_view_filter = st.radio(
                "Filter Darvas Box Universe",
                options=[
                    "All Universe",
                    "🚀 BREAKOUT (D/1H/15m)",
                    "🔻 BREAKDOWN (D/1H/15m)",
                    "🌀 COILING_NEAR_TOP (≤1.5%)",
                    "🔁 RETEST_HOLD (Long/Short)",
                    "⚡ DARVAS_TRAP (Long/Short)",
                    "🪜 STACKED Staircase Only",
                    "🎯 Tight Daily Box Only",
                    "⭐ Multi-Module Confluence Only",
                ],
                horizontal=True,
                key="darvas_view_filter_radio",
            )

            db_df = all_df.copy()
            if darvas_view_filter.startswith("🚀"):
                db_df = db_df[db_df["Darvas_Any_Breakout"] == True]
            elif darvas_view_filter.startswith("🔻"):
                db_df = db_df[db_df["Darvas_Any_Breakdown"] == True]
            elif darvas_view_filter.startswith("🌀"):
                db_df = db_df[db_df["Darvas_Any_Coiling"] == True]
            elif darvas_view_filter.startswith("🔁"):
                db_df = db_df[db_df.get("Darvas_Any_Retest", False) == True]
            elif darvas_view_filter.startswith("⚡"):
                db_df = db_df[db_df.get("Darvas_Any_Trap", False) == True]
            elif darvas_view_filter.startswith("🪜"):
                db_df = db_df[db_df.get("Darvas_Stack_State_D", "NONE").isin(["STACKED_UP", "STACKED_DOWN"])]
            elif darvas_view_filter.startswith("🎯"):
                db_df = db_df[db_df["Darvas_Tight_OK_D"] == True]
            elif darvas_view_filter.startswith("⭐"):
                db_df = db_df[(db_df["Darvas_Confluence_Count"] > 0) | (db_df.get("Darvas_Sector_Aligned", False) == True)]
            if darvas_view_filter != "All Universe":
                db_df = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
                    db_df, stage0_cfg["primary_regime"],
                    direction_cols=["Darvas_State_D", "Darvas_Upgrade_Signal_D", "Darvas_Stack_State_D"],
                )

            if not db_df.empty:
                sort_db_cols = [
                    c for c in [
                        "Master_Confluence_Score", "Darvas_Any_Retest", "Darvas_Any_Trap",
                        "Darvas_Any_Breakout", "Darvas_Any_Breakdown", "Darvas_Confluence_Count", "Darvas_Any_Coiling",
                    ] if c in db_df.columns
                ]
                db_df = db_df.sort_values(by=sort_db_cols, ascending=[False] * len(sort_db_cols)).reset_index(drop=True)
                darvas_cols = [
                    "Symbol", "LTP", "Chg%", "Master_Confluence_Score", "Darvas_State_Summary",
                    "Darvas_Stack_State_D", "Darvas_Upgrade_Signal_D",
                    "Darvas_Top_D", "Darvas_Bottom_D", "Darvas_State_D",
                    "Darvas_Height%_D", "Darvas_Dist_Top%_D", "Darvas_Tight_OK_D",
                    "Darvas_Trap_SL_D", "Darvas_Trap_Target_D",
                    "Darvas_SL_D", "Darvas_T1_D", "Darvas_T2_D", "Darvas_Vol_Ratio_D",
                    "Darvas_Top_1H", "Darvas_Bottom_1H", "Darvas_State_1H",
                    "Darvas_Stack_State_1H", "Darvas_Upgrade_Signal_1H",
                    "Darvas_State_15m", "Darvas_Upgrade_Signal_15m",
                    "Darvas_Confluence_Tags", "Darvas_Sector_Aligned",
                ]
                avail_db_cols = [c for c in darvas_cols if c in db_df.columns]
                db_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    db_df[avail_db_cols], source_df=all_df, currency="₹",
                )
                h_db = min(520, max(260, 55 + len(db_view) * 35))
                st.dataframe(db_view, width="stretch", height=h_db, hide_index=True)

                csv_db = db_df[avail_db_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export Darvas Box CSV",
                    data=csv_db,
                    file_name=f"darvas_box_screener_{datetime.date.today()}.csv",
                    mime="text/csv",
                )
            else:
                st.info("ℹ️ No symbols match the selected Darvas Box filter right now.")

            _exp_darvas_bt = st.expander("🧪 Zero Look-Ahead Darvas Box Backtest (`t+1 Open` Execution)", expanded=False, on_change="rerun")
            with _exp_darvas_bt:
                if getattr(_exp_darvas_bt, "open", True):
                    dbt_c1, dbt_c2 = st.columns([2, 1])
                    with dbt_c1:
                        dbt_sym = st.selectbox(
                            "Select Symbol for 1Y Daily Darvas Backtest",
                            options=all_df["Symbol"].tolist(),
                            index=0,
                            key="darvas_bt_symbol_select",
                        )
                    with dbt_c2:
                        st.caption("Triggers on `t` Close (`BREAKOUT`/`BREAKDOWN`), enters strictly at `t+1 Open`.")
                    df_dbt_daily = st.session_state.get("daily_cache_v2", {}).get(dbt_sym)
                    if df_dbt_daily is None or df_dbt_daily.empty:
                        df_dbt_daily = parquet_store_engine.load_ticker_history_lazy(dbt_sym, engine="polars")
                    if df_dbt_daily is not None and not df_dbt_daily.empty:
                        dbt_res = darvas_box_engine.backtest_darvas_box_zero_lookahead(
                            df_dbt_daily,
                            confirm_bars=darvas_confirm_bars,
                            vol_mult=darvas_vol_mult,
                            max_box_height_pct=darvas_max_box_pct,
                        )
                        m_dbt = dbt_res["metrics"]
                        dm1, dm2, dm3, dm4 = st.columns(4)
                        dm1.metric("Total Trades", m_dbt["total_trades"])
                        dm2.metric("Win Rate", f"{m_dbt['win_rate_pct']}%")
                        dm3.metric("Total Return", f"{m_dbt['total_return_pct']}%")
                        dm4.metric("Max Drawdown", f"{m_dbt['max_drawdown_pct']}%")
                        if not dbt_res["trades_df"].empty:
                            st.dataframe(dbt_res["trades_df"], key="darvas_bt_trades_grid", width="stretch", height=240, hide_index=True)
                        else:
                            st.info(f"No historical Darvas triggers detected on `{dbt_sym}` with current parameters.")
                    else:
                        st.info("Daily OHLCV cache unavailable for this symbol.")
        else:
            st.warning("Darvas Box columns are not yet populated. Click Refresh Data.")

    elif _sw_view == _sw_seg_opts[3]:
        st.markdown("##### 📉 Stage 3 Distribution: 52-Week High ➔ 50 EMA Breakdown Short & Comparative Backtest")
        st.caption(
            "Filters recent 52W Highs (15–45d) with ≥15/20 prior closes above 50 EMA, bottom-30% breakdown close, "
            "and ≥1.5×SMA20 volume. Mode A skips steeply rising 50 EMA (>2.5%) & >5% gap drops; Mode B ('Kiss of Death') "
            "captures 1–5 bar failed retests even when Mode A paused."
        )

        # Configurable Section 3 Parameters
        s3_p1, s3_p2, s3_p3, s3_p4, s3_p5, s3_p6 = st.columns(6)
        with s3_p1:
            s3_rec_min = int(st.number_input("Recency Min (d)", min_value=5, max_value=40, value=15, step=1, key="s3_rec_min"))
        with s3_p2:
            s3_rec_max = int(st.number_input("Recency Max (d)", min_value=15, max_value=90, value=45, step=1, key="s3_rec_max"))
        with s3_p3:
            s3_above50 = int(st.number_input("Min >50EMA (of 20)", min_value=10, max_value=20, value=15, step=1, key="s3_above50"))
        with s3_p4:
            s3_close_pos = float(st.number_input("Max Close Pos", min_value=0.10, max_value=0.50, value=0.30, step=0.05, key="s3_close_pos"))
        with s3_p5:
            s3_vol_mult = float(st.number_input("Min Vol Mult", min_value=1.0, max_value=4.0, value=1.5, step=0.1, key="s3_vol_mult"))
        with s3_p6:
            s3_slope_pct = float(st.number_input("Max 10d Slope %", min_value=0.5, max_value=8.0, value=2.5, step=0.5, key="s3_slope_pct"))

        s3_c1, s3_c2, s3_c3 = st.columns([1.4, 1.4, 1.2])
        with s3_c1:
            s3_t1_label = st.selectbox(
                "T1 Short Target Rule",
                options=["Auto (EMA_100 if >=1.5R else 2R)", "EMA_100 (2R if above Entry)", "Strict 2R"],
                index=0,
                key="s3_t1_rule",
                help="Recommended Auto uses EMA_100 institutional magnet when it delivers >=1.5R, else 2R."
            )
            s3_t1_mode = "auto" if s3_t1_label.startswith("Auto") else ("ema100" if s3_t1_label.startswith("EMA_100") else "2r")
        with s3_c2:
            s3_view_mode = st.radio(
                "Filter Stage 3 Universe",
                options=["Active Mode A / Mode B", "All Candidates (incl. Wait-Retest)", "Sector Aligned (<40% Breadth) Only", "Full Universe"],
                horizontal=False,
                key="s3_view_radio",
            )
        with s3_c3:
            s3_max_hold = int(st.number_input("Time Stop (Days)", min_value=5, max_value=40, value=20, step=1, key="s3_max_hold"))

        # Recompute live snapshots across daily cache using chosen Section 3 parameters
        daily_cache_s3 = st.session_state.get("daily_cache_v2", {})
        if _stage0_dir_bias == "BULL" and not stage0_cfg["bypass_early_dist"]:
            st.info(
                "🛡️ **Hidden under Stage 0 (`Bullish > 30W SMA`):** Stage 3 (52W High ➔ 50 EMA Breakdown) is a Short scanner. "
                "Switch Primary Regime to `Bearish < 30W SMA` / `Both`, or enable `Bypass 30W for Stage 3 Early-Dist Shorts` in the sidebar to view Stage 3 Short candidates."
            )
        elif not all_df.empty and daily_cache_s3:
            live_s3_rows = []
            for _, row_s3 in all_df.iterrows():
                sym_s3 = str(row_s3.get("Symbol", "")).strip()
                df_d_s3 = daily_cache_s3.get(sym_s3)
                snap_s3 = stage3_52w_high_50ema_short_engine.evaluate_stage3_snapshot(
                    df_d_s3,
                    recency_min=s3_rec_min,
                    recency_max=s3_rec_max,
                    min_above_50_days=s3_above50,
                    max_close_pos=s3_close_pos,
                    vol_mult=s3_vol_mult,
                    max_ema50_slope_pct=s3_slope_pct / 100.0,
                    t1_mode=s3_t1_mode,
                )
                live_s3_rows.append({
                    "Symbol": sym_s3,
                    "LTP": row_s3.get("LTP"),
                    "Chg%": row_s3.get("Chg%"),
                    "Parent_Sector": row_s3.get("Parent_Sector", "N/A"),
                    "Sector_Quadrant": row_s3.get("Sector_Quadrant", "N/A"),
                    "Sector_Breadth%": row_s3.get("Sector_Breadth%", np.nan),
                    "Darvas_Any_Breakdown": row_s3.get("Darvas_Any_Breakdown", False),
                    "Darvas_State_D": row_s3.get("Darvas_State_D", "NONE"),
                    "BB_KC_Alert_D": row_s3.get("BB_KC_Alert_D", "NONE"),
                    "BB_KC_Dot_D": row_s3.get("BB_KC_Dot_D", "GREY"),
                    "BB_KC_Mom_Color_D": row_s3.get("BB_KC_Mom_Color_D", "NEUTRAL"),
                    "Stage3_Active": snap_s3["stage3_active"],
                    "Stage3_Mode_A": snap_s3["stage3_mode_a"],
                    "Stage3_Mode_B": snap_s3["stage3_mode_b"],
                    "Stage3_Wait_Retest": snap_s3["stage3_wait_retest"],
                    "Stage3_Mode": snap_s3["stage3_mode"],
                    "Stage3_Skip_Reason": snap_s3["stage3_skip_reason"],
                    "Stage3_Entry": snap_s3["stage3_entry"],
                    "Stage3_SL": snap_s3["stage3_sl"],
                    "Stage3_T1": snap_s3["stage3_t1"],
                    "Stage3_T2": snap_s3["stage3_t2"],
                    "Stage3_EMA50": snap_s3["stage3_ema50"],
                    "Stage3_EMA100": snap_s3["stage3_ema100"],
                    "Stage3_EMA200": snap_s3["stage3_ema200"],
                    "Stage3_Days_Since_52W": snap_s3["stage3_days_since_52w"],
                    "Stage3_Above50_Count": snap_s3["stage3_above50_count"],
                    "Stage3_Close_Pos": snap_s3["stage3_close_pos"],
                    "Stage3_Vol_Ratio": snap_s3["stage3_vol_ratio"],
                    "Stage3_EMA50_Slope%": snap_s3["stage3_ema50_slope_pct"],
                    "Stage3_Day_Drop%": snap_s3["stage3_day_drop_pct"],
                })
            s3_df = stage3_52w_high_50ema_short_engine.annotate_stage3_confluence_and_risk(
                pd.DataFrame(live_s3_rows),
                ban_list=nse_ban_set,
                lot_sizes=nse_lot_map,
                trading_days_to_expiry=trading_days_exp,
                max_risk_inr=risk_max_inr,
                rollover_days=max(8, int(risk_rollover_days)),
            )

            s3_k1, s3_k2, s3_k3, s3_k4 = st.columns(4)
            s3_k1.metric("📉 Mode A (Immediate Short)", int(s3_df["Stage3_Mode_A"].sum()))
            s3_k2.metric("🎯 Mode B (Kiss of Death Retest)", int(s3_df["Stage3_Mode_B"].sum()))
            s3_k3.metric("⏳ Guardrail Wait-Retest", int(s3_df["Stage3_Wait_Retest"].sum()))
            s3_k4.metric("⭐ Sector (<40%) / Conf Aligned", int((s3_df["Stage3_Confluence_Bonus"] > 0).sum()))

            view_s3 = s3_df.copy()
            if s3_view_mode == "Active Mode A / Mode B":
                view_s3 = view_s3[view_s3["Stage3_Active"] == True]
            elif s3_view_mode == "All Candidates (incl. Wait-Retest)":
                view_s3 = view_s3[(view_s3["Stage3_Active"] == True) | (view_s3["Stage3_Wait_Retest"] == True)]
            elif s3_view_mode == "Sector Aligned (<40% Breadth) Only":
                view_s3 = view_s3[(view_s3["Stage3_Active"] == True) & (view_s3["Stage3_Sector_Aligned"] == True)]

            if not view_s3.empty:
                view_s3 = view_s3.sort_values(
                    by=["Stage3_Active", "Stage3_Sector_Aligned", "Stage3_Confluence_Bonus", "Stage3_Vol_Ratio"],
                    ascending=[False, False, False, False],
                ).reset_index(drop=True)
                s3_cols = [
                    "Symbol", "LTP", "Chg%", "Stage3_Mode", "Stage3_Skip_Reason",
                    "Stage3_Entry", "Stage3_SL", "Stage3_T1", "Stage3_T2",
                    "Stage3_EMA50", "Stage3_Days_Since_52W", "Stage3_Above50_Count",
                    "Stage3_Close_Pos", "Stage3_Vol_Ratio", "Stage3_EMA50_Slope%", "Stage3_Day_Drop%",
                    "Sector_Quadrant", "Sector_Breadth%", "Stage3_Confluence_Tags",
                    "Stage3_Recommended_Lots", "Stage3_Contract_Series", "Stage3_Sizing_Status", "Stage3_Is_In_Ban",
                ]
                avail_s3_cols = [c for c in s3_cols if c in view_s3.columns]
                s3_display_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    view_s3[avail_s3_cols], source_df=all_df, currency="₹",
                )
                h_s3 = min(480, max(220, 55 + len(s3_display_df) * 35))
                st.dataframe(s3_display_df, width="stretch", height=h_s3, hide_index=True)
                st.download_button(
                    "📥 Export Stage 3 50-EMA Short Candidates (CSV)",
                    data=view_s3[avail_s3_cols].to_csv(index=False).encode("utf-8"),
                    file_name=f"stage3_50ema_short_{datetime.date.today()}.csv",
                    mime="text/csv",
                    key="dl_stage3_live_csv",
                )
            else:
                st.info("ℹ️ No symbols match the current Stage 3 52W High ➔ 50 EMA Short filters right now.")
        else:
            st.info("ℹ️ Daily cache unavailable; click Refresh Data to scan Stage 3 setups.")

        _exp_stage3_bt = st.expander("🧪 5-Year Comparative Backtest: Mode A (Immediate) vs. Mode B (Retest 'Kiss of Death')", expanded=False, on_change="rerun")
        with _exp_stage3_bt:
            if getattr(_exp_stage3_bt, "open", True):
                bt_u_col1, bt_u_col2 = st.columns([2, 1])
                with bt_u_col1:
                    bt_univ_choice = st.radio(
                        "5Y Backtest Universe",
                        options=["Top 30 Liquid F&O (Fast ~5–10s)", f"Current Screener Universe ({len(selected_symbols)} symbols)"],
                        horizontal=True,
                        key="s3_bt_univ_radio",
                    )
                with bt_u_col2:
                    run_s3_bt = st.button("🚀 Run 5-Year Mode A vs Mode B Backtest", key="btn_run_s3_5y_bt", width="stretch")

                if run_s3_bt:
                    bt_syms = TOP_30_LIQUID if bt_univ_choice.startswith("Top 30") else selected_symbols
                    with st.spinner(f"Fetching/loading 5-year daily OHLCV for {len(bt_syms)} symbols and simulating Mode A vs Mode B..."):
                        d5y_map = get_stage3_5y_data_cached(tuple(bt_syms))
                        bt_s3_res = stage3_52w_high_50ema_short_engine.backtest_50ema_short_modes(
                            d5y_map,
                            recency_min=s3_rec_min,
                            recency_max=s3_rec_max,
                            min_above_50_days=s3_above50,
                            max_close_pos=s3_close_pos,
                            vol_mult=s3_vol_mult,
                            max_ema50_slope_pct=s3_slope_pct / 100.0,
                            max_hold_days=s3_max_hold,
                            t1_mode=s3_t1_mode,
                        )
                        st.session_state["stage3_5y_bt_res"] = bt_s3_res

                bt_s3_res = st.session_state.get("stage3_5y_bt_res")
                if bt_s3_res is not None:
                    st.markdown("**📊 Comparative 5-Year Backtest Results (Zero Look-Ahead, t+1 Open × 0.999 Short Slippage, Conservative SL First)**")
                    st.dataframe(bt_s3_res["comparison_df"], key="stage3_comp_bt_grid", width="stretch", hide_index=True)
                    if not bt_s3_res["all_trades"].empty:
                        st.dataframe(bt_s3_res["all_trades"], key="stage3_all_trades_grid", width="stretch", height=320, hide_index=True)
                        st.download_button(
                            "📥 Export 5-Year Mode A vs Mode B Trade Log (CSV)",
                            data=bt_s3_res["all_trades"].to_csv(index=False).encode("utf-8"),
                            file_name=f"stage3_5y_backtest_trades_{datetime.date.today()}.csv",
                            mime="text/csv",
                            key="dl_stage3_bt_csv",
                        )
                    else:
                        st.info("No historical trades triggered across the tested universe with current filter thresholds.")

    elif _sw_view == _sw_seg_opts[4]:
        st.markdown("##### ⚡ The 'Coiled Spring' Monitor: NR7 Range Contraction & 120-Day BB Squeeze")
        st.caption("Isolates symbols with extreme volatility compression ready for expansion before breakout.")
        coiled_df = all_df[all_df["Is_Coiled_Spring"] == True].copy() if not all_df.empty else pd.DataFrame()
        if not coiled_df.empty:
            coil_cols = [
                "Symbol", "LTP", "Chg%", "Coiled_Spring_Tag", "Is_NR7", "Is_BB_Squeeze",
                "BB_Width%", "BB_Width_120_Avg%", "RS_Alpha%", "OI_2D_Change%"
            ]
            available_coil_cols = [c for c in coil_cols if c in coiled_df.columns]
            coil_view = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                coiled_df[available_coil_cols], source_df=coiled_df, currency="₹",
            )
            h_coil = min(460, max(260, 55 + len(coil_view) * 36))
            st.dataframe(coil_view, width="stretch", height=h_coil)
        else:
            st.info("ℹ️ No symbols currently in NR7 or BB Squeeze compression state.")

    elif _sw_view == _sw_seg_opts[5]:
        @st.fragment(parallel=True)
        def _render_sector_rotation_map_fragment():
            st.markdown("##### 🔄 4-Quadrant Sector Rotation Engine & Internal Breadth Gatekeeper")
            st.caption(
                f"Benchmark: {rot_bench_choice}. Evaluates RS-Ratio vs. RS-Momentum centered at (100, 100), "
                "10-day Rank Delta velocity, and % F&O constituents > 20-Day EMA. Full interactive controls available on Page 4."
            )

            if not rot_summary_df.empty:
                rot_disp = rot_summary_df[[
                    c for c in [
                        "Momentum_Rank", "Sector_Name", "Sector_30W_Regime", "Sector_30W_SMA", "30W_SMA_Status",
                        "Quadrant", "Stage0_Matrix_Verdict", "RS_Ratio", "RS_Momentum",
                        "Rank_Delta", "Velocity_Trigger", "Breadth_%", "Peers_Above_VAH%", "Sector_Fib_Wall",
                        "Gatekeeper_Status", "Swing_Action"
                    ] if c in rot_summary_df.columns
                ]].copy()
                st.dataframe(
                    rot_disp.style.format({
                        "RS_Ratio": "{:.2f}",
                        "RS_Momentum": "{:.2f}",
                        "Rank_Delta": "{:+d}",
                        "Breadth_%": "{:.1f}%",
                        "Peers_Above_VAH%": "{:.1f}%",
                    }, na_rep="N/A"),
                    key="sector_rotation_summary_grid",
                    width="stretch",
                    height=min(460, 55 + len(rot_disp) * 36),
                    hide_index=True
                )

                # Compact 4-Quadrant RRG Scatter Plot (5-Day Trailing Tails)
                rot_hist_dict = rot_pipeline_res.get("history_dict", {})
                t_rat = rot_hist_dict.get("ratio", pd.DataFrame()).tail(5)
                t_mom = rot_hist_dict.get("momentum", pd.DataFrame()).tail(5)
                if not t_rat.empty and not t_mom.empty:
                    fig_sw_rrg = go.Figure()
                    fig_sw_rrg.add_vline(x=100.0, line_width=1.2, line_dash="dash", line_color="#94A3B8")
                    fig_sw_rrg.add_hline(y=100.0, line_width=1.2, line_dash="dash", line_color="#94A3B8")
                    q_c = {"Leading": "#00E676", "Improving": "#29B6F6", "Weakening": "#FFD54F", "Lagging": "#FF5252"}
                    for _, sr in rot_summary_df.iterrows():
                        sk = sr["Sector_Key"]
                        if sk in t_rat.columns and sk in t_mom.columns:
                            xs = t_rat[sk].dropna()
                            ys = t_mom[sk].loc[xs.index].dropna()
                            c_i = xs.index.intersection(ys.index)
                            if len(c_i) > 0:
                                col_hex = q_c.get(sr["Quadrant"], "#EAECEF")
                                s_lbl = sr["Sector_Name"].replace("Nifty ", "").replace(" (F&O Proxy)", "*")
                                fig_sw_rrg.add_trace(go.Scatter(
                                    x=xs.loc[c_i].values, y=ys.loc[c_i].values,
                                    mode="lines+markers", line=dict(color=col_hex, width=1.8),
                                    marker=dict(size=5, color=col_hex), showlegend=False
                                ))
                                fig_sw_rrg.add_trace(go.Scatter(
                                    x=[float(xs.loc[c_i].iloc[-1])], y=[float(ys.loc[c_i].iloc[-1])],
                                    mode="markers+text", text=[s_lbl], textposition="top center",
                                    textfont=dict(color=col_hex, size=10),
                                    marker=dict(size=10, color=col_hex), showlegend=False
                                ))
                    fig_sw_rrg.update_layout(
                        title="NSE Sector Rotation (5-Day Trailing Tails) | (100, 100) Crosshairs",
                        xaxis_title="RS-Ratio (Relative Trend)",
                        yaxis_title="RS-Momentum (Relative Velocity)",
                        template="plotly_dark",
                        height=440,
                        margin=dict(l=30, r=20, t=45, b=30)
                    )
                    st.plotly_chart(fig_sw_rrg, key="sector_rrg_map_chart", width="stretch")

        _render_sector_rotation_map_fragment()

        @st.fragment(parallel=True)
        def _render_weinstein_market_pulse_fragment(chart_key: str = "sv2_weinstein_market_pulse_chart"):
            st.markdown("##### 📡 Weinstein F&O Advance-Decline & Market Pulse (250-Day)")
            st.caption(
                "3-Row Synchronized Market Pulse: Nifty 50 + 30W SMA | Cumulative NSE F&O A/D Line "
                "(Amber = Bearish Divergence) | 200-Day Weinstein Momentum Index (0.0 Regime Threshold)."
            )
            if _ad_df_v2 is None or _ad_df_v2.empty:
                st.info("ℹ️ F&O A/D Breadth parquet is building or awaiting local F&O daily history.")
                return
            _mb_v2 = base_meta.get("market_breadth") or _ad_sum_v2
            _m1, _m2, _m3, _m4 = st.columns(4)
            _m1.metric(
                "Weinstein 200D Mom Index",
                f"{float(_ad_sum_v2.get('weinstein_mom_idx', 0.0)):+.1f}",
                _ad_sum_v2.get("mom_zero_cross", "NONE"),
            )
            _m2.metric("Weight of Evidence", _mb_v2.get("woe_label", _ad_sum_v2.get("ad_regime", "Healthy Bull")))
            _m3.metric(
                "F&O Net NH-NL",
                f"{int(_ad_sum_v2.get('net_nh_nl', 0)):+d}",
                f"{int(_ad_sum_v2.get('new_highs', 0))} NH / {int(_ad_sum_v2.get('new_lows', 0))} NL",
            )
            _m4.metric(
                "Nifty Structure",
                _mb_v2.get("nifty_structure_label", "Neutral"),
                "A/D Div ACTIVE ⚠️" if _ad_sum_v2.get("bearish_ad_divergence") else "No Divergence",
            )
            _nifty_pulse_ohlc = get_nifty50_pulse_ohlc_cached()
            fig_pulse = weinstein_ad_breadth_engine.build_market_pulse_3row_figure(
                _ad_df_v2,
                nifty_ohlc=_nifty_pulse_ohlc,
                lookback_days=250,
            )
            st.plotly_chart(
                fig_pulse,
                key=chart_key,
                width="stretch",
                config=ui_theme.get_mobile_chart_config(
                    compact=bool(st.session_state.get("sv2_mobile_preset", False))
                ),
            )

        st.markdown("---")
        _render_weinstein_market_pulse_fragment(chart_key="sv2_weinstein_market_pulse_chart")

        st.markdown("---")
        st.markdown("##### 🏛️ Sector Relative Strength vs. Nifty 750 (Institutional Capital Rotation)")
        st.caption("Benchmark: Nifty Total Market Index (750 stocks). Shows Mansfield RS and 50-day Signal MA status across all 13 NSE Sectoral Indices. Trade long setups whose parent sectors display positive RS tailwinds! Full interactive charts available on Page 4 in the sidebar.")
        
        sector_tbl = get_sector_rs_ranking_cached()
        if not sector_tbl.empty:
            s_top = sector_tbl.iloc[0]["sector"]
            s_top_score = sector_tbl.iloc[0]["composite_rs_score"]
            s_out_cnt = int((sector_tbl["mansfield_rs"] > 0).sum())
            
            c_s1, c_s2, c_s3 = st.columns(3)
            c_s1.metric("🥇 Leading Sector", s_top, f"+{s_top_score:.2f} Composite")
            c_s2.metric("🚀 Outperforming Sectors", f"{s_out_cnt} / {len(sector_tbl)}", "Mansfield RS > 0")
            c_s3.metric("📊 Deep-Dive Page", "Page 4: Sector RS", "Available in Sidebar")
            
            disp_s_df = sector_tbl.copy()
            disp_s_df["Trend_Signal"] = disp_s_df["above_signal_ma"].apply(
                lambda x: "🟢 Above 50 SMA (Bullish)" if x else "🔴 Below 50 SMA (Lagging)"
            )
            
            format_s = {
                "rs_ratio": "{:.4f}",
                "mansfield_rs": "{:+.2f}",
                "composite_rs_score": "{:+.2f}"
            }
            for col in disp_s_df.columns:
                if col.startswith("excess_"):
                    format_s[col] = "{:+.2f}%"
            
            h_s_tbl = min(480, max(260, 50 + len(disp_s_df) * 36))
            styler_s = disp_s_df.style.format(format_s)
            try:
                import matplotlib  # noqa: F401
                styler_s = styler_s.background_gradient(
                    subset=["mansfield_rs", "composite_rs_score"],
                    cmap="RdYlGn",
                    vmin=-10,
                    vmax=10
                )
            except Exception:
                def _c_s(v):
                    try:
                        num = float(v)
                        if num > 0:
                            return "color: #00E676; font-weight: 600;"
                        elif num < 0:
                            return "color: #FF5252; font-weight: 600;"
                    except Exception:
                        pass
                    return ""
                if hasattr(styler_s, "map"):
                    styler_s = styler_s.map(_c_s, subset=["mansfield_rs", "composite_rs_score"])
                elif hasattr(styler_s, "applymap"):
                    styler_s = styler_s.applymap(_c_s, subset=["mansfield_rs", "composite_rs_score"])

            st.dataframe(
                styler_s,
                width="stretch",
                height=h_s_tbl
            )
            
            csv_sec_bytes = sector_tbl.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export sector_rs_ranking.csv",
                data=csv_sec_bytes,
                file_name="sector_rs_ranking.csv",
                mime="text/csv",
                width="stretch"
            )
        else:
            st.info("Loading Sector Relative Strength ranking...")

    elif _sw_view == _sw_seg_opts[6]:
        st.markdown("##### 📋 Full Universe Swing Optimization Monitor & CSV Export")
        sw_monitor_cols = [
            "Symbol", "LTP", "Chg%", "RS_Alpha%", "Ret_Stock_14D%", "Ret_Index_14D%", "RS_Status",
            "OI_2D_Change%", "OI_Buildup_2D", "Is_Long_Buildup_2D", "Is_Short_Buildup_2D",
            "Is_NR7", "Is_BB_Squeeze", "Coiled_Spring_Tag", "Swing_Setup_Tag", "Swing_Confluence_Reasons"
        ]
        available_mon_cols = [c for c in sw_monitor_cols if c in all_df.columns]
        mon_df = all_df[available_mon_cols].copy() if not all_df.empty else pd.DataFrame(columns=sw_monitor_cols)
        mon_df = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            mon_df, source_df=all_df, currency="₹",
        )
        h_mon = min(520, max(280, 55 + len(mon_df) * 36))
        st.dataframe(mon_df, width="stretch", height=h_mon)

        csv_sw = mon_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Export Swing Optimization Data (CSV)",
            data=csv_sw,
            file_name=f"Swing_Optimization_Filters_{base_meta.get('live_date', 'today')}.csv",
            mime="text/csv",
            width="stretch"
        )

    # Strategy Execution Guide
    st.markdown("---")
    st.subheader("📚 Developer Specification Architecture: Swing Optimization Rules")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f"""
        **1. Derivatives Confluence**
        - **Metric:** 2-day rolling window (`OI_LOOKBACK_DAYS = 2`).
        - **Long Buildup:** Price Delta > 0 AND OI Delta ≥ 5.0%.
        - **Short Buildup:** Price Delta < 0 AND OI Delta ≥ 5.0%.
        - **Institutional Purpose:** Confirms genuine smart money accumulation at Fibonacci/Value Area levels.
        """)
    with r2:
        st.markdown(f"""
        **2. Sector & Index Relative Strength (RS)**
        - **Metric:** 14-day rolling return vs **{benchmark_choice}**.
        - **Formula:** `rs_alpha_pct = Ret_Stock - Ret_Index`.
        - **Bullish Rule:** Requires `Ret_Stock > Ret_Index` (Alpha > 0%).
        - **Bearish Rule:** Requires `Ret_Stock < Ret_Index` (Alpha < 0%).
        - **Purpose:** Eliminates lagging stocks, focusing only on leaders.
        """)
    with r3:
        st.markdown(f"""
        **3. The 'Coiled Spring'**
        - **NR7:** Today's True Range < MIN(Previous 6 days' True Range).
        - **BB Squeeze:** Current Bandwidth < 120-Day Average Bandwidth.
        - **Master Confluence:** Flagged when `(NR7 OR BB Squeeze)` aligns with a **Fibonacci** or **Money Zone** level.
        - **Purpose:** Pinpoints maximum coiled energy before explosive trend moves.
        """)


# =====================================================================
# TAB MARKET PULSE: WEINSTEIN A/D LINE, 200D MOMENTUM & NIFTY DIVERGENCE
# =====================================================================
with tab_market_pulse:
    st.markdown("#### 📡 Stan Weinstein Advance-Decline & 200-Day Market Pulse")
    st.caption(
        "Computed strictly on the active NSE F&O constituent list (`get_fo_universe()`). "
        "Tracks Cumulative A/D Line, Bearish Divergence vs Nifty 50, and 200-Day Weinstein Momentum Index."
    )
    if _ad_df_v2 is None or _ad_df_v2.empty:
        st.info("ℹ️ F&O A/D Breadth parquet is building or awaiting local F&O daily history.")
    else:
        _mb_tab = base_meta.get("market_breadth") or _ad_sum_v2
        _mp1, _mp2, _mp3, _mp4 = st.columns(4)
        _mp1.metric(
            "Weinstein 200D Mom Index",
            f"{float(_ad_sum_v2.get('weinstein_mom_idx', 0.0)):+.1f}",
            _ad_sum_v2.get("mom_zero_cross", "NONE"),
        )
        _mp2.metric("Weight of Evidence", _mb_tab.get("woe_label", _ad_sum_v2.get("ad_regime", "Healthy Bull")))
        _mp3.metric(
            "F&O Net NH-NL",
            f"{int(_ad_sum_v2.get('net_nh_nl', 0)):+d}",
            f"{int(_ad_sum_v2.get('new_highs', 0))} NH / {int(_ad_sum_v2.get('new_lows', 0))} NL",
        )
        _mp4.metric(
            "Nifty Structure",
            _mb_tab.get("nifty_structure_label", "Neutral"),
            "A/D Div ACTIVE ⚠️" if _ad_sum_v2.get("bearish_ad_divergence") else "No Divergence",
        )
        _nifty_pulse_tab_ohlc = get_nifty50_pulse_ohlc_cached()
        _fig_pulse_tab = weinstein_ad_breadth_engine.build_market_pulse_3row_figure(
            _ad_df_v2,
            nifty_ohlc=_nifty_pulse_tab_ohlc,
            lookback_days=250,
        )
        st.plotly_chart(
            _fig_pulse_tab,
            key="sv2_weinstein_pulse_tab_chart",
            width="stretch",
            config=ui_theme.get_mobile_chart_config(
                compact=bool(st.session_state.get("sv2_mobile_preset", False))
            ),
        )


# =====================================================================
# TAB RISK: NSE F&O RISK LAYER & ONE-CLICK TRADE JOURNAL SYNC
# =====================================================================
with tab_risk:
    st.markdown("#### 🛡️ NSE F&O Derivatives Risk Layer & One-Click Trade Journal")
    st.caption(
        f"Spec Part I & Section 2.3: Rollover Guard (< {risk_rollover_days} trading days -> NEXT_MONTH), "
        f"252-Day HVP Regime (`IVP` Proxy), Daily NSE F&O Ban Exclusion, Official Lot Sizer (Cap: ₹{risk_max_inr:,.0f}), "
        f"and persistent One-Click Trade Journal (`trade_journal.db` / Google Sheets)."
    )

    _risk_seg_opts = [
        "⚖️ Execution-Ready Risk Plan & Track Setup",
        "📓 Live Trade Journal & Realized Expectancy",
    ]
    _risk_view = st.segmented_control(
        "Risk Layer View",
        options=_risk_seg_opts,
        default=_risk_seg_opts[0],
        required=True,
        key="risk_sub_seg",
        label_visibility="collapsed",
    ) or _risk_seg_opts[0]

    if _risk_view == _risk_seg_opts[0]:
        if all_df.empty:
            st.info("No stocks in active filter selection.")
        else:
            r_df = all_df.sort_values(by="Confluence_Score", ascending=False).copy()
            ban_cnt = int((r_df["Is_In_Ban"] == True).sum())
            act_cnt = int(((r_df["Actionable"] == True) & (r_df["Is_In_Ban"] == False)).sum())
            rec_series = "NEXT_MONTH" if trading_days_exp < risk_rollover_days else "CURRENT_MONTH"

            rk1, rk2, rk3, rk4 = st.columns(4)
            rk1.metric("Trading Days to Expiry", f"{trading_days_exp} d", f"Series: {rec_series}")
            rk2.metric("Actionable Within Risk Cap", f"{act_cnt}", f"Max Risk ₹{risk_max_inr:,.0f}")
            rk3.metric("NSE F&O Ban Flagged", f"{ban_cnt}", f"Universe Ban List: {len(nse_ban_set)}")
            rk4.metric("Top Confluence Score", f"{r_df['Confluence_Score'].max():.1f}/100" if not r_df.empty else "0/100")

            view_r = r_df[(r_df["Actionable"] == True) & (r_df["Is_In_Ban"] == False)].copy() if hide_banned_overcap else r_df.copy()
            if not stage0_cfg["bypass_early_dist"]:
                view_r = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
                    view_r, stage0_cfg["primary_regime"], direction_cols=["Risk_Direction"], allow_neutral=False,
                )

            risk_cols = [
                "Symbol", "Weekly_Confirm_Status", "Chop_Zone_Badge", "Freshness_Tag", "ATR%_14D", "UD_Vol_Ratio_50D",
                "Confluence_Score", "Risk_Direction", "Primary_Setup_Type",
                "Contract_Series", "Trading_Days_To_Expiry", "IVP", "IVP_Tag",
                "Is_In_Ban", "Plan_Entry", "Plan_SL", "Plan_T1", "Plan_T2",
                "Lot_Size", "Risk_Per_Lot_INR", "Recommended_Lots", "Sizing_Status"
            ]
            avail_r_cols = [c for c in risk_cols if c in view_r.columns]
            r_fmt = {
                "Confluence_Score": "{:.1f}",
                "IVP": "{:.1f}%",
                "Plan_Entry": "₹{:,.2f}",
                "Plan_SL": "₹{:,.2f}",
                "Plan_T1": "₹{:,.2f}",
                "Plan_T2": "₹{:,.2f}",
                "Risk_Per_Lot_INR": "₹{:,.2f}",
            }
            r_view_mode = st.session_state.get("sv2_view_mode", _VIEW_MODE_OPTS[0])
            if r_view_mode == "📱 Signal Cards":
                ui_theme.render_signal_cards_grid(view_r, max_cards=25, selected_sym=st.session_state.get("selected_ticker"))
            else:
                disp_r_cols = (
                    ui_theme.get_compact_table_columns("risk", avail_r_cols)
                    if r_view_mode == "📋 Compact (6 Cols)"
                    else avail_r_cols
                )
                view_r_disp = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                    view_r[disp_r_cols], source_df=view_r, currency="₹", fmt_dict=r_fmt,
                )
                st.dataframe(
                    view_r_disp.style.format({k: v for k, v in r_fmt.items() if k in view_r_disp.columns}, na_rep="N/A"),
                    key="fno_risk_plan_grid",
                    width="stretch",
                    height=min(460, max(240, 55 + len(view_r) * 35)),
                    hide_index=True,
                )

            st.download_button(
                "📥 Export Risk-Enriched Trade Plan (CSV)",
                data=view_r[avail_r_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"fno_risk_plan_{datetime.date.today()}.csv",
                mime="text/csv",
                key="dl_risk_plan_csv",
            )

            st.markdown("---")
            st.markdown("##### 📌 One-Click Trade Journal Sync (`Track Setup`)")
            st.caption("Click **Track Setup** next to any top-ranked candidate to log Entry, SL, T1, T2, Contract Series, IVP Tag, and Lots into `trade_journal.db` (and Google Sheets if configured).")

            top_track = view_r.head(15)
            for idx_t, (_, t_row) in enumerate(top_track.iterrows()):
                c_info_t, c_btn_t = st.columns([5, 1])
                sym_t = str(t_row["Symbol"])
                with c_info_t:
                    ban_badge = " | 🚫 F&O BAN" if bool(t_row.get("Is_In_Ban", False)) else ""
                    st.markdown(
                        f"**{idx_t + 1}. {sym_t}** ({t_row['Risk_Direction']}) | "
                        f"Score: `{t_row['Confluence_Score']:.1f}/100` | "
                        f"Entry: `₹{t_row['Plan_Entry']:,.2f}` | SL: `₹{t_row['Plan_SL']:,.2f}` | "
                        f"T1: `₹{t_row['Plan_T1']:,.2f}` | T2: `₹{t_row['Plan_T2']:,.2f}` | "
                        f"`{t_row['Contract_Series']}` | `{t_row['IVP_Tag']}` ({t_row['IVP']:.1f}%) | "
                        f"Lots: `{int(t_row['Recommended_Lots'])}` (`{t_row['Sizing_Status']}`){ban_badge}"
                    )
                with c_btn_t:
                    if st.button("📌 Track Setup", key=f"btn_track_{sym_t}_{idx_t}", width="stretch"):
                        res_log = trade_journal_engine.log_trade_setup({
                            "symbol": sym_t,
                            "direction": t_row["Risk_Direction"],
                            "setup_type": t_row["Primary_Setup_Type"],
                            "score": t_row["Confluence_Score"],
                            "entry": t_row["Plan_Entry"],
                            "sl": t_row["Plan_SL"],
                            "t1": t_row["Plan_T1"],
                            "t2": t_row["Plan_T2"],
                            "contract_series": t_row["Contract_Series"],
                            "ivp_tag": t_row["IVP_Tag"],
                            "lots": max(1, int(t_row["Recommended_Lots"])),
                        })
                        st.success(f"Logged #{res_log['trade_id']} ({sym_t}) — {res_log['gsheet_note']}")

    else:
        st.markdown("##### 📓 Persistent Trade Journal (`trade_journal.db` & Google Sheets Sync)")
        df_journal = trade_journal_engine.list_trade_journal()
        j_stats = trade_journal_engine.compute_journal_expectancy_stats(df_journal)

        jk1, jk2, jk3, jk4 = st.columns(4)
        jk1.metric("Total Tracked Setups", j_stats["total_trades"], f"Open: {j_stats['open_trades']}")
        jk2.metric("Resolved Trades", j_stats["closed_trades"])
        jk3.metric("Live Win Rate", f"{j_stats['win_rate_pct']:.1f}%")
        jk4.metric("Total Realized P&L", f"₹{j_stats['total_realized_pnl']:,.2f}", f"Avg: ₹{j_stats['avg_pnl_per_trade']:,.2f}")

        if df_journal.empty:
            st.info("No setups tracked yet. Click **📌 Track Setup** on any candidate in Tab 1 (`Execution-Ready Risk Plan`) to begin building your live trade journal.")
        else:
            st.dataframe(df_journal, width="stretch", hide_index=True)

            st.markdown("###### ✏️ Update Trade Lifecycle & Realized P&L")
            u1, u2, u3, u4 = st.columns([1.2, 1.5, 1.5, 1])
            with u1:
                sel_tid = st.selectbox("Trade ID", options=df_journal["trade_id"].tolist(), key="j_upd_tid")
            with u2:
                sel_status = st.selectbox("New Status", options=list(trade_journal_engine.VALID_TRADE_STATUSES), index=1, key="j_upd_status")
            with u3:
                sel_pnl = st.number_input("Realized P&L (₹)", value=0.0, step=500.0, key="j_upd_pnl")
            with u4:
                st.write("")
                if st.button("💾 Save Update", key="j_upd_save", width="stretch"):
                    trade_journal_engine.update_trade_status(int(sel_tid), sel_status, float(sel_pnl))
                    st.success(f"Updated Trade #{sel_tid} -> {sel_status} (₹{sel_pnl:,.2f})")
                    st.rerun()

            st.download_button(
                "📥 Export Complete Trade Journal (CSV)",
                data=df_journal.to_csv(index=False).encode("utf-8"),
                file_name=f"trade_journal_{datetime.date.today()}.csv",
                mime="text/csv",
                key="dl_journal_csv",
            )


# =====================================================================
# TAB 4: INTERACTIVE TECHNICAL CHART (DEEP DIVE WORKSPACE)
# =====================================================================
with tab4:
    if getattr(tab4, "open", True):
        st.markdown("#### 5. Multi-Timeframe Deep Dive: Guardrails, Rubber-Band Gauge & Slope-Colored 30W Chart")
        _sym_options = list(all_df["Symbol"].tolist()) if (not all_df.empty and "Symbol" in all_df.columns) else list(selected_symbols)
        _pref_sym = st.session_state.get("selected_ticker")
        _def_idx = _sym_options.index(_pref_sym) if (_pref_sym and _pref_sym in _sym_options) else 0

        ch_c1, ch_c2, ch_c3, ch_c4, ch_c5 = st.columns([1.5, 1.55, 1.0, 1.05, 0.90], gap="small")
        with ch_c1:
            chart_sym = st.selectbox("Select Symbol for Deep Dive", options=_sym_options or selected_symbols, index=_def_idx, key="tab4_chart_sym_select")
        with ch_c2:
            chart_tf_mode = st.radio(
                "Chart Timeframe",
                options=["Daily (Last 220 Bars)", "Intraday (~300 Bars)"],
                horizontal=True,
                key="tab4_chart_tf_mode",
            )
        with ch_c3:
            st.write("")
            with st.popover("⚙️ Overlays", width="stretch"):
                show_30w_ribbon = st.checkbox("📈 30W SMA Ribbon", value=True, key="tab4_show_30w_ribbon")
                show_bbkc_overlay = st.checkbox("💥 BB/KC Squeeze", value=True, key="tab4_show_bbkc")
                show_darvas_overlay = st.checkbox("📦 Darvas Box", value=True, key="tab4_show_darvas")
                show_stage3_overlay = st.checkbox("📉 50 EMA Stage 3", value=True, key="tab4_show_stage3")
                load_full_5y = st.toggle("📅 Load Full 5Y", value=False, key="tab4_load_full_5y", help="Lazily loads full 5-year daily history from local Parquet / yfinance.")
        with ch_c4:
            st.write("")
            compact_chart = st.toggle("📱 Compact Chart", value=False, key="tab4_compact_chart", help="Scroll-safe mobile chart height, compact bottom legend, and clean zone ticks.")
        with ch_c5:
            st.write("")
            if st.button("💤 Snooze", key="tab4_snooze_btn", width="stretch", help="Snooze ticker from Leaderboard until tomorrow or state upgrade."):
                _s_set = set(st.session_state.get("snoozed_today", set()))
                _s_meta = dict(st.session_state.get("snoozed_today_meta", {}))
                _cur_row = all_df[all_df["Symbol"] == chart_sym].iloc[0] if (not all_df.empty and chart_sym in all_df["Symbol"].values) else pd.Series(dtype=object)
                _s_set.add(chart_sym)
                _s_meta[chart_sym] = {
                    "date": datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d"),
                    "darvas_state": str(_cur_row.get("Darvas_State_D", "FORMING")),
                    "master_state": str(_cur_row.get("Master_Structural_State", "")),
                    "score": float(_cur_row.get("Master_Confluence_Score", 0.0) or 0.0),
                }
                st.session_state["snoozed_today"] = _s_set
                st.session_state["snoozed_today_meta"] = _s_meta
                st.toast(f"💤 Snoozed {chart_sym} for today.")
                st.rerun()

        try:
            chart_s0_row = None
            if not all_df.empty and chart_sym in all_df["Symbol"].values:
                chart_s0_row = all_df[all_df["Symbol"] == chart_sym].iloc[0]
                # Blueprint Sec 1: Single Horizontal Guardrail Pill Strip (replaces stacked warnings)
                dual_30w_sma_gatekeeper_engine.render_stage0_deep_dive_warnings(chart_s0_row)

                # Blueprint Sec 1: Rubber-Band Extension Gauge (-4.5x ATR to +4.5x ATR)
                _stk_atr_m = chart_s0_row.get("Stock_30W_ATR_Mult", np.nan)
                _sec_atr_m = chart_s0_row.get("Sector_30W_ATR_Mult", np.nan)
                _p_sec_lbl = str(chart_s0_row.get("Parent_Sector", "Sector") or "Sector").replace("NIFTY_", "").replace("_", " ").title()
                if pd.notna(_stk_atr_m) or pd.notna(_sec_atr_m):
                    _fig_rb = dual_30w_sma_gatekeeper_engine.build_rubber_band_gauge_figure(
                        stock_atr_mult=_stk_atr_m,
                        sector_atr_mult=_sec_atr_m,
                        stock_label=chart_sym,
                        sector_label=_p_sec_lbl,
                        stock_dist_pct=chart_s0_row.get("Stock_30W_Dist%"),
                        sector_dist_pct=chart_s0_row.get("Sector_30W_Dist%"),
                        compact=compact_chart,
                    )
                    st.plotly_chart(
                        _fig_rb,
                        key="rubber_band_gauge_chart",
                        width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False} if compact_chart else None,
                    )

            with st.skeleton(height=640):
                # Lazy On-Demand Single-Ticker OHLCV Loading (Blueprint Sec 2 & 3)
                df_chart_raw = st.session_state.get("intraday_cache_v2", {}).get(chart_sym)
                if not chart_tf_mode.startswith("Daily"):
                    if df_chart_raw is None or df_chart_raw.empty:
                        df_chart_raw = parquet_store_engine.load_ticker_history_lazy(
                            chart_sym,
                            parquet_path=parquet_store_engine.INTRA_MULTI_PARQUET,
                            max_bars=400,
                            engine="polars",
                            allow_1d_fallback=False,
                        )
                    if df_chart_raw is None or df_chart_raw.empty:
                        t_sym = f"{chart_sym}.NS"
                        df_chart_raw = yf.download(t_sym, period="5d", interval=timeframe, progress=False)
                        df_chart_raw = screener_v2_engine._slice_ticker_frame(df_chart_raw, t_sym, single_ticker_universe=True)

                df_daily_raw = parquet_store_engine.load_ticker_history_lazy(
                    chart_sym,
                    parquet_path=parquet_store_engine.DAILY_MULTI_PARQUET,
                    engine="polars",
                )
                if df_daily_raw is None or df_daily_raw.empty:
                    df_daily_raw = st.session_state.get("daily_cache_v2", {}).get(chart_sym)
                _min_daily_bars = 900 if load_full_5y else 320
                if df_daily_raw is None or df_daily_raw.empty or (chart_tf_mode.startswith("Daily") and len(df_daily_raw) < _min_daily_bars):
                    _fetch_period = "5y" if load_full_5y else "2y"
                    _dl_d = yf.download(f"{chart_sym}.NS", period=_fetch_period, interval="1d", auto_adjust=True, progress=False)
                    _dl_d = screener_v2_engine._slice_ticker_frame(_dl_d, f"{chart_sym}.NS", single_ticker_universe=True)
                    if _dl_d is not None and not _dl_d.empty:
                        df_daily_raw = _dl_d

                if chart_tf_mode.startswith("Daily"):
                    if df_daily_raw is not None and not df_daily_raw.empty:
                        bbkc_full = bb_kc_squeeze_momentum_engine.compute_bb_kc_squeeze(
                            df_daily_raw,
                            min_squeeze_bars=bb_kc_min_bars,
                            require_kc_close=bb_kc_require_kc,
                        ) if show_bbkc_overlay else df_daily_raw.copy()
                        if show_darvas_overlay:
                            darvas_full_d = darvas_box_engine.enrich_darvas_upgrades(
                                darvas_box_engine.compute_darvas_box(
                                    df_daily_raw,
                                    confirm_bars=darvas_confirm_bars,
                                    vol_mult=darvas_vol_mult,
                                    max_box_height_pct=darvas_max_box_pct,
                                )
                            )
                            for d_col in ("darvas_top", "darvas_bottom", "darvas_state", "darvas_stack_state", "darvas_upgrade_signal"):
                                if d_col in darvas_full_d.columns:
                                    bbkc_full[d_col] = darvas_full_d[d_col]
                        if show_stage3_overlay:
                            s3_full_d = stage3_52w_high_50ema_short_engine.scan_52w_high_50ema_short(df_daily_raw)
                            for s3_col in ("ema_20", "ema_50", "ema_100", "ema_200", "fresh_50ema_breakdown", "retest_50ema_short"):
                                if s3_col in s3_full_d.columns:
                                    bbkc_full[s3_col] = s3_full_d[s3_col]
                        # Blueprint Sec 4: Chart Window Slicing (last 220 daily bars unless Load Full 5Y enabled)
                        c_plot = bbkc_full.copy() if load_full_5y else bbkc_full.tail(220).copy()
                        is_intraday_plot = False
                    else:
                        c_plot = pd.DataFrame()
                        is_intraday_plot = False
                    chart_mtf = calculate_mtf_v2(df_chart_raw) if (df_chart_raw is not None and not df_chart_raw.empty) else None
                else:
                    if df_chart_raw is not None and not df_chart_raw.empty:
                        chart_mtf = calculate_mtf_v2(df_chart_raw)
                        bbkc_intra = bb_kc_squeeze_momentum_engine.compute_bb_kc_squeeze(
                            df_chart_raw,
                            min_squeeze_bars=bb_kc_min_bars,
                            require_kc_close=bb_kc_require_kc,
                        ) if show_bbkc_overlay else None
                        c_today = chart_mtf["curr_15m_df"].tail(300)
                        if not c_today.empty and bbkc_intra is not None and not bbkc_intra.empty:
                            bbkc_cols = [
                                c for c in [
                                    "BB_Upper", "BB_Lower", "KC_Upper", "KC_Lower",
                                    "dot_color", "mom", "mom_color", "mom_hex",
                                    "squeeze_on", "squeeze_bars", "market_state", "alert_trigger",
                                ] if c in bbkc_intra.columns
                            ]
                            c_plot = c_today.join(bbkc_intra[bbkc_cols], how="left")
                        else:
                            c_plot = c_today.copy()
                        if show_darvas_overlay and not c_today.empty:
                            darvas_intra = darvas_box_engine.enrich_darvas_upgrades(
                                darvas_box_engine.compute_darvas_box(
                                    df_chart_raw,
                                    confirm_bars=darvas_confirm_bars,
                                    vol_mult=darvas_vol_mult,
                                    max_box_height_pct=darvas_box_engine.DEFAULT_MAX_BOX_HEIGHT_1H,
                                )
                            )
                            if not darvas_intra.empty:
                                d_join_cols = [c for c in ("darvas_top", "darvas_bottom", "darvas_state", "darvas_stack_state", "darvas_upgrade_signal") if c in darvas_intra.columns]
                                c_plot = c_plot.join(darvas_intra[d_join_cols], how="left")
                        is_intraday_plot = True
                    else:
                        c_plot = pd.DataFrame()
                        chart_mtf = None
                        is_intraday_plot = True

                if not c_plot.empty:
                    has_osc = show_bbkc_overlay and ("mom" in c_plot.columns) and ("dot_color" in c_plot.columns)
                    if has_osc:
                        fig = make_subplots(
                            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            row_heights=[0.56, 0.16, 0.28],
                        )
                    else:
                        fig = make_subplots(
                            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            row_heights=[0.75, 0.25],
                        )

                    # Candlesticks
                    fig.add_trace(go.Candlestick(
                        x=c_plot.index,
                        open=c_plot["Open"],
                        high=c_plot["High"],
                        low=c_plot["Low"],
                        close=c_plot["Close"],
                        name="Daily Price" if not is_intraday_plot else f"{timeframe} Price",
                        increasing_line_color="#00E676",
                        decreasing_line_color="#FF5252"
                    ), row=1, col=1)

                    # Blueprint Sec 1: Slope-Colored 30W SMA & ±1.5% Chop-Zone Ribbon
                    if show_30w_ribbon and not is_intraday_plot and df_daily_raw is not None and not df_daily_raw.empty:
                        dual_30w_sma_gatekeeper_engine.add_slope_colored_30w_sma_ribbon(
                            fig,
                            df_daily_full=df_daily_raw,
                            plot_index=c_plot.index,
                            slope_lookback_weeks=4,
                            slope_threshold_pct=float(stage0_cfg.get("slope_threshold_pct", 0.25)),
                            chop_band_pct=1.5,
                            row=1,
                            col=1,
                        )

                    # BB Upper / Lower & KC Upper / Lower Envelope Overlays
                    if has_osc and "BB_Upper" in c_plot.columns:
                        fig.add_trace(go.Scatter(
                            x=c_plot.index, y=c_plot["BB_Upper"], name="BB Upper (2.0σ)",
                            line=dict(color="#FF7043", width=1.1, dash="dot"), opacity=0.85
                        ), row=1, col=1)
                        fig.add_trace(go.Scatter(
                            x=c_plot.index, y=c_plot["BB_Lower"], name="BB Lower (2.0σ)",
                            line=dict(color="#FF7043", width=1.1, dash="dot"), opacity=0.85
                        ), row=1, col=1)
                        fig.add_trace(go.Scatter(
                            x=c_plot.index, y=c_plot["KC_Upper"], name="KC Upper (1.5×ATR)",
                            line=dict(color="#00E5FF", width=1.2, dash="dash"), opacity=0.85
                        ), row=1, col=1)
                        fig.add_trace(go.Scatter(
                            x=c_plot.index, y=c_plot["KC_Lower"], name="KC Lower (1.5×ATR)",
                            line=dict(color="#00E5FF", width=1.2, dash="dash"), opacity=0.85
                        ), row=1, col=1)

                    # Darvas Box Shaded Step-Line Overlay (Section 5.1)
                    if show_darvas_overlay and "darvas_top" in c_plot.columns:
                        darvas_box_engine.add_darvas_overlay(fig, c_plot, row=1, col=1)

                    # Stage 3 50/100/200 EMA & Mode A/B Breakdown Overlay (Daily Chart)
                    if show_stage3_overlay and not is_intraday_plot and "ema_50" in c_plot.columns:
                        for col_e, lbl_e, col_hex in (
                            ("ema_20", "EMA 20", "#38BDF8"),
                            ("ema_50", "EMA 50 (Stage 3)", "#FACC15"),
                            ("ema_100", "EMA 100 (T1)", "#A78BFA"),
                            ("ema_200", "EMA 200 (T2)", "#FB7185"),
                        ):
                            if col_e in c_plot.columns:
                                fig.add_trace(go.Scatter(
                                    x=c_plot.index, y=c_plot[col_e], name=lbl_e,
                                    mode="lines", line=dict(color=col_hex, width=1.4), opacity=0.85,
                                ), row=1, col=1)
                        if "fresh_50ema_breakdown" in c_plot.columns:
                            ma_bars = c_plot[c_plot["fresh_50ema_breakdown"] == True]
                            if not ma_bars.empty:
                                fig.add_trace(go.Scatter(
                                    x=ma_bars.index, y=ma_bars["High"] * 1.008,
                                    name="Stage 3 Mode A Breakdown",
                                    mode="markers", marker=dict(symbol="triangle-down", size=11, color="#EF4444"),
                                ), row=1, col=1)
                        if "retest_50ema_short" in c_plot.columns:
                            mb_bars = c_plot[c_plot["retest_50ema_short"] == True]
                            if not mb_bars.empty:
                                fig.add_trace(go.Scatter(
                                    x=mb_bars.index, y=mb_bars["High"] * 1.008,
                                    name="Stage 3 Mode B Retest",
                                    mode="markers", marker=dict(symbol="diamond", size=10, color="#F59E0B"),
                                ), row=1, col=1)

                    # Daily Anchored VWAP & MTF Lines (Intraday mode)
                    if is_intraday_plot and "VWAP" in c_plot.columns:
                        fig.add_trace(go.Scatter(
                            x=c_plot.index,
                            y=c_plot["VWAP"],
                            name="Daily VWAP (09:15 Anchor)",
                            line=dict(color="#29B6F6", width=2)
                        ), row=1, col=1)

                    if chart_mtf is not None:
                        if not np.isnan(chart_mtf["pdh"]):
                            fig.add_hline(y=chart_mtf["pdh"], line=dict(color="#66BB6A", dash="dash"), annotation_text="PDH", row=1, col=1)
                        if not np.isnan(chart_mtf["pdl"]):
                            fig.add_hline(y=chart_mtf["pdl"], line=dict(color="#EF5350", dash="dash"), annotation_text="PDL", row=1, col=1)
                        if is_intraday_plot:
                            if not np.isnan(chart_mtf["ib_high"]):
                                fig.add_hline(y=chart_mtf["ib_high"], line=dict(color="#AB47BC", dash="dot"), annotation_text="1H IB High", row=1, col=1)
                            if not np.isnan(chart_mtf["ib_low"]):
                                fig.add_hline(y=chart_mtf["ib_low"], line=dict(color="#AB47BC", dash="dot"), annotation_text="1H IB Low", row=1, col=1)
                            if not np.isnan(chart_mtf["ib_close"]):
                                fig.add_hline(y=chart_mtf["ib_close"], line=dict(color="#FFD54F", dash="dashdot"), annotation_text="10:15 1H Close", row=1, col=1)

                    # Fibonacci & Target Extensions Overlay
                    stock_lookup = all_df[all_df["Symbol"] == chart_sym]
                    if not stock_lookup.empty:
                        s_row = stock_lookup.iloc[0]
                        f_618 = s_row.get("Fib_0618_1H", np.nan)
                        e_t1 = s_row.get("Ext_Target_1", np.nan)
                        e_t2 = s_row.get("Ext_Target_2", np.nan)

                        if not np.isnan(f_618) and f_618 > 0:
                            fig.add_hline(y=f_618, line=dict(color="#FFD54F", width=1.5, dash="dash"), annotation_text=f"Fib 0.618 (₹{f_618:.2f})", row=1, col=1)
                        if not np.isnan(e_t1) and e_t1 > 0:
                            fig.add_hline(y=e_t1, line=dict(color="#00E5FF", width=1.5, dash="dot"), annotation_text=f"Ext T1 1.272 (₹{e_t1:.2f})", row=1, col=1)
                        if not np.isnan(e_t2) and e_t2 > 0:
                            fig.add_hline(y=e_t2, line=dict(color="#00E676", width=1.5, dash="dot"), annotation_text=f"Ext T2 1.618 (₹{e_t2:.2f})", row=1, col=1)

                    # Volume Bar
                    fig.add_trace(go.Bar(
                        x=c_plot.index,
                        y=c_plot["Volume"],
                        name="Volume",
                        marker_color="#455A64"
                    ), row=2, col=1)

                    # Row 3: LazyBear 4-Color Momentum Histogram + Black/Grey Zero-Line Squeeze Dots
                    if has_osc:
                        bar_colors = c_plot["mom_hex"].fillna("#1B5E20").tolist()
                        fig.add_trace(go.Bar(
                            x=c_plot.index,
                            y=c_plot["mom"].fillna(0.0),
                            name="Momentum (LinReg 20)",
                            marker_color=bar_colors,
                        ), row=3, col=1)
                        dot_colors = [
                            "#000000" if d == "BLACK" else "#9E9E9E"
                            for d in c_plot["dot_color"].fillna("GREY").tolist()
                        ]
                        dot_lines = [
                            "#FFD54F" if d == "BLACK" else "#424242"
                            for d in c_plot["dot_color"].fillna("GREY").tolist()
                        ]
                        fig.add_trace(go.Scatter(
                            x=c_plot.index,
                            y=[0.0] * len(c_plot),
                            mode="markers",
                            name="Squeeze Dots (Black=ON, Grey=OFF)",
                            marker=dict(size=8, color=dot_colors, line=dict(width=1.4, color=dot_lines)),
                            hovertext=[
                                f"{d} | Bars: {int(sb)} | State: {ms}"
                                for d, sb, ms in zip(
                                    c_plot["dot_color"].fillna("GREY"),
                                    c_plot["squeeze_bars"].fillna(0),
                                    c_plot["market_state"].fillna("NEUTRAL"),
                                )
                            ],
                        ), row=3, col=1)
                        fig.add_hline(y=0.0, line=dict(color="#64748B", width=0.8), row=3, col=1)

                    _mode_lbl = "Daily Full 5Y" if (not is_intraday_plot and load_full_5y) else chart_tf_mode
                    _layout_kw: Dict[str, Any] = {
                        "title": f"{chart_sym} - Screener V2.0 Confluence & 30W Ribbon ({_mode_lbl})",
                        "template": "plotly_dark",
                        "height": (460 if has_osc else 380) if compact_chart else (700 if has_osc else 580),
                        "margin": dict(l=8, r=8, t=34, b=14) if compact_chart else dict(l=20, r=20, t=40, b=20),
                        "xaxis_rangeslider_visible": False,
                    }
                    if compact_chart:
                        _layout_kw["dragmode"] = False
                        _layout_kw["legend"] = dict(
                            orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5, font=dict(size=9.5),
                        )
                    fig.update_layout(**_layout_kw)
                    st.plotly_chart(
                        fig,
                        key="deep_dive_main_chart",
                        width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False} if compact_chart else None,
                    )

                    if not stock_lookup.empty:
                        s_row = stock_lookup.iloc[0]
                        st.markdown(f"""
                        <div style="background: rgba(255, 213, 79, 0.08); border: 1px solid #FFD54F; border-radius: 6px; padding: 10px 14px; margin-top: 10px;">
                            <span style="font-weight: 700; color: #FFD54F;">📐 Fibonacci Retracement & Confluence ({s_row.get('Swing_Type_1H', 'Neutral')}):</span> &nbsp;
                            <b>1H Swing:</b> ₹{s_row.get('Swing_Low_1H')} - ₹{s_row.get('Swing_High_1H')} &nbsp;|&nbsp;
                            <b>Golden Pocket (0.618):</b> ₹{s_row.get('Fib_0618_1H')} &nbsp;|&nbsp;
                            <span style="color: #00E5FF; font-weight: 700;">Ext Target 1 (1.272):</span> ₹{s_row.get('Ext_Target_1')} &nbsp;|&nbsp;
                            <span style="color: #00E676; font-weight: 700;">Ext Target 2 (1.618):</span> ₹{s_row.get('Ext_Target_2')} &nbsp;|&nbsp;
                            <b>Cluster:</b> {s_row.get('Cluster_Labels', 'None')} ({s_row.get('Cluster_Bias', 'None')}) &nbsp;|&nbsp;
                            <b>VP Confluence:</b> {s_row.get('Confluence_Node_Type', 'None')}
                        </div>
                        """, unsafe_allow_html=True)
                        if "BB_KC_State_D" in s_row:
                            st.markdown(f"""
                            <div style="background: rgba(0, 229, 255, 0.08); border: 1px solid #00E5FF; border-radius: 6px; padding: 10px 14px; margin-top: 8px;">
                                <span style="font-weight: 700; color: #00E5FF;">💥 BB/KC Squeeze & Momentum State:</span> &nbsp;
                                <b>Daily:</b> {s_row.get('BB_KC_State_Summary', 'N/A')} &nbsp;|&nbsp;
                                <b>Mom:</b> {s_row.get('BB_KC_Mom_D', 0.0)} ({s_row.get('BB_KC_Mom_Color_D', 'N/A')}) &nbsp;|&nbsp;
                                <b>Alert:</b> {s_row.get('BB_KC_Alert_D') or 'None'} &nbsp;|&nbsp;
                                <b>Squeeze SL:</b> {f"₹{s_row.get('BB_KC_SL_D')}" if pd.notna(s_row.get('BB_KC_SL_D')) and s_row.get('BB_KC_SL_D') is not None else 'N/A'} &nbsp;|&nbsp;
                                <b>1H:</b> {s_row.get('BB_KC_State_1H', 'N/A')} &nbsp;|&nbsp;
                                <b>15m:</b> {s_row.get('BB_KC_State_15m', 'N/A')} &nbsp;|&nbsp;
                                <b>Confluence Anchors:</b> {s_row.get('BB_KC_Confluence_Anchors', 'None')}
                            </div>
                            """, unsafe_allow_html=True)
                        if "Darvas_State_D" in s_row:
                            st.markdown(f"""
                            <div style="background: rgba(22, 163, 74, 0.08); border: 1px solid #16a34a; border-radius: 6px; padding: 10px 14px; margin-top: 8px;">
                                <span style="font-weight: 700; color: #4ade80;">📦 Darvas Structural & Master Confluence:</span> &nbsp;
                                <b>Master Score:</b> {s_row.get('Master_Confluence_Score', 0)}/100 ({s_row.get('Master_Direction', 'NEUTRAL')}) &nbsp;|&nbsp;
                                <b>Stack (D):</b> {s_row.get('Darvas_Stack_State_D', 'NONE')} &nbsp;|&nbsp;
                                <b>Upgrade Signal:</b> {s_row.get('Darvas_Upgrade_Signal_D', 'NONE')} &nbsp;|&nbsp;
                                <b>Upgrade SL/Tgt:</b> ₹{s_row.get('Darvas_Trap_SL_D')} / ₹{s_row.get('Darvas_Trap_Target_D')} &nbsp;|&nbsp;
                                <b>Summary:</b> {s_row.get('Darvas_State_Summary', 'FORMING')}
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("Waiting for chart candles to populate.")
        except Exception as e:
            st.error(f"Error rendering chart: {e}")


# =====================================================================
# TAB 5: ARCHITECTURE SPEC & PINE SCRIPT V5
# =====================================================================
with tab5:
    st.markdown("#### 📜 Screener Architecture V2.0 Specifications & Pine Script v5")
    st.markdown(r"""
    This system implements the exact specifications from **Screener Architecture V2.0 (November 2026)** and **Advanced Fibonacci & Target Enhancements**:
    - **1. Core MTF Strategy:**
      - Daily (1D): PDH / PDL shifted by 1 period.
      - Hourly (1H): Initial Balance locked at 10:15 AM IST (Captures 1H High, Low, and Close).
      - 15-Minute (15m): Anchored VWAP reset daily at 09:15 AM IST with Typical Price $(H + L + C) / 3$.
      - Global flag `bypass_52w_proximity` to trade breakouts across the universe.
    - **1.1 Initial Hour (1H) Logic Execution:**
      - Option A: 1H Close vs Prev 1H Close.
      - Option B: Live vs 1H Close ($LTP > Today\_1015\_Close$).
      - Option C: IB Range Breakout ($LTP > 1H\ High$ / $< 1H\ Low$) and Break-ins when price tags $\pm 0.2\%$ outside range and re-enters.
    - **2. Advanced Validations:**
      - Relative Volume: $RVOL = Current\_Volume / SMA(Volume, 30\_days) \ge 1.5$.
      - Delivery %: Exchange feed / institutional accumulation $> 50\%$.
      - Derivatives & OI: Long Buildup, Short Covering, Short Buildup, Long Unwinding.
      - Put-Call Ratio (PCR): Squeeze $< 0.6$ or Support $> 1.2$.
    - **3. Weekly Pivot & Money Zone Matrix:**
      - Standard CPR: $Pivot = (H+L+C)/3, BC = (H+L)/2, TC = (Pivot-BC)+Pivot$.
      - Camarilla H4/L4: $Range = H-L, H4 = C + (Range \times 1.1 / 2)$.
      - Forward-looking Friday-for-Monday setups: Volatility Squeeze, Narrow CPR ($< 0.5\%$), Trend Continuation, Camarilla Alignment.
    - **4. Advanced Fibonacci & High Beta F&O Confluences (Module: Fibonacci_Screener_V2):**
      - MTF Clusters (1H & 15m), Extension Breakouts (1.272 & 1.618), Volume Profile + Golden Pocket Confluence, 15m Wick Rejection Scanner ($\ge 60\%$).
      - Golden Pivots (Fib + Pivots + Value Area), Camarilla Reversal Traps (L3/H3), Prem/Disc Oscillator, Macro Anchor (Monthly + Weekly), Weekly CPR Squeeze & Fib Expansion, Inside Week + 0.618 Compression.
    """)

    st.subheader("TradingView Pine Script (v5) Code")
    st.code(PINE_SCRIPT_V5_CODE, language="pinescript")

ui_theme.render_mobile_back_to_top_fab("sv2-top-anchor", label="↑ Top & Filters")

