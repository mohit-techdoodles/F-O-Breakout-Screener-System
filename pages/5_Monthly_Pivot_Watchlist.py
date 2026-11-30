"""
Multi-Page Screener Module: Monthly Pivot Watchlist & Macro S1/S2/R1/R2 Radar
File: pages/5_Monthly_Pivot_Watchlist.py

Calculates institutional Macro Monthly Pivots (PP, R1, R2, R3, S1, S2, S3)
and optional Monthly Camarilla Levels (H3, H4, L3, L4) with strict zero look-ahead bias,
and evaluates live stock proximity, resistance tests, support bounces, and macro breakouts
across the selected F&O universe.
"""

import datetime
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import streamlit as st

from fo_stocks import TOP_30_LIQUID, NIFTY_50, BANK_NIFTY, get_fo_universe
from screener_v2_engine import (
    fetch_daily_1y_data_v2,
    ensure_decimal_columns
)
from monthly_pivot_engine import (
    calculate_monthly_pivots,
    evaluate_stock_monthly_levels,
    scan_universe_monthly_levels
)
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar

# ----------------- Streamlit Page Configuration -----------------
st.set_page_config(
    page_title="Monthly Pivot Watchlist | F&O Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_pwa_headers()

# ----------------- Custom Styling -----------------
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1E222D 0%, #171B26 100%);
        border: 1px solid #2A2E39;
        border-radius: 10px;
        padding: 14px 16px;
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
    .metric-val {
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: 4px;
        color: #EAECEF;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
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
</style>
""", unsafe_allow_html=True)


# ----------------- Sidebar Controls -----------------
st.sidebar.title("🎯 Monthly Pivot Radar")
render_app_launcher_sidebar()

st.sidebar.markdown("---")
st.sidebar.subheader("📋 Universe & Filter Settings")

universe_choice = st.sidebar.selectbox(
    "Select Universe Preset",
    ["Top 30 Liquid F&O", "Nifty 50", "Bank Nifty", "Full F&O Universe (180+)"],
    index=0
)

if universe_choice == "Top 30 Liquid F&O":
    universe_symbols = TOP_30_LIQUID
elif universe_choice == "Nifty 50":
    universe_symbols = NIFTY_50
elif universe_choice == "Bank Nifty":
    universe_symbols = BANK_NIFTY
else:
    universe_symbols = get_fo_universe()

proximity_tol_pct = st.sidebar.slider(
    "Proximity Tolerance % (Near Level)",
    min_value=0.10,
    max_value=2.50,
    value=0.75,
    step=0.05,
    help="Flags stocks trading within ±X% of Monthly R1, R2, S1, S2, or PP."
) / 100.0

include_camarilla = st.sidebar.checkbox(
    "Include Monthly Camarilla Levels (H3, H4, L3, L4)",
    value=False,
    help="When enabled, adds Monthly Camarilla H3, H4, L3, L4 boundary levels to the matrix."
)

zone_filter = st.sidebar.selectbox(
    "Filter by Macro Zone",
    [
        "All Zones",
        "🚀 Above R2 (Macro Breakout)",
        "🐂 R1–R2 Bullish Zone",
        "⚖️ S1–R1 Equilibrium Neutral Zone",
        "🐻 S1–S2 Bearish Zone",
        "🔻 Below S2 (Macro Breakdown)"
    ],
    index=0
)

symbol_search = st.sidebar.text_input(
    "🔍 Filter by Symbol",
    value="",
    placeholder="e.g. RELIANCE, TRENT, TCS..."
).strip().upper()

if st.sidebar.button("🔄 Refresh Monthly Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()


# ----------------- Data Ingestion & Engine -----------------
@st.cache_data(ttl=7200, show_spinner=False)
def get_daily_1y_data_cached(syms: List[str]) -> Dict[str, pd.DataFrame]:
    return fetch_daily_1y_data_v2(syms)


with st.spinner("⏳ Fetching daily history & computing Monthly Pivots..."):
    daily_cache = get_daily_1y_data_cached(universe_symbols)
    df_raw = scan_universe_monthly_levels(
        symbols=universe_symbols,
        daily_cache=daily_cache,
        tol_pct=proximity_tol_pct,
        include_camarilla=include_camarilla
    )

if df_raw.empty:
    st.warning("No data retrieved for the selected universe. Please check data connection or refresh.")
    st.stop()


# ----------------- Header & Title -----------------
st.markdown("## 🎯 Monthly Pivot Watchlist & Macro S1/S2/R1/R2 Radar")
st.markdown(
    "Institutional Macro Monthly Pivots ($PP, R_1, R_2, R_3, S_1, S_2, S_3$) computed strictly from the **prior completed month** "
    "(zero look-ahead bias). Real-time tracking of distance to key supply and demand barriers across the F&O universe."
)

# Active Month reference label from data
active_month_label = df_raw["Month_Label"].iloc[0] if "Month_Label" in df_raw.columns and not df_raw.empty else "Current Month"
st.caption(f"🗓️ **Monthly Reference Period**: Computed from completed daily bars of **{active_month_label}** | Proximity Band: **±{proximity_tol_pct * 100:.2f}%**")

# ----------------- Top Metric Ribbon -----------------
total_scanned = len(df_raw)
near_res_count = int(df_raw["Is_Testing_Resistance"].sum())
near_sup_count = int(df_raw["Is_Testing_Support"].sum())
breakout_count = int(df_raw["Is_Macro_Breakout"].sum())
breakdown_count = int(df_raw["Is_Macro_Breakdown"].sum())

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-lbl">Total Scanned</div>
        <div class="metric-val" style="color: #64B5F6;">{total_scanned}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-lbl">Near R1 / R2 (Supply)</div>
        <div class="metric-val" style="color: #EF5350;">{near_res_count}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-lbl">Near S1 / S2 (Demand)</div>
        <div class="metric-val" style="color: #26A69A;">{near_sup_count}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-lbl">Above R2 (Breakouts)</div>
        <div class="metric-val" style="color: #AB47BC;">{breakout_count}</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-lbl">Below S2 (Breakdowns)</div>
        <div class="metric-val" style="color: #FF7043;">{breakdown_count}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ----------------- Tab Navigation -----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔴 Part I: Monthly Resistance Radar (R1 & R2)",
    "🟢 Part II: Monthly Support Radar (S1 & S2)",
    "🗺️ Part III: Universe Macro Levels Matrix",
    "⚡ Part IV: Macro Range Breakout Radar (LTP > R2 / < S2)"
])


# Helper function to filter by symbol search
def apply_symbol_filter(df: pd.DataFrame) -> pd.DataFrame:
    if symbol_search and not df.empty:
        return df[df["Symbol"].str.contains(symbol_search, case=False, na=False)]
    return df


# ----------------- TAB 1: Resistance Radar (R1 & R2) -----------------
with tab1:
    st.markdown("### 🔴 Stocks Near or Inside Monthly Resistance (R1 & R2)")
    st.markdown(
        f"Displays stocks within **±{proximity_tol_pct * 100:.2f}%** of Monthly R1 or R2, or currently navigating the upper **R1–R2 Bullish Supply Zone**."
    )

    df_res = df_raw[df_raw["Is_Testing_Resistance"] | (df_raw["Zone_Category"] == "Zone_R1_R2")].copy()
    df_res = apply_symbol_filter(df_res)

    if df_res.empty:
        st.info("No stocks currently testing Monthly R1 or R2 within the selected tolerance.")
    else:
        # Create user friendly display columns
        display_res = pd.DataFrame()
        display_res["Symbol"] = df_res["Symbol"]
        display_res["LTP (₹)"] = df_res["LTP"].map("₹{:,.2f}".format)
        display_res["Chg %"] = df_res["Chg%"].map("{:+.2f}%".format)
        display_res["Macro Zone"] = df_res["Macro_Zone"]
        display_res["Monthly R1 (₹)"] = df_res["Monthly_R1"].map("₹{:,.2f}".format)
        display_res["Dist to R1 %"] = df_res["Dist_R1%"].map("{:+.2f}%".format)
        display_res["Monthly R2 (₹)"] = df_res["Monthly_R2"].map("₹{:,.2f}".format)
        display_res["Dist to R2 %"] = df_res["Dist_R2%"].map("{:+.2f}%".format)
        display_res["Monthly PP (₹)"] = df_res["Monthly_PP"].map("₹{:,.2f}".format)
        display_res["Prev Month High (₹)"] = df_res["Prev_M_High"].map("₹{:,.2f}".format)

        st.dataframe(display_res, use_container_width=True, hide_index=True)

        csv_res = df_res.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Monthly Resistance Watchlist (CSV)",
            data=csv_res,
            file_name=f"monthly_resistance_radar_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_res"
        )


# ----------------- TAB 2: Support Radar (S1 & S2) -----------------
with tab2:
    st.markdown("### 🟢 Stocks Near or Inside Monthly Support (S1 & S2)")
    st.markdown(
        f"Displays stocks within **±{proximity_tol_pct * 100:.2f}%** of Monthly S1 or S2, or currently navigating the lower **S1–S2 Demand Zone**."
    )

    df_sup = df_raw[df_raw["Is_Testing_Support"] | (df_raw["Zone_Category"] == "Zone_S1_S2")].copy()
    df_sup = apply_symbol_filter(df_sup)

    if df_sup.empty:
        st.info("No stocks currently testing Monthly S1 or S2 within the selected tolerance.")
    else:
        display_sup = pd.DataFrame()
        display_sup["Symbol"] = df_sup["Symbol"]
        display_sup["LTP (₹)"] = df_sup["LTP"].map("₹{:,.2f}".format)
        display_sup["Chg %"] = df_sup["Chg%"].map("{:+.2f}%".format)
        display_sup["Macro Zone"] = df_sup["Macro_Zone"]
        display_sup["Monthly S1 (₹)"] = df_sup["Monthly_S1"].map("₹{:,.2f}".format)
        display_sup["Dist to S1 %"] = df_sup["Dist_S1%"].map("{:+.2f}%".format)
        display_sup["Monthly S2 (₹)"] = df_sup["Monthly_S2"].map("₹{:,.2f}".format)
        display_sup["Dist to S2 %"] = df_sup["Dist_S2%"].map("{:+.2f}%".format)
        display_sup["Monthly PP (₹)"] = df_sup["Monthly_PP"].map("₹{:,.2f}".format)
        display_sup["Prev Month Low (₹)"] = df_sup["Prev_M_Low"].map("₹{:,.2f}".format)

        st.dataframe(display_sup, use_container_width=True, hide_index=True)

        csv_sup = df_sup.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Monthly Support Watchlist (CSV)",
            data=csv_sup,
            file_name=f"monthly_support_radar_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_sup"
        )


# ----------------- TAB 3: Universe Macro Levels Matrix -----------------
with tab3:
    st.markdown("### 🗺️ Universe Macro Levels Matrix")
    st.markdown("Comprehensive view of all symbols with their exact Monthly Pivots, current zone, and nearest barrier distance.")

    df_mat = df_raw.copy()

    # Apply Zone filter if selected
    if zone_filter != "All Zones":
        if "Above R2" in zone_filter:
            df_mat = df_mat[df_mat["Zone_Category"] == "Breakout_R2"]
        elif "R1–R2" in zone_filter:
            df_mat = df_mat[df_mat["Zone_Category"] == "Zone_R1_R2"]
        elif "S1–R1" in zone_filter:
            df_mat = df_mat[df_mat["Zone_Category"] == "Zone_Neutral"]
        elif "S1–S2" in zone_filter:
            df_mat = df_mat[df_mat["Zone_Category"] == "Zone_S1_S2"]
        elif "Below S2" in zone_filter:
            df_mat = df_mat[df_mat["Zone_Category"] == "Breakdown_S2"]

    df_mat = apply_symbol_filter(df_mat)

    if df_mat.empty:
        st.info("No stocks match the selected matrix filter.")
    else:
        display_mat = pd.DataFrame()
        display_mat["Symbol"] = df_mat["Symbol"]
        display_mat["LTP (₹)"] = df_mat["LTP"].map("₹{:,.2f}".format)
        display_mat["Chg %"] = df_mat["Chg%"].map("{:+.2f}%".format)
        display_mat["Macro Zone"] = df_mat["Macro_Zone"]
        display_mat["Nearest Level"] = df_mat["Nearest_Level"]
        display_mat["Nearest Dist %"] = df_mat["Nearest_Dist%"].map("{:+.2f}%".format)
        display_mat["Monthly PP (₹)"] = df_mat["Monthly_PP"].map("₹{:,.2f}".format)
        display_mat["Monthly R1 (₹)"] = df_mat["Monthly_R1"].map("₹{:,.2f}".format)
        display_mat["Monthly R2 (₹)"] = df_mat["Monthly_R2"].map("₹{:,.2f}".format)
        display_mat["Monthly S1 (₹)"] = df_mat["Monthly_S1"].map("₹{:,.2f}".format)
        display_mat["Monthly S2 (₹)"] = df_mat["Monthly_S2"].map("₹{:,.2f}".format)

        if include_camarilla and "Monthly_Cam_H3" in df_mat.columns:
            display_mat["Cam H3 (₹)"] = df_mat["Monthly_Cam_H3"].map("₹{:,.2f}".format)
            display_mat["Cam H4 (₹)"] = df_mat["Monthly_Cam_H4"].map("₹{:,.2f}".format)
            display_mat["Cam L3 (₹)"] = df_mat["Monthly_Cam_L3"].map("₹{:,.2f}".format)
            display_mat["Cam L4 (₹)"] = df_mat["Monthly_Cam_L4"].map("₹{:,.2f}".format)

        st.dataframe(display_mat, use_container_width=True, hide_index=True)

        csv_mat = df_mat.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Complete Macro Levels Matrix (CSV)",
            data=csv_mat,
            file_name=f"monthly_macro_matrix_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_mat"
        )


# ----------------- TAB 4: Macro Breakout Radar -----------------
with tab4:
    st.markdown("### ⚡ Macro Range Breakouts & Breakdowns")
    st.markdown("Identifies extreme statistical expansion beyond Monthly R2 (Bullish Macro Breakout) or below Monthly S2 (Bearish Macro Breakdown).")

    df_bo = df_raw[df_raw["Is_Macro_Breakout"] | df_raw["Is_Macro_Breakdown"]].copy()
    df_bo = apply_symbol_filter(df_bo)

    if df_bo.empty:
        st.info("No stocks currently outside the monthly R2/S2 statistical boundaries.")
    else:
        display_bo = pd.DataFrame()
        display_bo["Symbol"] = df_bo["Symbol"]
        display_bo["LTP (₹)"] = df_bo["LTP"].map("₹{:,.2f}".format)
        display_bo["Chg %"] = df_bo["Chg%"].map("{:+.2f}%".format)
        display_bo["Breakout Status"] = df_bo.apply(
            lambda r: "🚀 Macro Bullish Breakout (> R2)" if r["Is_Macro_Breakout"] else "🔻 Macro Bearish Breakdown (< S2)",
            axis=1
        )
        display_bo["Monthly R2 (₹)"] = df_bo["Monthly_R2"].map("₹{:,.2f}".format)
        display_bo["Dist Above R2 %"] = df_bo["Dist_R2%"].map("{:+.2f}%".format)
        display_bo["Monthly S2 (₹)"] = df_bo["Monthly_S2"].map("₹{:,.2f}".format)
        display_bo["Dist Below S2 %"] = df_bo["Dist_S2%"].map("{:+.2f}%".format)
        display_bo["Prev Month High (₹)"] = df_bo["Prev_M_High"].map("₹{:,.2f}".format)
        display_bo["Prev Month Low (₹)"] = df_bo["Prev_M_Low"].map("₹{:,.2f}".format)

        st.dataframe(display_bo, use_container_width=True, hide_index=True)

        csv_bo = df_bo.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Macro Breakout/Breakdown Watchlist (CSV)",
            data=csv_bo,
            file_name=f"monthly_macro_breakouts_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_bo"
        )
