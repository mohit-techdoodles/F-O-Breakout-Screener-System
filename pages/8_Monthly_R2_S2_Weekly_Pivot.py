"""
Multi-Page Screener Module: Monthly R2 / S2 + Weekly Pivot Scanner (Page 8)
File: pages/8_Monthly_R2_S2_Weekly_Pivot.py

Implements:
  1. Setup 1: Last Completed Month Closing >= Last Month MR2 + Current Week Daily Close
              On/Above Current Week Weekly Pivot (within tolerance).
  2. Setup 2: Last Completed Month Closing <= Last Month MS2 (or Broad Touched MS2) +
              Current Week Daily Close On/Above Current Week Weekly Pivot (using Live LTP for active session).
"""

import datetime
import importlib
from typing import Any, List
import pandas as pd
import streamlit as st

from fo_stocks import TOP_30_LIQUID, NIFTY_50, BANK_NIFTY, get_fo_universe
import screener_v2_engine
import mr2_ms2_weekly_pivot_engine
import dual_30w_sma_gatekeeper_engine

importlib.reload(screener_v2_engine)
importlib.reload(mr2_ms2_weekly_pivot_engine)
importlib.reload(dual_30w_sma_gatekeeper_engine)

from screener_v2_engine import fetch_daily_1y_data_v2
from mr2_ms2_weekly_pivot_engine import scan_universe_mr2_ms2_weekly_pivot
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme


def _fmt_inr(val: Any) -> str:
    return f"₹{float(val):,.2f}" if pd.notna(val) else "N/A"


def _fmt_pct(val: Any) -> str:
    return f"{float(val):+.2f}%" if pd.notna(val) else "N/A"


# ----------------- Page Config -----------------
st.set_page_config(
    page_title="Monthly R2/S2 + Weekly Pivot | F&O Screener",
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
        padding: 14px 14px;
        margin-bottom: 14px;
        min-height: 102px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.25);
        text-align: center;
    }
    .metric-lbl {
        font-size: 0.76rem;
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
</style>
""", unsafe_allow_html=True)


# ----------------- Sidebar Controls -----------------
st.sidebar.title("🎯 MR2/S2 + Weekly Pivot")
render_app_launcher_sidebar()

st.sidebar.markdown("---")
st.sidebar.subheader("📋 Universe & Criteria Settings")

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

tol_pct = st.sidebar.slider(
    "Weekly Pivot 'On' Tolerance %",
    min_value=0.00,
    max_value=2.50,
    value=0.50,
    step=0.05,
    help="Tolerance below Weekly Pivot (PP) allowed to count as closing 'on' Weekly PP (`Daily Close >= W-PP * (1 - tol)`). Set 0% for strict `>= W-PP`."
) / 100.0

ms2_mode = st.sidebar.radio(
    "Setup 2 MS2 Condition Mode",
    [
        "Strict: Last Month Closed <= MS2",
        "Broad: Closed <= MS2 or Touched MS2"
    ],
    index=0,
    help="Strict mirrors Setup 1 (Last Month Close <= MS2). Broad also includes stocks that touched/traded <= Last-M or Active MS2."
)

symbol_search = st.sidebar.text_input(
    "🔍 Filter by Symbol",
    value="",
    placeholder="e.g. RELIANCE, TCS, SBIN..."
).strip().upper()

stage0_cfg_mr2 = dual_30w_sma_gatekeeper_engine.render_stage0_sidebar_controls(key_prefix="mr2_stage0")

if st.sidebar.button("🔄 Refresh Data", width="stretch"):
    st.cache_data.clear()
    st.rerun()


# ----------------- Data Ingestion & Evaluation -----------------
@st.cache_data(ttl=180, show_spinner=False)
def get_daily_1y_cached(syms: tuple):
    return fetch_daily_1y_data_v2(list(syms))


ui_theme.render_top_anchor("p8-top-anchor")
_p8_skel = st.empty()
with _p8_skel.container():
    ui_theme.render_skeleton_cards(
        count=4,
        cols=2,
        height_px=84,
        caption=f"Scanning {len(universe_symbols)} F&O stocks for MR2/MS2 & Weekly Pivot conditions...",
    )
daily_cache = get_daily_1y_cached(tuple(universe_symbols))
df_raw = scan_universe_mr2_ms2_weekly_pivot(
    symbols=universe_symbols,
    daily_cache=daily_cache,
    tol_pct=tol_pct,
)
_p8_skel.empty()

if df_raw.empty:
    st.warning("No data returned for the selected universe. Please verify internet connectivity or refresh.")
    st.stop()

if dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg_mr2["primary_regime"]) != "OFF":
    s0_gates_mr2 = dual_30w_sma_gatekeeper_engine.get_or_compute_sector_30w_gates(
        require_slope=stage0_cfg_mr2["require_slope"],
        slope_threshold_pct=stage0_cfg_mr2["slope_threshold_pct"],
    )
    df_raw, s0_stats_mr2 = dual_30w_sma_gatekeeper_engine.filter_dataframe_by_stage0(
        df_raw,
        daily_cache=daily_cache,
        sector_gates=s0_gates_mr2,
        primary_regime=stage0_cfg_mr2["primary_regime"],
        strict_sector_stock_align=stage0_cfg_mr2["strict_align"],
        require_slope=stage0_cfg_mr2["require_slope"],
        slope_threshold_pct=stage0_cfg_mr2["slope_threshold_pct"],
        bypass_30w_early_dist=stage0_cfg_mr2["bypass_early_dist"],
    )
    if df_raw.empty:
        st.warning(
            f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_mr2['primary_regime']}):** "
            "No symbols passed both Sector & Stock 30W SMA criteria. Switch Primary Regime to `Off (Show All Stocks)` in the sidebar to view unfiltered stocks."
        )
        st.stop()
    st.info(
        f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_mr2['primary_regime']}):** "
        f"**{s0_stats_mr2['passed_count']}** / {s0_stats_mr2['input_count']} stocks passed 30W alignment "
        f"(Sector skips: `{s0_stats_mr2['skipped_0a']}`, Stock skips: `{s0_stats_mr2['skipped_0b']}`)."
    )


def _filter_search(df: pd.DataFrame) -> pd.DataFrame:
    if symbol_search and not df.empty:
        return df[df["Symbol"].str.contains(symbol_search, case=False, na=False)].copy()
    return df.copy()


curr_m_lbl = df_raw["Curr_Month_Label"].iloc[0]
last_m_lbl = df_raw["Last_Month_Label"].iloc[0]
prev_m_lbl = df_raw["Prev_Month_Label"].iloc[0]

ui_theme.render_page_header(
    "🎯 Monthly R2 / S2 + Weekly Pivot Scanner",
    subtitle=f"MR2/MS2 from {prev_m_lbl} OHLC • Daily Close / LTP >= Weekly PP (Tol: -{tol_pct * 100:.2f}%)",
    meta_badge=f"{curr_m_lbl} (Ref: {last_m_lbl})",
)

use_broad_s2 = ms2_mode.startswith("Broad")
s2_col = "Is_Setup2_Broad" if use_broad_s2 else "Is_Setup2_Strict"

_p8_dir_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_cfg_mr2["primary_regime"])
df_s1 = pd.DataFrame() if _p8_dir_bias == "BEAR" else _filter_search(df_raw[df_raw["Is_Setup1_Match"] == True])
df_s2 = pd.DataFrame() if _p8_dir_bias == "BEAR" else _filter_search(df_raw[df_raw[s2_col] == True])
mr2_close_cnt = int((df_raw["Is_Last_M_MR2_Close"] == True).sum())
ms2_qual_cnt = int((df_raw["Is_MS2_Broad" if use_broad_s2 else "Is_Last_M_MS2_Close"] == True).sum())
if _p8_dir_bias == "BEAR":
    st.info(
        "🛡️ **Hidden under Stage 0 (`Bearish < 30W SMA`):** Both MR2 + Weekly PP Continuation and MS2 + Weekly PP Reclaim "
        "require `Daily Close >= Weekly Pivot (PP)` (Bullish setup). Switch Primary Regime to `Bullish > 30W SMA`, `Both`, or `Off` to view them."
    )


# ----------------- Top Summary KPIs (Responsive Bento Grid) -----------------
ui_theme.render_bento_kpi_grid(
    [
        {"label": "Total Scanned", "value": len(df_raw), "color": "#60A5FA"},
        {"label": "Setup 1: MR2 + Daily >= W-PP", "value": len(df_s1), "color": "#10B981"},
        {"label": "Setup 2: MS2 + Daily >= W-PP", "value": len(df_s2), "color": "#F59E0B"},
        {"label": f"{last_m_lbl} MR2 / MS2 Base", "value": f"{mr2_close_cnt} / {ms2_qual_cnt}", "color": "#A78BFA"},
    ],
    desktop_cols=4,
    mobile_cols=2,
    margin_bottom="14px",
)


# ----------------- Progressive Switcher & Mobile View Mode -----------------
p8_view_mode = st.selectbox(
    "Table / Mobile View",
    options=["📊 Full Table", "📋 Compact (6 Cols)", "📱 Signal Cards"],
    index=0,
    key="p8_view_mode",
)
_p8_sections = [
    f"🚀 Setup 1: MR2 + Daily Close >= Weekly PP ({len(df_s1)})",
    f"🔄 Setup 2: MS2 + Daily Close >= Weekly PP ({len(df_s2)})",
]
_p8_active = st.segmented_control(
    "Monthly R2/S2 Setup View",
    options=_p8_sections,
    default=_p8_sections[0],
    required=True,
    key="p8_main_seg",
    label_visibility="collapsed",
) or _p8_sections[0]

if _p8_active == _p8_sections[0]:
    st.markdown(f"### 🚀 Setup 1: {last_m_lbl} MR2 Close + Current Week Daily Close On/Above Weekly PP")
    st.markdown(
        f"Qualifies stocks whose **{last_m_lbl} Closing** was **at or above `Last-M MR2`**, "
        f"AND where **any trading day's Daily Close (or Live LTP) in the current week** finished **on or above `Weekly Pivot (PP)`** "
        f"(`>= W-PP` with `-{tol_pct * 100:.2f}%` 'on' buffer)."
    )

    if df_s1.empty:
        st.info(f"⚪ No stocks currently satisfy both **{last_m_lbl} Close >= MR2** and **Current Week Daily Close >= Weekly PP**.")
    else:
        disp_s1 = pd.DataFrame()
        disp_s1["Symbol"] = df_s1["Symbol"]
        disp_s1["LTP (₹)"] = df_s1["LTP"].map(_fmt_inr)
        disp_s1["Chg %"] = df_s1["Chg%"].map(_fmt_pct)
        disp_s1[f"{last_m_lbl} Close (₹)"] = df_s1["Last_M_Close"].map(_fmt_inr)
        disp_s1[f"{last_m_lbl} MR2 (₹)"] = df_s1["Last_M_MR2"].map(_fmt_inr)
        disp_s1["Qualifying Date"] = df_s1["Setup1_Touch_Date"]
        disp_s1["Close Source"] = df_s1["Setup1_Close_Source"]
        disp_s1["Weekly Pivot PP (₹)"] = df_s1["Setup1_Weekly_PP"].map(_fmt_inr)
        disp_s1["Daily Close / Live (₹)"] = df_s1["Setup1_Daily_Close"].map(_fmt_inr)
        disp_s1["Close vs W-PP %"] = df_s1["Setup1_Dist_WPP%"].map(_fmt_pct)
        disp_s1["Current Week"] = df_s1["Setup1_Week_Label"]
        disp_s1 = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            disp_s1, source_df=df_s1, currency="₹", preformatted=True,
        )

        if p8_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(df_s1, max_cards=25)
        elif p8_view_mode == "📋 Compact (6 Cols)":
            _c1 = [c for c in ["Symbol", "LTP (₹)", "Chg %", "30W Regime", "Weekly Pivot PP (₹)", "Close vs W-PP %"] if c in disp_s1.columns]
            st.dataframe(disp_s1[_c1], width="stretch", hide_index=True)
        else:
            st.dataframe(disp_s1, width="stretch", hide_index=True)

        st.download_button(
            label="📥 Export Setup 1 (MR2 + Daily Close >= Weekly PP) CSV",
            data=disp_s1.to_csv(index=False).encode("utf-8"),
            file_name=f"setup1_mr2_daily_close_weekly_pivot_{datetime.date.today()}.csv",
            mime="text/csv",
            key="dl_setup1_csv",
        )

    with st.expander(f"🔎 Diagnostic: Stocks That Closed >= MR2 in {last_m_lbl} ({mr2_close_cnt} Stocks)", expanded=False):
        df_mr2_all = _filter_search(df_raw[df_raw["Is_Last_M_MR2_Close"] == True])
        if df_mr2_all.empty:
            st.caption(f"No stocks closed >= {last_m_lbl} MR2 in the selected universe.")
        else:
            d_mr2 = pd.DataFrame({
                "Symbol": df_mr2_all["Symbol"],
                "LTP (₹)": df_mr2_all["LTP"].map(_fmt_inr),
                f"{last_m_lbl} Close (₹)": df_mr2_all["Last_M_Close"].map(_fmt_inr),
                f"{last_m_lbl} MR2 (₹)": df_mr2_all["Last_M_MR2"].map(_fmt_inr),
                "Active Weekly PP (₹)": df_mr2_all["Curr_Weekly_PP"].map(_fmt_inr),
                "Daily Close >= W-PP This Week?": df_mr2_all["Is_Curr_W_WPP_Daily_Match"].map(lambda x: "✅ Yes" if x else "⏳ Below W-PP"),
            })
            d_mr2 = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                d_mr2, source_df=df_mr2_all, currency="₹", preformatted=True,
            )
            st.dataframe(d_mr2, width="stretch", hide_index=True)

else:
    st.markdown(f"### 🔄 Setup 2: {last_m_lbl} MS2 + Current Week Daily Close On/Above Weekly PP")
    st.markdown(
        f"Qualifies stocks matching the **Monthly S2 (`MS2`)** condition ({'Closed <= Last-M MS2' if not use_broad_s2 else 'Closed or Touched MS2'}), "
        f"AND where **any trading day's Daily Close (or Live LTP) in the current week** finished **on or above `Weekly Pivot (PP)`** "
        f"(`>= W-PP` with `-{tol_pct * 100:.2f}%` 'on' buffer)."
    )

    if df_s2.empty:
        st.info(f"⚪ No stocks currently satisfy both the **MS2 Condition** and **Current Week Daily Close >= Weekly PP**.")
    else:
        disp_s2 = pd.DataFrame()
        disp_s2["Symbol"] = df_s2["Symbol"]
        disp_s2["LTP (₹)"] = df_s2["LTP"].map(_fmt_inr)
        disp_s2["Chg %"] = df_s2["Chg%"].map(_fmt_pct)
        disp_s2["MS2 Match Type"] = df_s2["MS2_Trigger_Reason"]
        disp_s2[f"{last_m_lbl} Close (₹)"] = df_s2["Last_M_Close"].map(_fmt_inr)
        disp_s2[f"{last_m_lbl} MS2 (₹)"] = df_s2["Last_M_MS2"].map(_fmt_inr)
        disp_s2["Qualifying Date"] = df_s2["Setup2_Match_Date"]
        disp_s2["Close Source"] = df_s2["Setup2_Close_Source"]
        disp_s2["Weekly Pivot PP (₹)"] = df_s2["Setup2_Weekly_PP"].map(_fmt_inr)
        disp_s2["Daily Close / Live (₹)"] = df_s2["Setup2_Week_Close"].map(_fmt_inr)
        disp_s2["Close vs W-PP %"] = df_s2["Setup2_Dist_WPP%"].map(_fmt_pct)
        disp_s2["Current Week"] = df_s2["Setup2_Week_Label"]
        disp_s2 = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            disp_s2, source_df=df_s2, currency="₹", preformatted=True,
        )

        if p8_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(df_s2, max_cards=25)
        elif p8_view_mode == "📋 Compact (6 Cols)":
            _c2 = [c for c in ["Symbol", "LTP (₹)", "Chg %", "30W Regime", "MS2 Match Type", "Weekly Pivot PP (₹)"] if c in disp_s2.columns]
            st.dataframe(disp_s2[_c2], width="stretch", hide_index=True)
        else:
            st.dataframe(disp_s2, width="stretch", hide_index=True)

        st.download_button(
            label="📥 Export Setup 2 (MS2 + Daily Close >= Weekly PP) CSV",
            data=disp_s2.to_csv(index=False).encode("utf-8"),
            file_name=f"setup2_ms2_daily_close_weekly_pivot_{datetime.date.today()}.csv",
            mime="text/csv",
            key="dl_setup2_csv",
        )

    with st.expander(f"🔎 Diagnostic: Stocks Qualifying MS2 Condition ({ms2_qual_cnt} Stocks)", expanded=False):
        ms2_flag_col = "Is_MS2_Broad" if use_broad_s2 else "Is_Last_M_MS2_Close"
        df_ms2_all = _filter_search(df_raw[df_raw[ms2_flag_col] == True])
        if df_ms2_all.empty:
            st.caption(f"No stocks matched MS2 in the selected mode/universe.")
        else:
            d_ms2 = pd.DataFrame({
                "Symbol": df_ms2_all["Symbol"],
                "LTP (₹)": df_ms2_all["LTP"].map(_fmt_inr),
                "MS2 Condition": df_ms2_all["MS2_Trigger_Reason"],
                f"{last_m_lbl} Close (₹)": df_ms2_all["Last_M_Close"].map(_fmt_inr),
                f"{last_m_lbl} MS2 (₹)": df_ms2_all["Last_M_MS2"].map(_fmt_inr),
                "Active Weekly PP (₹)": df_ms2_all["Curr_Weekly_PP"].map(_fmt_inr),
                "Daily Close >= W-PP This Week?": df_ms2_all["Is_Curr_W_WPP_Daily_Match"].map(lambda x: "✅ Yes" if x else "⏳ Below W-PP"),
            })
            d_ms2 = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                d_ms2, source_df=df_ms2_all, currency="₹", preformatted=True,
            )
            st.dataframe(d_ms2, width="stretch", hide_index=True)

ui_theme.render_mobile_back_to_top_fab("p8-top-anchor", label="↑ Top")
