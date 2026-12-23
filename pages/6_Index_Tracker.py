"""
Multi-Page Screener Module: Full Index & Sector Command Center
File: pages/6_Index_Tracker.py

Option 1 (Full Index Command Center):
  - Verified NSE Broad Indices (Nifty 50, Bank Nifty, FinNifty, Nifty Next 50,
    Nifty 100, Nifty 500, Midcap 50, Midcap 150, India VIX) & All 14 Sectoral Indices.
  - Multi-Timeframe Performance (1D%, 1W%, 1M%, 3M%, 1Y%, 52W High Dist%)
  - 20/50/100/200 EMAs, Trend Alignment, RSI(14), ATR(14)%
  - Daily, Weekly, and Monthly Floor Pivots (PP, R1, R2, S1, S2) + Camarilla toggle
  - 30-Day Swing Fibonacci Retracements (0.382/0.500/0.618) & Option 1 Extensions (1.272/1.618)
  - Interactive Candlestick Chart supporting 15m, 1H, Daily, and Weekly timeframes
  - Multi-Index Normalized Performance Comparison & Synced 4-Quadrant Rotation Status
"""

import datetime
import importlib
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import index_tracker_engine
import sector_rotation_engine
import dual_30w_sma_gatekeeper_engine

importlib.reload(index_tracker_engine)
importlib.reload(sector_rotation_engine)
importlib.reload(dual_30w_sma_gatekeeper_engine)

from index_tracker_engine import (
    INDEX_UNIVERSE_CONFIG,
    fetch_all_indices_ohlcv,
    fetch_index_chart_ohlc,
    build_index_command_center_snapshot,
)
from sector_rotation_engine import RotationConfig, run_sector_rotation_pipeline
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme


def _fmt_num(val: Any) -> str:
    return f"{float(val):,.2f}" if pd.notna(val) else "N/A"


def _fmt_pct(val: Any) -> str:
    return f"{float(val):+.2f}%" if pd.notna(val) else "N/A"


# ----------------- Page Configuration -----------------
st.set_page_config(
    page_title="Index & Sector Command Center | F&O Screener",
    page_icon="📈",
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
        padding: 12px 14px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.25);
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-lbl {
        font-size: 0.74rem;
        color: #848E9C;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.4px;
    }
    .metric-val {
        font-size: 1.42rem;
        font-weight: 800;
        margin-top: 3px;
        color: #EAECEF;
    }
    .metric-sub {
        font-size: 0.76rem;
        font-weight: 600;
        margin-top: 2px;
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
st.sidebar.title("📈 Index Command Center")
render_app_launcher_sidebar()

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Filter & Display Settings")

group_choice = st.sidebar.selectbox(
    "Filter Index Category",
    [
        "All Indices & Sectors (21)",
        "Broad Market & Benchmarks Only (9)",
        "Sectoral Indices Only (14)"
    ],
    index=0
)

include_camarilla = st.sidebar.checkbox(
    "Include Camarilla Levels (H3, H4, L3, L4)",
    value=False,
    help="Adds Camarilla boundary levels to the Pivot & Fibonacci matrix."
)

p6_compact_charts = st.sidebar.toggle(
    "📱 Compact Charts",
    value=False,
    key="p6_compact_charts",
    help="Mobile-friendly chart height & touch-safe zoom without floating Plotly toolbar.",
)

trend_filter = st.sidebar.selectbox(
    "Filter by EMA Trend Alignment",
    [
        "All Trends",
        "🚀 Strong Uptrend (4/4 EMAs)",
        "Bullish Only (3/4 or 4/4 EMAs)",
        "Bearish / Weak (0/4 or 1/4 EMAs)"
    ],
    index=0
)

search_idx = st.sidebar.text_input(
    "🔍 Search Index or Sector",
    value="",
    placeholder="e.g. Nifty, Bank, IT, Midcap..."
).strip().upper()

if st.sidebar.button("🔄 Refresh Index Data", width="stretch"):
    st.cache_data.clear()
    st.rerun()


# ----------------- Cached Data Ingestion -----------------
@st.cache_data(ttl=900, show_spinner=False)
def get_index_snapshot_cached():
    ohlc_map = fetch_all_indices_ohlcv(period="2y")
    snap_df, _ = build_index_command_center_snapshot(ohlc_map=ohlc_map)
    return snap_df, ohlc_map


@st.cache_data(ttl=300, show_spinner=False)
def get_chart_ohlc_cached(idx_key: str, tf_choice: str) -> pd.DataFrame:
    return fetch_index_chart_ohlc(idx_key, tf_choice)


@st.cache_data(ttl=1800, show_spinner=False)
def get_quadrant_rotation_cached():
    return run_sector_rotation_pipeline(
        cfg=RotationConfig(),
        period="1y",
        include_extended_sectors=True,
        use_parquet_cache=True,
    )


_p6_skel = st.empty()
with _p6_skel.container():
    ui_theme.render_skeleton_cards(
        count=6,
        cols=3,
        height_px=86,
        caption="Synchronizing live OHLCV history across Nifty Broad Indices & all 14 Sectors...",
    )
df_snap, ohlc_2y_map = get_index_snapshot_cached()
_p6_skel.empty()

if df_snap.empty:
    st.warning("Unable to retrieve NSE Index data. Please verify internet connectivity and retry.")
    st.stop()


# ----------------- Header -----------------
ui_theme.render_top_anchor("p6-top-anchor")
last_sess = df_snap["Last_Session"].iloc[0] if "Last_Session" in df_snap.columns else "Latest"
st.markdown("## 📈 NSE Index & Sector Command Center")
st.markdown(
    f"Unified market overview tracking **9 Broad Benchmark Indices** and **14 Sectoral Indices** | "
    f"**Latest Session:** `{last_sess}` | Multi-Timeframe Performance, `20/50/100/200 EMAs`, `RSI(14)`, "
    f"**Daily / Weekly / Monthly Pivots**, and **Fibonacci Levels**."
)


# ----------------- Top Market Pulse Ribbon (6 Key Anchors — Bento Grid) -----------------
pulse_keys = [
    ("NIFTY_50", "Nifty 50"),
    ("NIFTY_BANK", "Bank Nifty"),
    ("NIFTY_FIN_SERVICE", "FinNifty"),
    ("NIFTY_MIDCAP_150", "Midcap 150"),
    ("NIFTY_500", "Nifty 500"),
    ("INDIA_VIX", "India VIX"),
]

snap_lookup = {r["Index_Key"]: r for _, r in df_snap.iterrows()}
pulse_cards = []
for p_key, p_lbl in pulse_keys:
    r_info = snap_lookup.get(p_key)
    if r_info is not None:
        val = r_info["LTP"]
        chg = r_info["1D%"]
        ema_sc = r_info["EMA_Score"]
        rsi_v = r_info["RSI_14"]
        is_vix = (p_key == "INDIA_VIX")
        chg_color = ("#FF5252" if chg > 0 else "#00E676") if is_vix else ("#00E676" if chg >= 0 else "#FF5252")
        sub_txt = f"{chg:+.2f}% • EMA {ema_sc}" + (f" • RSI {rsi_v:.1f}" if pd.notna(rsi_v) else "")
        pulse_cards.append({
            "label": p_lbl,
            "value": f"{val:,.2f}",
            "color": chg_color,
            "sub": sub_txt,
        })
ui_theme.render_bento_kpi_grid(pulse_cards, desktop_cols=6, mobile_cols=2, margin_bottom="12px")


# ----------------- Filtering -----------------
df_filtered = df_snap.copy()
if group_choice.startswith("Broad Market"):
    df_filtered = df_filtered[df_filtered["Is_Broad"] == True]
elif group_choice.startswith("Sectoral"):
    df_filtered = df_filtered[df_filtered["Is_Sector"] == True]

if trend_filter == "🚀 Strong Uptrend (4/4 EMAs)":
    df_filtered = df_filtered[df_filtered["EMA_Score"] == "4/4"]
elif trend_filter == "Bullish Only (3/4 or 4/4 EMAs)":
    df_filtered = df_filtered[df_filtered["EMA_Score"].isin(["4/4", "3/4"])]
elif trend_filter == "Bearish / Weak (0/4 or 1/4 EMAs)":
    df_filtered = df_filtered[df_filtered["EMA_Score"].isin(["0/4", "1/4"])]

if search_idx:
    df_filtered = df_filtered[
        df_filtered["Index_Name"].str.upper().str.contains(search_idx, na=False)
        | df_filtered["Feed_Symbol"].str.upper().str.contains(search_idx, na=False)
    ]

df_filtered = df_filtered.reset_index(drop=True)


def _render_quadrant_rotation_tab():
    """Renders the 4-Quadrant Sector Rotation (RRG) KPIs, trailing-tail map, and table."""
    st.markdown("### 🔄 4-Quadrant Sector Rotation (RRG vs Nifty 500 / 750 Proxy)")
    st.caption(
        "Automatically computes 4-Quadrant RS-Ratio & RS-Momentum across all 14 Sectors "
        "(Leading, Improving, Weakening, Lagging) synced with daily parquet cache."
    )
    _rot_skel = st.empty()
    with _rot_skel.container():
        ui_theme.render_skeleton_cards(
            count=4,
            cols=2,
            height_px=82,
            caption="Loading 4-Quadrant Sector Rotation & Internal Breadth...",
        )
    try:
        rot_res = get_quadrant_rotation_cached()
        rot_summary_df = rot_res.get("summary_df", pd.DataFrame())
        rot_history = rot_res.get("history_dict", {})
    except Exception as e:
        rot_summary_df = pd.DataFrame()
        rot_history = {}
        st.warning(f"4-Quadrant Rotation data temporarily unavailable: {e}")
    _rot_skel.empty()

    if rot_summary_df is None or rot_summary_df.empty:
        st.info("No 4-Quadrant Sector Rotation data available right now.")
        return

    q_counts = rot_summary_df["Quadrant"].value_counts().to_dict()
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "🌱 Improving", "value": q_counts.get("Improving", 0), "color": "#29B6F6", "sub": "Early Accumulation"},
            {"label": "🚀 Leading", "value": q_counts.get("Leading", 0), "color": "#00E676", "sub": "Markup / Expansion"},
            {"label": "⚠️ Weakening", "value": q_counts.get("Weakening", 0), "color": "#FFD54F", "sub": "Early Distribution"},
            {"label": "🔻 Lagging", "value": q_counts.get("Lagging", 0), "color": "#FF5252", "sub": "Markdown / Weak"},
        ],
        desktop_cols=4,
        mobile_cols=2,
        margin_bottom="12px",
    )

    ratio_hist = rot_history.get("ratio", pd.DataFrame()) if isinstance(rot_history, dict) else pd.DataFrame()
    mom_hist = rot_history.get("momentum", pd.DataFrame()) if isinstance(rot_history, dict) else pd.DataFrame()
    if not ratio_hist.empty and not mom_hist.empty:
        tail_ratio = ratio_hist.tail(5)
        tail_mom = mom_hist.tail(5)
        all_x = tail_ratio.values.flatten()
        all_y = tail_mom.values.flatten()
        all_x = all_x[~np.isnan(all_x)]
        all_y = all_y[~np.isnan(all_y)]
        pad_x = max(5.0, float(np.max(np.abs(all_x - 100.0))) + 2.0) if len(all_x) else 10.0
        pad_y = max(5.0, float(np.max(np.abs(all_y - 100.0))) + 2.0) if len(all_y) else 10.0
        x_min, x_max = 100.0 - pad_x, 100.0 + pad_x
        y_min, y_max = 100.0 - pad_y, 100.0 + pad_y

        fig_rrg = go.Figure()
        fig_rrg.add_shape(type="rect", x0=100, y0=100, x1=x_max, y1=y_max, fillcolor="rgba(0, 230, 118, 0.08)", line_width=0, layer="below")
        fig_rrg.add_shape(type="rect", x0=x_min, y0=100, x1=100, y1=y_max, fillcolor="rgba(41, 182, 246, 0.08)", line_width=0, layer="below")
        fig_rrg.add_shape(type="rect", x0=100, y0=y_min, x1=x_max, y1=100, fillcolor="rgba(255, 213, 79, 0.08)", line_width=0, layer="below")
        fig_rrg.add_shape(type="rect", x0=x_min, y0=y_min, x1=100, y1=100, fillcolor="rgba(255, 82, 82, 0.08)", line_width=0, layer="below")
        fig_rrg.add_vline(x=100.0, line_width=1.5, line_dash="dash", line_color="#94A3B8")
        fig_rrg.add_hline(y=100.0, line_width=1.5, line_dash="dash", line_color="#94A3B8")
        fig_rrg.add_annotation(x=x_max - 0.5, y=y_max - 0.5, text="<b>LEADING</b>", showarrow=False, xanchor="right", yanchor="top", font=dict(color="#00E676", size=12))
        fig_rrg.add_annotation(x=x_min + 0.5, y=y_max - 0.5, text="<b>IMPROVING</b>", showarrow=False, xanchor="left", yanchor="top", font=dict(color="#29B6F6", size=12))
        fig_rrg.add_annotation(x=x_max - 0.5, y=y_min + 0.5, text="<b>WEAKENING</b>", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#FFD54F", size=12))
        fig_rrg.add_annotation(x=x_min + 0.5, y=y_min + 0.5, text="<b>LAGGING</b>", showarrow=False, xanchor="left", yanchor="bottom", font=dict(color="#FF5252", size=12))

        quad_color_map = {"Leading": "#00E676", "Improving": "#29B6F6", "Weakening": "#FFD54F", "Lagging": "#FF5252"}
        for _, s_row in rot_summary_df.iterrows():
            sec_key = s_row["Sector_Key"]
            if sec_key not in tail_ratio.columns or sec_key not in tail_mom.columns:
                continue
            xs = tail_ratio[sec_key].dropna()
            ys = tail_mom[sec_key].loc[xs.index].dropna()
            common_idx = xs.index.intersection(ys.index)
            if len(common_idx) == 0:
                continue
            xs, ys = xs.loc[common_idx], ys.loc[common_idx]
            c_hex = quad_color_map.get(s_row["Quadrant"], "#EAECEF")
            short_lbl = s_row["Sector_Name"].replace("Nifty ", "").replace(" (F&O Proxy)", "*")
            fig_rrg.add_trace(go.Scatter(
                x=xs.values, y=ys.values, mode="lines+markers",
                line=dict(color=c_hex, width=2), marker=dict(size=5, color=c_hex, opacity=0.7),
                showlegend=False,
            ))
            fig_rrg.add_trace(go.Scatter(
                x=[float(xs.iloc[-1])], y=[float(ys.iloc[-1])], mode="markers+text",
                text=[short_lbl], textposition="top center",
                textfont=dict(color=c_hex, size=11),
                marker=dict(size=11, color=c_hex, line=dict(width=1.5, color="#0E1117")),
                hovertemplate=(
                    f"<b>{s_row['Sector_Name']}</b><br>"
                    f"Quadrant: {s_row['Quadrant']}<br>"
                    f"RS-Ratio: {s_row['RS_Ratio']:.2f} | RS-Mom: {s_row['RS_Momentum']:.2f}<br>"
                    f"Breadth (>20 EMA): {s_row.get('Breadth_%', 0.0):.1f}%<extra></extra>"
                ),
                showlegend=False,
            ))
        fig_rrg.update_layout(
            title="4-Quadrant Sector Rotation Map (5-Day Trailing Tails)",
            xaxis_title="RS-Ratio (>100 Outperforming)",
            yaxis_title="RS-Momentum (>100 Accelerating)",
            xaxis=dict(range=[x_min, x_max], zeroline=False, gridcolor="#1E222D"),
            yaxis=dict(range=[y_min, y_max], zeroline=False, gridcolor="#1E222D"),
            template="plotly_dark", height=390 if p6_compact_charts else 540, margin=dict(l=20, r=16, t=44, b=28) if p6_compact_charts else dict(l=35, r=25, t=48, b=35),
        )
        st.plotly_chart(fig_rrg, width="stretch", config=ui_theme.get_mobile_chart_config(p6_compact_charts))

    rot_cols = [
        c for c in [
            "Momentum_Rank", "Sector_Name", "Sector_30W_Regime", "Sector_30W_SMA", "30W_SMA_Status",
            "Quadrant", "Stage0_Matrix_Verdict", "Institutional_Phase",
            "RS_Ratio", "RS_Momentum", "Rank_Delta", "Breadth_%", "Gatekeeper_Status", "Swing_Action"
        ] if c in rot_summary_df.columns
    ]
    st.dataframe(rot_summary_df[rot_cols], width="stretch", hide_index=True)

    st.download_button(
        label="📥 Export 4-Quadrant Sector Rotation CSV",
        data=rot_summary_df[rot_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"index_4quadrant_rotation_{datetime.date.today()}.csv",
        mime="text/csv",
        key="dl_idx_4q_rot",
    )


# ----------------- Progressive Section Switcher -----------------
_p6_sections = [
    "📊 Part I: Performance, EMAs & Momentum",
    "🔄 Part II: 4-Quadrant Sector Rotation",
    "🎯 Part III: Daily / Weekly / Monthly Pivots & Fib",
    "📈 Part IV: Interactive Index Chart (15m / 1H / 1D / 1W)",
    "📉 Part V: Relative Performance Leaderboard",
]
_p6_active = st.segmented_control(
    "Index Command Center View",
    options=_p6_sections,
    default=_p6_sections[0],
    required=True,
    key="p6_main_seg",
    label_visibility="collapsed",
) or _p6_sections[0]


# ----------------- TAB 1: Performance, EMAs & Momentum -----------------
if _p6_active == _p6_sections[0]:
    st.markdown("### 📊 Multi-Timeframe Returns, Trend EMAs & Technical Momentum")
    if df_filtered.empty:
        st.info("No indices match your current filter selection.")
    else:
        disp_perf = pd.DataFrame()
        disp_perf["Index / Sector"] = df_filtered["Index_Name"]
        disp_perf["Category"] = df_filtered["Group"]
        disp_perf["Spot Close"] = df_filtered["LTP"].map(_fmt_num)
        disp_perf["From 52W High %"] = df_filtered["Dist_52W_High%"].map(_fmt_pct)
        disp_perf["EMA Score"] = df_filtered["EMA_Score"]
        disp_perf["Trend Bias"] = df_filtered["Trend_Bias"]
        disp_perf["RSI (14)"] = df_filtered["RSI_14"].map(lambda x: f"{x:.1f}" if pd.notna(x) else "N/A")
        disp_perf["ATR %"] = df_filtered["ATR%"].map(lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A")
        disp_perf["20 EMA"] = df_filtered["EMA_20"].map(_fmt_num)
        disp_perf["50 EMA"] = df_filtered["EMA_50"].map(_fmt_num)
        disp_perf["100 EMA"] = df_filtered["EMA_100"].map(_fmt_num)
        disp_perf["200 EMA"] = df_filtered["EMA_200"].map(_fmt_num)
        disp_perf = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            disp_perf,
            source_df=df_filtered,
            currency="",
            index_mode=True,
            preformatted=True,
        )

        st.dataframe(
            disp_perf,
            width="stretch",
            height=min(620, 60 + len(disp_perf) * 35),
            hide_index=True
        )

        st.download_button(
            label="📥 Export Index Performance & EMA Matrix (CSV)",
            data=df_filtered.to_csv(index=False).encode("utf-8"),
            file_name=f"index_performance_matrix_{datetime.date.today()}.csv",
            mime="text/csv",
            key="dl_idx_perf"
        )


# ----------------- TAB 2: 4-Quadrant Sector Rotation -----------------
elif _p6_active == _p6_sections[1]:
    _render_quadrant_rotation_tab()


# ----------------- TAB 3: Multi-Timeframe Pivots & Fibonacci -----------------
elif _p6_active == _p6_sections[2]:
    st.markdown("### 🎯 Daily, Weekly & Monthly Floor Pivots + Swing Fibonacci Levels")
    piv_tf = st.radio(
        "Select Pivot Horizon to Display:",
        ["Weekly Pivots", "Monthly Pivots", "Daily Pivots", "Combined Key Anchors (D/W/M + Fib)"],
        horizontal=True
    )

    if df_filtered.empty:
        st.info("No indices match your current filter selection.")
    else:
        disp_piv = pd.DataFrame()
        disp_piv["Index / Sector"] = df_filtered["Index_Name"]
        disp_piv["LTP"] = df_filtered["LTP"].map(_fmt_num)

        if piv_tf in ("Daily Pivots", "Weekly Pivots", "Monthly Pivots"):
            pref = "D_" if piv_tf.startswith("Daily") else ("W_" if piv_tf.startswith("Weekly") else "M_")
            lbl_short = piv_tf.split()[0]
            disp_piv[f"{lbl_short} PP"] = df_filtered[f"{pref}PP"].map(_fmt_num)
            disp_piv[f"{lbl_short} R1"] = df_filtered[f"{pref}R1"].map(_fmt_num)
            disp_piv[f"{lbl_short} R2"] = df_filtered[f"{pref}R2"].map(_fmt_num)
            disp_piv[f"{lbl_short} S1"] = df_filtered[f"{pref}S1"].map(_fmt_num)
            disp_piv[f"{lbl_short} S2"] = df_filtered[f"{pref}S2"].map(_fmt_num)
            if include_camarilla:
                disp_piv[f"{lbl_short} Cam H3"] = df_filtered[f"{pref}Cam_H3"].map(_fmt_num)
                disp_piv[f"{lbl_short} Cam H4"] = df_filtered[f"{pref}Cam_H4"].map(_fmt_num)
                disp_piv[f"{lbl_short} Cam L3"] = df_filtered[f"{pref}Cam_L3"].map(_fmt_num)
                disp_piv[f"{lbl_short} Cam L4"] = df_filtered[f"{pref}Cam_L4"].map(_fmt_num)
        else:
            disp_piv["Daily PP"] = df_filtered["D_PP"].map(_fmt_num)
            disp_piv["Weekly PP"] = df_filtered["W_PP"].map(_fmt_num)
            disp_piv["Weekly R1"] = df_filtered["W_R1"].map(_fmt_num)
            disp_piv["Weekly S1"] = df_filtered["W_S1"].map(_fmt_num)
            disp_piv["Monthly PP"] = df_filtered["M_PP"].map(_fmt_num)
            disp_piv["Monthly R1"] = df_filtered["M_R1"].map(_fmt_num)
            disp_piv["Monthly S1"] = df_filtered["M_S1"].map(_fmt_num)

        # Append Fibonacci Retracement & Extensions
        disp_piv["30D Swing"] = df_filtered["Swing_Type"]
        disp_piv["Fib 0.382"] = df_filtered["Fib_0382"].map(_fmt_num)
        disp_piv["Fib 0.500"] = df_filtered["Fib_0500"].map(_fmt_num)
        disp_piv["Fib 0.618"] = df_filtered["Fib_0618"].map(_fmt_num)
        disp_piv["Fib Ext 1.272"] = df_filtered["Fib_Ext_1272"].map(_fmt_num)
        disp_piv["Fib Ext 1.618"] = df_filtered["Fib_Ext_1618"].map(_fmt_num)
        disp_piv = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            disp_piv,
            source_df=df_filtered,
            currency="",
            index_mode=True,
            preformatted=True,
        )

        st.dataframe(
            disp_piv,
            width="stretch",
            height=min(620, 60 + len(disp_piv) * 35),
            hide_index=True
        )

        st.download_button(
            label="📥 Export Index Pivots & Fibonacci Matrix (CSV)",
            data=disp_piv.to_csv(index=False).encode("utf-8"),
            file_name=f"index_pivots_fibonacci_{datetime.date.today()}.csv",
            mime="text/csv",
            key="dl_idx_piv"
        )


# ----------------- TAB 4: Interactive Index Candlestick Chart -----------------
elif _p6_active == _p6_sections[3]:
    st.markdown("### 📈 Interactive Multi-Timeframe Index Chart (15m / 1H / Daily / Weekly)")
    st.caption("Yahoo Finance index feeds omit exchange volume; chart overlays Price Action, EMAs, Pivots, and Fibonacci levels cleanly.")

    c_ch1, c_ch2, c_ch3 = st.columns([2, 1.5, 2.5])
    all_keys = df_snap["Index_Key"].tolist()
    name_by_key = {r["Index_Key"]: r["Index_Name"] for _, r in df_snap.iterrows()}

    with c_ch1:
        chart_idx_key = st.selectbox(
            "Select Index / Sector:",
            options=all_keys,
            format_func=lambda k: f"{name_by_key.get(k, k)} ({INDEX_UNIVERSE_CONFIG[k]['feed_symbol']})",
            index=0
        )
    with c_ch2:
        chart_tf = st.selectbox(
            "Candle Timeframe:",
            ["Daily (1 Year)", "1H (1 Month)", "15m (5 Days)", "Weekly (2 Years)"],
            index=0
        )
    with c_ch3:
        overlay_piv_mode = st.selectbox(
            "Pivot Lines Overlay:",
            ["Weekly Pivots (PP, R1, S1)", "Monthly Pivots (PP, R1, S1)", "Daily Pivots (PP, R1, S1)", "None"],
            index=0
        )

    co1, co2, co3 = st.columns(3)
    show_emas = co1.checkbox("Show 20 / 50 / 200 EMAs", value=True)
    show_fibs = co2.checkbox("Show 30D Swing Fibs (0.500 / 0.618 / 1.272)", value=True)
    show_r2s2 = co3.checkbox("Include R2 / S2 Pivot Boundaries", value=False)

    df_chart = get_chart_ohlc_cached(chart_idx_key, chart_tf)
    idx_meta_row = snap_lookup.get(chart_idx_key)

    if df_chart.empty:
        st.warning(f"No intraday/historical candles returned for {name_by_key.get(chart_idx_key, chart_idx_key)} on {chart_tf}.")
    else:
        fig_idx = go.Figure()
        fig_idx.add_trace(go.Candlestick(
            x=df_chart.index,
            open=df_chart["Open"],
            high=df_chart["High"],
            low=df_chart["Low"],
            close=df_chart["Close"],
            name=name_by_key.get(chart_idx_key, chart_idx_key),
            increasing_line_color="#00E676",
            decreasing_line_color="#FF5252"
        ))

        if show_emas and len(df_chart) >= 20:
            for span, color_hex in [(20, "#29B6F6"), (50, "#FFD54F"), (200, "#AB47BC")]:
                if len(df_chart) >= span // 2:
                    ema_s = df_chart["Close"].ewm(span=span, adjust=False).mean()
                    fig_idx.add_trace(go.Scatter(
                        x=df_chart.index,
                        y=ema_s,
                        name=f"{span} EMA",
                        line=dict(color=color_hex, width=1.6)
                    ))

        if idx_meta_row is not None:
            if overlay_piv_mode != "None":
                p_pref = "W_" if overlay_piv_mode.startswith("Weekly") else ("M_" if overlay_piv_mode.startswith("Monthly") else "D_")
                p_lbl = overlay_piv_mode.split()[0]
                levels_to_draw = [
                    (f"{p_lbl} PP", idx_meta_row.get(f"{p_pref}PP"), "#FFD54F", "dash"),
                    (f"{p_lbl} R1", idx_meta_row.get(f"{p_pref}R1"), "#EF5350", "dot"),
                    (f"{p_lbl} S1", idx_meta_row.get(f"{p_pref}S1"), "#26A69A", "dot"),
                ]
                if show_r2s2:
                    levels_to_draw.extend([
                        (f"{p_lbl} R2", idx_meta_row.get(f"{p_pref}R2"), "#FF1744", "dashdot"),
                        (f"{p_lbl} S2", idx_meta_row.get(f"{p_pref}S2"), "#00E676", "dashdot"),
                    ])
                for l_txt, l_val, l_col, l_dash in levels_to_draw:
                    if pd.notna(l_val):
                        fig_idx.add_hline(
                            y=float(l_val),
                            line=dict(color=l_col, width=1.4, dash=l_dash),
                            annotation_text=f"{l_txt} ({float(l_val):,.1f})",
                            annotation_position="top left"
                        )

            if show_fibs:
                for f_txt, f_col in [("Fib 0.500", "#90CAF9"), ("Fib 0.618", "#00E5FF"), ("Fib Ext 1.272", "#69F0AE")]:
                    col_k = f_txt.replace(" ", "_").replace(".", "")
                    # Map keys cleanly
                    key_map = {"Fib 0.500": "Fib_0500", "Fib 0.618": "Fib_0618", "Fib Ext 1.272": "Fib_Ext_1272"}
                    f_val = idx_meta_row.get(key_map[f_txt])
                    if pd.notna(f_val):
                        fig_idx.add_hline(
                            y=float(f_val),
                            line=dict(color=f_col, width=1.2, dash="longdash"),
                            annotation_text=f"{f_txt} ({float(f_val):,.1f})",
                            annotation_position="bottom right"
                        )

        fig_idx.update_layout(
            title=f"{name_by_key.get(chart_idx_key, chart_idx_key)} — {chart_tf}",
            template="plotly_dark",
            height=410 if p6_compact_charts else 600,
            margin=dict(l=16, r=16, t=44, b=20) if p6_compact_charts else dict(l=25, r=25, t=48, b=25),
            xaxis_rangeslider_visible=False,
        )
        if chart_tf in ("15m (5 Days)", "1H (1 Month)"):
            fig_idx.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.75, 9.0], pattern="hour")])

        st.plotly_chart(fig_idx, width="stretch", config=ui_theme.get_mobile_chart_config(p6_compact_charts))

        if idx_meta_row is not None:
            ic1, ic2, ic3, ic4, ic5 = st.columns(5)
            ic1.metric("Spot LTP", f"{idx_meta_row['LTP']:,.2f}", f"{idx_meta_row['1D%']:+.2f}%")
            ic2.metric("RSI (14)", f"{idx_meta_row['RSI_14']:.1f}" if pd.notna(idx_meta_row["RSI_14"]) else "N/A")
            ic3.metric("Weekly PP / R1 / S1", f"{idx_meta_row['W_PP']:,.0f}", f"R1 {idx_meta_row['W_R1']:,.0f} | S1 {idx_meta_row['W_S1']:,.0f}")
            ic4.metric("Monthly PP / R1 / S1", f"{idx_meta_row['M_PP']:,.0f}" if pd.notna(idx_meta_row["M_PP"]) else "N/A",
                       f"R1 {idx_meta_row['M_R1']:,.0f} | S1 {idx_meta_row['M_S1']:,.0f}" if pd.notna(idx_meta_row["M_R1"]) else "")
            ic5.metric("Fib 0.618 / Ext 1.272", f"{idx_meta_row['Fib_0618']:,.1f}" if pd.notna(idx_meta_row["Fib_0618"]) else "N/A",
                       f"Ext {idx_meta_row['Fib_Ext_1272']:,.1f}" if pd.notna(idx_meta_row["Fib_Ext_1272"]) else "")


# ----------------- TAB 5: Relative Performance Leaderboard -----------------
elif _p6_active == _p6_sections[4]:
    st.markdown("### 📉 Multi-Index Normalized Comparison & 1-Month Leaderboard")

    c_comp1, c_comp2 = st.columns([3, 1])
    with c_comp1:
        default_comp = [k for k in ["NIFTY_50", "NIFTY_BANK", "NIFTY_MIDCAP_150", "NIFTY_IT", "NIFTY_PHARMA", "NIFTY_AUTO"] if k in ohlc_2y_map]
        selected_comp = st.multiselect(
            "Select Indices / Sectors to Compare (Normalized to Base = 100):",
            options=[k for k in INDEX_UNIVERSE_CONFIG.keys() if k in ohlc_2y_map],
            default=default_comp,
            format_func=lambda k: INDEX_UNIVERSE_CONFIG[k]["name"]
        )
    with c_comp2:
        horizon_choice = st.selectbox("Lookback Window:", ["1 Month (21d)", "3 Months (63d)", "6 Months (126d)", "1 Year (252d)"], index=1)

    lb_map = {"1 Month (21d)": 21, "3 Months (63d)": 63, "6 Months (126d)": 126, "1 Year (252d)": 252}
    lb_days = lb_map[horizon_choice]

    if selected_comp:
        fig_cmp = go.Figure()
        for k in selected_comp:
            df_c = ohlc_2y_map.get(k)
            if df_c is not None and len(df_c) >= 5:
                sub_c = df_c["Close"].iloc[-min(lb_days, len(df_c)):]
                norm_s = (sub_c / float(sub_c.iloc[0])) * 100.0
                fig_cmp.add_trace(go.Scatter(
                    x=norm_s.index,
                    y=norm_s.values,
                    mode="lines",
                    name=f"{INDEX_UNIVERSE_CONFIG[k]['name']} ({(norm_s.iloc[-1] - 100.0):+.1f}%)"
                ))
        fig_cmp.add_hline(y=100.0, line_dash="dash", line_color="#94A3B8")
        fig_cmp.update_layout(
            title=f"Relative Performance Comparison (Base = 100 | {horizon_choice})",
            yaxis_title="Normalized Value (Start = 100)",
            template="plotly_dark",
            height=360 if p6_compact_charts else 480,
            margin=dict(l=18, r=16, t=44, b=24) if p6_compact_charts else dict(l=30, r=20, t=45, b=30)
        )
        st.plotly_chart(fig_cmp, width="stretch", config=ui_theme.get_mobile_chart_config(p6_compact_charts))

    # 1M Return Ranking Bar Chart across Sectoral & Broad Indices (excluding VIX)
    bar_df = df_filtered[df_filtered["Index_Key"] != "INDIA_VIX"].dropna(subset=["1M%"]).sort_values(by="1M%", ascending=True)
    if not bar_df.empty:
        b_colors = ["#00E676" if x >= 0 else "#FF5252" for x in bar_df["1M%"]]
        fig_bar = go.Figure(go.Bar(
            y=bar_df["Index_Name"],
            x=bar_df["1M%"],
            orientation="h",
            marker=dict(color=b_colors),
            text=[f"{v:+.2f}%" for v in bar_df["1M%"]],
            textposition="outside"
        ))
        fig_bar.update_layout(
            title="1-Month Performance Leaderboard (All Selected Indices & Sectors)",
            xaxis_title="1-Month Return %",
            template="plotly_dark",
            height=max(320 if p6_compact_charts else 360, (22 if p6_compact_charts else 26) * len(bar_df) + 80),
            margin=dict(l=16, r=24, t=44, b=24) if p6_compact_charts else dict(l=20, r=40, t=45, b=30)
        )
        st.plotly_chart(fig_bar, width="stretch", config=ui_theme.get_mobile_chart_config(p6_compact_charts))

ui_theme.render_mobile_back_to_top_fab("p6-top-anchor", label="↑ Top")
