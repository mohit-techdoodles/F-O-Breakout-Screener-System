"""
Page: 4_Sector_Relative_Strength.py
Sector Relative Strength vs. Nifty 750 (Mansfield RS & Sector Rotation Pipeline)

Implements Developer Setup, Mathematical Specifications, Data Pipeline Architecture,
and Production Safeguards from the Technical Implementation Guide:
- Benchmark: Nifty 750 (Nifty Total Market Index)
- Simple RS Ratio (St / Bt) & 50-Day Moving Average Crossover Signal
- Mansfield Relative Strength (Zero-Line Normalized: (RS / SMA_n(RS) - 1) * 100)
- Multi-Horizon Excess Returns (1M / 21d, 3M / 63d, 6M / 126d, 12M / 252d)
- Weighted Composite RS Score for Cross-Sectoral Ranking
- Output Contract: sector_rs_ranking.csv
"""

import datetime
import importlib
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import rs_calculator
importlib.reload(rs_calculator)
from rs_calculator import (
    RSConfig,
    SECTOR_TICKER_MAP,
    BENCHMARK_TICKER_DEFAULT,
    fetch_aligned_sector_closes,
    load_aligned_closes,
    resample_weekly,
    compute_relative_strength,
    save_ranking_csv
)
import sector_rotation_engine
importlib.reload(sector_rotation_engine)
from sector_rotation_engine import (
    RotationConfig,
    STOCK_SECTOR_MAP,
    run_sector_rotation_pipeline,
)
import weinstein_ad_breadth_engine
importlib.reload(weinstein_ad_breadth_engine)
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme


# ----------------- Page Configuration -----------------
st.set_page_config(
    page_title="Sector Relative Strength vs Nifty 750 | Mansfield RS",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject PWA Progressive Web App headers & Launcher
inject_pwa_headers()
render_app_launcher_sidebar()

# Custom CSS styling for metric cards and high contrast tables
st.markdown("""
<style>
    .metric-card {
        background-color: #1E222D;
        border: 1px solid #2A2E39;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .metric-lbl {
        font-size: 0.80rem;
        color: #787B86;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #D1D4DC;
    }
    .lead-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .lead-pos {
        background: rgba(0, 230, 118, 0.15);
        color: #00E676;
        border: 1px solid rgba(0, 230, 118, 0.4);
    }
    .lead-neg {
        background: rgba(255, 82, 82, 0.15);
        color: #FF5252;
        border: 1px solid rgba(255, 82, 82, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# ----------------- Sidebar Configuration -----------------
st.sidebar.markdown("### 🏛️ Sector RS Engine Settings")
st.sidebar.caption("Benchmark: **Nifty 750 (Nifty Total Market Index)**")

bench_choice = st.sidebar.selectbox(
    "🎯 Benchmark Index:",
    ["Nifty Total Market (Broad 750 / 500 Proxy)", "Nifty 50 (^NSEI)"],
    index=0,
    help="Section 1: Nifty Total Market Index combines Nifty 500 and Microcap 250 for broad 750-stock baseline."
)
bench_ticker = BENCHMARK_TICKER_DEFAULT if "Total Market" in bench_choice else "^NSEI"

tf_choice = st.sidebar.radio(
    "⏱️ Timeframe Analysis:",
    ["Daily (200-Session Mansfield RS)", "Weekly (52-Week Mansfield RS)"],
    index=0,
    help="Section 7: Weekly resampling option aggregates Friday closes for classic Stan Weinstein 52-week Mansfield RS."
)
is_weekly = "Weekly" in tf_choice

mansfield_win_default = 52 if is_weekly else 200
signal_ma_default = 20 if is_weekly else 50

with st.sidebar.expander("⚙️ Advanced Lookback & Weights", expanded=False):
    mansfield_win = st.slider("Mansfield Window (n):", 20, 250, mansfield_win_default, 5)
    signal_ma_win = st.slider("Signal MA Window on RS Ratio:", 10, 100, signal_ma_default, 5)
    
    st.markdown("**Composite RS Weights:**")
    st.caption("Default: 50% 3M (63d) + 30% 6M (126d) + 20% 12M (252d)")
    w_3m = st.slider("Weight 3-Month (63d):", 0.0, 1.0, 0.50, 0.05)
    w_6m = st.slider("Weight 6-Month (126d):", 0.0, 1.0, 0.30, 0.05)
    w_12m = st.slider("Weight 12-Month (252d):", 0.0, 1.0, 0.20, 0.05)

cfg = RSConfig(
    benchmark_col="NIFTY_750",
    mansfield_window=mansfield_win,
    signal_ma_window=signal_ma_win,
    return_windows=(5, 13, 26, 52) if is_weekly else (21, 63, 126, 252),
    composite_weights={13: w_3m, 26: w_6m, 52: w_12m} if is_weekly else {63: w_3m, 126: w_6m, 252: w_12m}
)

with st.sidebar.expander("🔄 4-Quadrant Rotation & Breadth", expanded=False):
    rot_window = st.slider("Z-Score Window (days):", 7, 30, 14, 1)
    rot_smooth = st.slider("Smoothing / ROC Window (days):", 2, 10, 5, 1)
    rot_rank_lb = st.slider("Velocity Rank Lookback (days):", 3, 20, 10, 1)
    rot_ema_period = st.slider("Breadth EMA Period:", 10, 50, 20, 5)
    rot_bull_breadth = st.slider("Bullish Breadth Min (%):", 40.0, 80.0, 60.0, 5.0)
    rot_bear_breadth = st.slider("Bearish Breadth Max (%):", 20.0, 60.0, 40.0, 5.0)
    rot_tail_days = st.slider("RRG Trailing Tail (sessions):", 3, 12, 5, 1)
    rot_include_ext = st.checkbox("Include Extended F&O Sectors (Fin/Cons/MNC)", value=True)

rot_cfg = RotationConfig(
    window=rot_window,
    smooth=rot_smooth,
    rank_lookback=rot_rank_lb,
    breadth_ema_period=rot_ema_period,
    bullish_breadth_min=rot_bull_breadth,
    bearish_breadth_max=rot_bear_breadth,
    benchmark_ticker=bench_ticker,
)

if st.sidebar.button("🔄 Refresh Market Data", width="stretch"):
    st.cache_data.clear()


# ----------------- Data Caching & Ingestion -----------------
@st.cache_data(ttl=1800, show_spinner=False)
def get_aligned_data_cached(b_ticker: str, weekly_mode: bool) -> pd.DataFrame:
    raw_df = fetch_aligned_sector_closes(period="2y", benchmark_col="NIFTY_750", benchmark_ticker=b_ticker)
    if weekly_mode:
        return resample_weekly(raw_df)
    return raw_df


@st.cache_data(ttl=3600, show_spinner=False)
def get_sector_rotation_cached(
    b_ticker: str,
    window: int,
    smooth: int,
    rank_lb: int,
    ema_p: int,
    bull_min: float,
    bear_max: float,
    include_ext: bool,
) -> Dict[str, Any]:
    r_cfg = RotationConfig(
        window=window,
        smooth=smooth,
        rank_lookback=rank_lb,
        breadth_ema_period=ema_p,
        bullish_breadth_min=bull_min,
        bearish_breadth_max=bear_max,
        benchmark_ticker=b_ticker,
    )
    return run_sector_rotation_pipeline(
        cfg=r_cfg,
        period="1y",
        include_extended_sectors=include_ext,
        use_parquet_cache=True,
    )


ui_theme.render_top_anchor("p4-top-anchor")
p4_compact_charts = st.sidebar.toggle(
    "📱 Compact Charts",
    value=False,
    key="p4_compact_charts",
    help="Mobile-friendly chart height & touch-safe zoom without floating Plotly toolbar.",
)

_p4_skel = st.empty()
with _p4_skel.container():
    ui_theme.render_skeleton_cards(
        count=6,
        cols=3,
        height_px=84,
        caption="Synchronizing EOD data for Nifty 750 and 13 NSE Sectoral Indices...",
    )
try:
    aligned_closes = get_aligned_data_cached(bench_ticker, is_weekly)
    results = compute_relative_strength(aligned_closes, cfg=cfg)
    ranking_df = results["ranking_table"]
    rs_ratio_df = results["rs_ratio"]
    signal_ma_df = results["signal_ma"]
    mansfield_rs_df = results["mansfield_rs"]
    excess_returns_dict = results["excess_returns"]
    latest_date = results["latest_date"]
except Exception as e:
    _p4_skel.empty()
    st.error(f"❌ Error loading Sector RS pipeline: {e}")
    st.stop()
_p4_skel.empty()


# ----------------- Header Banner -----------------
ui_theme.render_page_header(
    "🏛️ Sector Relative Strength vs. Nifty 750",
    subtitle=f"Benchmark: {bench_choice} • Timeframe: {tf_choice}",
    meta_badge=f"Session: {latest_date}",
)

# ----------------- Top Metric KPI Row -----------------
top_sector = ranking_df.iloc[0]["sector"] if not ranking_df.empty else "N/A"
top_score = ranking_df.iloc[0]["composite_rs_score"] if not ranking_df.empty else 0.0

runner_up = ranking_df.iloc[1]["sector"] if len(ranking_df) > 1 else "N/A"
runner_score = ranking_df.iloc[1]["composite_rs_score"] if len(ranking_df) > 1 else 0.0

outperforming_count = int((ranking_df["mansfield_rs"] > 0).sum())
above_ma_count = int(ranking_df["above_signal_ma"].sum())
lagging_count = int((ranking_df["mansfield_rs"] < 0).sum())

ui_theme.render_bento_kpi_grid(
    [
        {"label": "🥇 #1 Sector Leader", "value": top_sector, "sub": f"Composite: +{top_score:.2f}", "color": "#00E676"},
        {"label": "🥈 #2 Sector Momentum", "value": runner_up, "sub": f"Composite: +{runner_score:.2f}", "color": "#64B5F6"},
        {"label": "🚀 Mansfield RS > 0", "value": f"{outperforming_count} / {len(ranking_df)}", "sub": "Outperforming broad market", "color": "#FFD54F"},
        {"label": "⚡ Above 50-Day Signal MA", "value": f"{above_ma_count} / {len(ranking_df)}", "sub": "Positive RS slope trend", "color": "#00E5FF"},
        {"label": "🔻 Lagging Sectors", "value": f"{lagging_count} / {len(ranking_df)}", "sub": "Mansfield RS < 0.0", "color": "#FF5252"},
        {"label": "📊 History Aligned", "value": len(aligned_closes), "sub": "Synchronized sessions", "color": "#AB47BC"},
    ],
    desktop_cols=6,
    mobile_cols=2,
    margin_bottom="14px",
)


# =====================================================================
# MAIN VIEW: RANKING TABLE & VISUAL ANALYTICS
# =====================================================================
_p4_sections = [
    "📋 Sector RS Ranking Table",
    "🔄 4-Quadrant Rotation (RRG)",
    "📈 Mansfield RS (Zero-Line)",
    "🎯 Simple RS Ratio & 50 SMA",
    "📊 Multi-Horizon Excess Returns",
    "🔍 F&O Stock-to-Sector Matrix",
    "📡 Market Pulse (A/D Breadth)",
    "📁 CSV Ingestion (Bhavcopy)",
    "📖 Architecture & Rules",
]
_p4_active = st.segmented_control(
    "Sector RS Section",
    options=_p4_sections,
    default=_p4_sections[0],
    required=True,
    key="p4_main_seg",
    label_visibility="collapsed",
) or _p4_sections[0]

# ----------------- TAB 1: SECTOR RS RANKING TABLE -----------------
if _p4_active == _p4_sections[0]:
    st.markdown("#### 📋 Primary Screener Artifact: `sector_rs_ranking.csv`")
    st.caption("Normalized cross-sector comparison ranked by weighted Composite RS Score. Mansfield RS > 0 indicates institutional outperformance relative to Nifty 750.")

    # Format dataframe for display
    display_df = ranking_df.copy()
    display_df["Trend_Signal"] = display_df["above_signal_ma"].apply(
        lambda x: "🟢 Above 50 SMA (Bullish)" if x else "🔴 Below 50 SMA (Lagging)"
    )

    format_dict = {
        "rs_ratio": "{:.4f}",
        "mansfield_rs": "{:+.2f}",
        "composite_rs_score": "{:+.2f}"
    }
    for col in display_df.columns:
        if col.startswith("excess_"):
            format_dict[col] = "{:+.2f}%"

    h_tbl = min(550, max(300, 50 + len(display_df) * 36))
    
    styler_obj = display_df.style.format(format_dict)
    try:
        import matplotlib  # noqa: F401
        styler_obj = styler_obj.background_gradient(
            subset=["mansfield_rs", "composite_rs_score"],
            cmap="RdYlGn",
            vmin=-10,
            vmax=10
        )
    except Exception:
        def _color_score(val):
            try:
                v = float(val)
                if v > 0:
                    return "color: #00E676; font-weight: 600;"
                elif v < 0:
                    return "color: #FF5252; font-weight: 600;"
            except Exception:
                pass
            return ""
        if hasattr(styler_obj, "map"):
            styler_obj = styler_obj.map(_color_score, subset=["mansfield_rs", "composite_rs_score"])
        elif hasattr(styler_obj, "applymap"):
            styler_obj = styler_obj.applymap(_color_score, subset=["mansfield_rs", "composite_rs_score"])

    st.dataframe(
        styler_obj,
        width="stretch",
        height=h_tbl,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
            "sector": st.column_config.TextColumn("Sectoral Index", width="medium"),
            "rs_ratio": st.column_config.NumberColumn("RS Ratio (St / Bt)", help="Raw relative valuation ratio against Nifty 750.", format="%.4f"),
            "Trend_Signal": st.column_config.TextColumn("Signal MA (50)", width="medium"),
            "above_signal_ma": st.column_config.CheckboxColumn("Above MA", width="small"),
            "mansfield_rs": st.column_config.NumberColumn("Mansfield RS", help="Zero-line normalized indicator: ((RS / SMA_n(RS)) - 1) * 100.", format="%.2f"),
            "composite_rs_score": st.column_config.NumberColumn("Composite RS Score", help="Weighted multi-horizon excess return score (50% 3M + 30% 6M + 20% 12M).", format="%.2f"),
        }
    )

    # One-Click CSV Export matching Section 6 Output Contract
    csv_bytes = ranking_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Official sector_rs_ranking.csv",
        data=csv_bytes,
        file_name=f"sector_rs_ranking_{latest_date}.csv",
        mime="text/csv",
        width="stretch"
    )


# ----------------- TAB 2: 4-QUADRANT SECTOR ROTATION (RRG) -----------------
elif _p4_active == _p4_sections[1]:
    st.markdown("#### 🔄 4-Quadrant Sector Rotation Engine & Internal Breadth")
    st.caption(
        "RRG-style rotational analytics centered at (100, 100) using RS-Ratio (Relative Trend) vs. RS-Momentum (Velocity). "
        "Paired with 10-day Rank Delta and Internal Sector Breadth (% constituents > 20-Day EMA). Media uses a custom equal-weight F&O proxy (SUNTV, PVRINOX)."
    )

    _p4_rot_skel = st.empty()
    with _p4_rot_skel.container():
        ui_theme.render_skeleton_cards(
            count=4,
            cols=2,
            height_px=80,
            caption="Computing 4-Quadrant Sector Rotation & F&O Constituent Breadth...",
        )
    try:
        rot_res = get_sector_rotation_cached(
            bench_ticker,
            rot_window,
            rot_smooth,
            rot_rank_lb,
            rot_ema_period,
            rot_bull_breadth,
            rot_bear_breadth,
            rot_include_ext,
        )
        rot_summary_df = rot_res["summary_df"]
        rot_history = rot_res["history_dict"]
    except Exception as e:
        rot_summary_df = pd.DataFrame()
        rot_history = {"ratio": pd.DataFrame(), "momentum": pd.DataFrame()}
        st.error(f"❌ Error running Sector Rotation Engine: {e}")
    _p4_rot_skel.empty()

    if not rot_summary_df.empty:
        # Quadrant KPI Strip (Responsive Bento Grid)
        q_counts = rot_summary_df["Quadrant"].value_counts().to_dict()
        bull_gate_n = int(rot_summary_df["Bullish_Gate_Pass"].sum())
        bear_gate_n = int(rot_summary_df["Bearish_Gate_Pass"].sum())

        ui_theme.render_bento_kpi_grid(
            [
                {"label": "🌱 Improving", "value": q_counts.get("Improving", 0), "sub": "Early Accumulation", "color": "#29B6F6"},
                {"label": "🚀 Leading", "value": q_counts.get("Leading", 0), "sub": "Markup / Expansion", "color": "#00E676"},
                {"label": "⚠️ Weakening", "value": q_counts.get("Weakening", 0), "sub": "Early Distribution", "color": "#FFD54F"},
                {"label": "🔻 Lagging", "value": q_counts.get("Lagging", 0), "sub": "Markdown / Short", "color": "#FF5252"},
                {"label": "🟢 Bullish Gate Pass", "value": bull_gate_n, "sub": f"Breadth > {rot_bull_breadth:.0f}%", "color": "#10B981"},
                {"label": "🔴 Bearish Gate Pass", "value": bear_gate_n, "sub": f"Breadth < {rot_bear_breadth:.0f}%", "color": "#FB7185"},
            ],
            desktop_cols=6,
            mobile_cols=2,
            margin_bottom="12px",
        )

        # Plotly 4-Quadrant Scatter Plot with N-day Trailing Tails
        ratio_hist = rot_history.get("ratio", pd.DataFrame())
        mom_hist = rot_history.get("momentum", pd.DataFrame())

        if not ratio_hist.empty and not mom_hist.empty:
            tail_ratio = ratio_hist.tail(rot_tail_days)
            tail_mom = mom_hist.tail(rot_tail_days)

            # Axis bounds symmetric around 100
            all_x = tail_ratio.values.flatten()
            all_y = tail_mom.values.flatten()
            all_x = all_x[~np.isnan(all_x)]
            all_y = all_y[~np.isnan(all_y)]
            pad_x = max(5.0, float(np.max(np.abs(all_x - 100.0))) + 2.0) if len(all_x) else 10.0
            pad_y = max(5.0, float(np.max(np.abs(all_y - 100.0))) + 2.0) if len(all_y) else 10.0
            x_min, x_max = 100.0 - pad_x, 100.0 + pad_x
            y_min, y_max = 100.0 - pad_y, 100.0 + pad_y

            fig_rrg = go.Figure()

            # Shaded Quadrants
            fig_rrg.add_shape(type="rect", x0=100, y0=100, x1=x_max, y1=y_max,
                              fillcolor="rgba(0, 230, 118, 0.08)", line_width=0, layer="below")
            fig_rrg.add_shape(type="rect", x0=x_min, y0=100, x1=100, y1=y_max,
                              fillcolor="rgba(41, 182, 246, 0.08)", line_width=0, layer="below")
            fig_rrg.add_shape(type="rect", x0=100, y0=y_min, x1=x_max, y1=100,
                              fillcolor="rgba(255, 213, 79, 0.08)", line_width=0, layer="below")
            fig_rrg.add_shape(type="rect", x0=x_min, y0=y_min, x1=100, y1=100,
                              fillcolor="rgba(255, 82, 82, 0.08)", line_width=0, layer="below")

            # Dashed Reference Crosshairs at (100, 100)
            fig_rrg.add_vline(x=100.0, line_width=1.5, line_dash="dash", line_color="#94A3B8")
            fig_rrg.add_hline(y=100.0, line_width=1.5, line_dash="dash", line_color="#94A3B8")

            # Corner Quadrant Labels
            fig_rrg.add_annotation(x=x_max - 0.5, y=y_max - 0.5, text="<b>LEADING</b><br>(Markup)",
                                   showarrow=False, xanchor="right", yanchor="top", font=dict(color="#00E676", size=12))
            fig_rrg.add_annotation(x=x_min + 0.5, y=y_max - 0.5, text="<b>IMPROVING</b><br>(Accumulation)",
                                   showarrow=False, xanchor="left", yanchor="top", font=dict(color="#29B6F6", size=12))
            fig_rrg.add_annotation(x=x_max - 0.5, y=y_min + 0.5, text="<b>WEAKENING</b><br>(Distribution)",
                                   showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#FFD54F", size=12))
            fig_rrg.add_annotation(x=x_min + 0.5, y=y_min + 0.5, text="<b>LAGGING</b><br>(Markdown)",
                                   showarrow=False, xanchor="left", yanchor="bottom", font=dict(color="#FF5252", size=12))

            quad_color_map = {
                "Leading": "#00E676",
                "Improving": "#29B6F6",
                "Weakening": "#FFD54F",
                "Lagging": "#FF5252",
            }

            for _, s_row in rot_summary_df.iterrows():
                sec_key = s_row["Sector_Key"]
                if sec_key not in tail_ratio.columns or sec_key not in tail_mom.columns:
                    continue
                xs = tail_ratio[sec_key].dropna()
                ys = tail_mom[sec_key].loc[xs.index].dropna()
                common_tail_idx = xs.index.intersection(ys.index)
                if len(common_tail_idx) == 0:
                    continue
                xs = xs.loc[common_tail_idx]
                ys = ys.loc[common_tail_idx]
                c_hex = quad_color_map.get(s_row["Quadrant"], "#EAECEF")
                short_lbl = s_row["Sector_Name"].replace("Nifty ", "").replace(" (F&O Proxy)", "*")

                # Trailing tail line + intermediate points
                fig_rrg.add_trace(go.Scatter(
                    x=xs.values,
                    y=ys.values,
                    mode="lines+markers",
                    name=f"{short_lbl} ({s_row['Quadrant']})",
                    line=dict(color=c_hex, width=2),
                    marker=dict(size=6, color=c_hex, opacity=0.7),
                    hovertemplate=(
                        f"<b>{s_row['Sector_Name']}</b><br>"
                        "Date: %{customdata}<br>"
                        "RS-Ratio: %{x:.2f}<br>"
                        "RS-Momentum: %{y:.2f}<extra></extra>"
                    ),
                    customdata=[d.strftime("%Y-%m-%d") for d in common_tail_idx],
                    showlegend=False,
                ))

                # Highlighted current head marker + label
                fig_rrg.add_trace(go.Scatter(
                    x=[float(xs.iloc[-1])],
                    y=[float(ys.iloc[-1])],
                    mode="markers+text",
                    text=[short_lbl],
                    textposition="top center",
                    textfont=dict(color=c_hex, size=11, family="Arial Black"),
                    marker=dict(size=12, color=c_hex, line=dict(width=1.5, color="#0E1117")),
                    hovertemplate=(
                        f"<b>{s_row['Sector_Name']} (Current)</b><br>"
                        f"Quadrant: {s_row['Quadrant']}<br>"
                        f"RS-Ratio: {s_row['RS_Ratio']:.2f} | RS-Mom: {s_row['RS_Momentum']:.2f}<br>"
                        f"Rank Delta (10d): {s_row['Rank_Delta']:+d}<br>"
                        f"Breadth (>20 EMA): {s_row['Breadth_%']:.1f}%<extra></extra>"
                    ),
                    showlegend=False,
                ))

            fig_rrg.update_layout(
                title=f"NSE Sector Rotation Quadrant Plot ({rot_tail_days}-Day Trailing Tails) vs. {bench_choice}",
                xaxis_title="RS-Ratio (Relative Trend | >100 Outperforming)",
                yaxis_title="RS-Momentum (Relative Velocity | >100 Accelerating)",
                xaxis=dict(range=[x_min, x_max], zeroline=False, gridcolor="#1E222D"),
                yaxis=dict(range=[y_min, y_max], zeroline=False, gridcolor="#1E222D"),
                template="plotly_dark",
                height=420 if p4_compact_charts else 620,
                margin=dict(l=20, r=15, t=48, b=30) if p4_compact_charts else dict(l=40, r=30, t=55, b=40),
            )
            st.plotly_chart(fig_rrg, width="stretch", config=ui_theme.get_mobile_chart_config(p4_compact_charts))

        st.markdown("##### 📊 Sector Rotation Velocity & Internal Breadth Matrix")
        disp_cols = [
            "Momentum_Rank", "Sector_Name", "Sector_30W_Regime", "Sector_30W_SMA", "30W_SMA_Status",
            "Quadrant", "Stage0_Matrix_Verdict", "Institutional_Phase",
            "RS_Ratio", "RS_Momentum", "Prior_Rank", "Rank_Delta", "Velocity_Trigger",
            "Breadth_%", "Above_EMA20", "Valid_Constituents", "Breadth_Status",
            "Gatekeeper_Status", "Swing_Action"
        ]
        avail_rot_cols = [c for c in disp_cols if c in rot_summary_df.columns]
        rot_view = rot_summary_df[avail_rot_cols].copy()
        rot_fmt = {
            "RS_Ratio": "{:.2f}",
            "RS_Momentum": "{:.2f}",
            "Rank_Delta": "{:+d}",
            "Breadth_%": "{:.1f}%",
        }
        st.dataframe(
            rot_view.style.format(rot_fmt, na_rep="N/A"),
            width="stretch",
            height=min(560, 60 + len(rot_view) * 36),
            hide_index=True,
        )

        csv_rot = rot_summary_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Sector Rotation & Breadth Matrix (CSV)",
            data=csv_rot,
            file_name=f"sector_rotation_matrix_{rot_summary_df['Latest_Session'].iloc[0]}.csv",
            mime="text/csv",
            width="stretch",
        )

        st.markdown("---")
        @st.fragment(parallel=True)
        def _render_p4_rrg_market_pulse_fragment():
            st.markdown("##### 📡 Stan Weinstein Advance-Decline & 200-Day Market Pulse")
            st.caption(
                "3-Row Synchronized Market Pulse: Nifty 50 + 30W SMA | Cumulative NSE F&O A/D Line "
                "(Amber = Bearish Divergence) | 200-Day Weinstein Momentum Index (0.0 Regime Threshold)."
            )
            _ad_df_rrg, _ad_sum_rrg = weinstein_ad_breadth_engine.load_or_compute_market_breadth_ad(
                allow_yfinance_fallback=True,
            )
            if _ad_df_rrg is None or _ad_df_rrg.empty:
                st.info("ℹ️ Local F&O A/D breadth parquet is building or awaiting local F&O daily history.")
                return
            rm1, rm2, rm3, rm4 = st.columns(4)
            rm1.metric("A/D Mom (200D)", f"{float(_ad_sum_rrg.get('weinstein_mom_idx', 0.0)):+.1f}", _ad_sum_rrg.get("mom_zero_cross", "NONE"))
            rm2.metric("Market Regime", _ad_sum_rrg.get("ad_regime", "Healthy Bull"))
            rm3.metric("10/30 A/D Oscillator", f"{float(_ad_sum_rrg.get('ad_osc_10_30', 0.0)):+.1f}")
            rm4.metric("Bearish Divergence", "ACTIVE ⚠️" if _ad_sum_rrg.get("bearish_ad_divergence") else "None")
            try:
                _n_ohlc_rrg = weinstein_ad_breadth_engine.fetch_nifty50_daily(period="2y")
            except Exception:
                _n_ohlc_rrg = None
            _fig_rrg_pulse = weinstein_ad_breadth_engine.build_market_pulse_3row_figure(
                _ad_df_rrg,
                nifty_ohlc=_n_ohlc_rrg,
                lookback_days=250,
            )
            st.plotly_chart(
                _fig_rrg_pulse,
                key="p4_rrg_weinstein_market_pulse_chart",
                width="stretch",
                config=ui_theme.get_mobile_chart_config(p4_compact_charts),
            )

        _render_p4_rrg_market_pulse_fragment()


# ----------------- TAB 3: MANSFIELD RS CHART (ZERO-LINE) -----------------
elif _p4_active == _p4_sections[2]:
    st.markdown("#### 📈 Mansfield Relative Strength (Zero-Line Centered Comparison)")
    st.caption("Standardizes sectors regardless of absolute point scales. Green bars indicate institutional leadership (> 0); Red bars indicate structural lag (< 0).")

    # Bar chart of latest Mansfield RS
    sorted_mrs = ranking_df.sort_values(by="mansfield_rs", ascending=True)
    colors = ["#00E676" if x >= 0 else "#FF5252" for x in sorted_mrs["mansfield_rs"]]

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        y=sorted_mrs["sector"],
        x=sorted_mrs["mansfield_rs"],
        orientation="h",
        marker=dict(color=colors, line=dict(color="#1E222D", width=1)),
        text=[f"{v:+.2f}" for v in sorted_mrs["mansfield_rs"]],
        textposition="outside"
    ))
    fig_bar.add_vline(x=0.0, line_width=2, line_dash="solid", line_color="#FFFFFF")
    fig_bar.update_layout(
        title=f"Cross-Sector Mansfield Relative Strength vs Zero Line ({latest_date})",
        template="plotly_dark",
        xaxis_title="Mansfield RS Score (Zero-Centered)",
        yaxis_title="Sector",
        height=380 if p4_compact_charts else 480,
        margin=dict(l=16, r=24, t=45, b=25) if p4_compact_charts else dict(l=20, r=40, t=50, b=30)
    )
    st.plotly_chart(fig_bar, width="stretch", config=ui_theme.get_mobile_chart_config(p4_compact_charts))

    # Multi-sector historical timeline chart
    st.markdown("##### ⏱️ Historical Mansfield RS Trajectory (Rolling Rotation)")
    selected_sectors = st.multiselect(
        "Select Sectors to Overlay:",
        options=list(mansfield_rs_df.columns),
        default=list(ranking_df["sector"].iloc[:5])
    )
    if selected_sectors:
        fig_ts = go.Figure()
        for s in selected_sectors:
            fig_ts.add_trace(go.Scatter(
                x=mansfield_rs_df.index[-180:],
                y=mansfield_rs_df[s].iloc[-180:],
                mode="lines",
                name=s,
                line=dict(width=2)
            ))
        fig_ts.add_hline(y=0.0, line_width=2, line_dash="dash", line_color="#E0E0E0")
        fig_ts.update_layout(
            title="Mansfield RS 6-Month Trajectory (Zero-Line Normalized)",
            template="plotly_dark",
            xaxis_title="Date",
            yaxis_title="Mansfield RS",
            height=330 if p4_compact_charts else 400,
            margin=dict(l=16, r=16, t=40, b=25)
        )
        st.plotly_chart(fig_ts, width="stretch", config=ui_theme.get_mobile_chart_config(p4_compact_charts))


# ----------------- TAB 3: SIMPLE RS RATIO & 50 SMA -----------------
elif _p4_active == _p4_sections[3]:
    st.markdown("#### 🎯 Simple RS Ratio ($S_t / B_t$) vs. 50-Period Signal MA")
    st.caption("Section 3.1: Upward crossover of Simple RS Ratio above its 50-day moving average indicates emerging sector leadership.")

    sec_pick = st.selectbox("Select Sectoral Index to Inspect:", list(rs_ratio_df.columns), index=0)

    rs_ser = rs_ratio_df[sec_pick].dropna()
    ma_ser = signal_ma_df[sec_pick].dropna()
    common_idx = rs_ser.index.intersection(ma_ser.index)[-180:]

    fig_ratio = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.08)

    # Row 1: RS Ratio & Signal MA
    fig_ratio.add_trace(go.Scatter(
        x=common_idx,
        y=rs_ser.loc[common_idx],
        name=f"{sec_pick} RS Ratio",
        line=dict(color="#00E5FF", width=2.5)
    ), row=1, col=1)

    fig_ratio.add_trace(go.Scatter(
        x=common_idx,
        y=ma_ser.loc[common_idx],
        name=f"50 SMA (Signal MA)",
        line=dict(color="#FFB300", width=1.8, dash="dash")
    ), row=1, col=1)

    # Row 2: Spread (RS - SMA)
    spread = rs_ser.loc[common_idx] - ma_ser.loc[common_idx]
    spread_colors = ["#00E676" if x >= 0 else "#FF5252" for x in spread]
    fig_ratio.add_trace(go.Bar(
        x=common_idx,
        y=spread,
        name="Spread (RS - 50 SMA)",
        marker=dict(color=spread_colors)
    ), row=2, col=1)

    fig_ratio.update_layout(
        title=f"{sec_pick} Simple RS Ratio vs 50-Day Moving Average ({bench_choice})",
        template="plotly_dark",
        height=390 if p4_compact_charts else 520,
        margin=dict(l=16, r=16, t=45, b=25)
    )
    st.plotly_chart(fig_ratio, width="stretch", config=ui_theme.get_mobile_chart_config(p4_compact_charts))


# ----------------- TAB 4: MULTI-HORIZON EXCESS RETURNS -----------------
elif _p4_active == _p4_sections[4]:
    st.markdown("#### 📊 Multi-Horizon Percentage Excess Return Matrix")
    st.caption("Section 3.3: Percentage return over k sessions minus Nifty 750 return: [(St / St-k - 1) - (Bt / Bt-k - 1)] * 100.")

    cols_excess = [c for c in ranking_df.columns if c.startswith("excess_")]
    fig_heat = go.Figure(data=go.Heatmap(
        z=ranking_df[cols_excess].values,
        x=[c.replace("excess_", "").replace("_pct", "").upper() for c in cols_excess],
        y=ranking_df["sector"],
        colorscale="RdYlGn",
        zmid=0.0,
        text=ranking_df[cols_excess].map(lambda x: f"{x:+.1f}%").values,
        texttemplate="%{text}",
        colorbar=dict(title="Excess Return %")
    ))
    fig_heat.update_layout(
        title="Excess Return Heatmap vs. Nifty 750 (1M, 3M, 6M, 12M Horizons)",
        template="plotly_dark",
        height=390 if p4_compact_charts else 500,
        margin=dict(l=16, r=16, t=45, b=25)
    )
    st.plotly_chart(fig_heat, width="stretch", config=ui_theme.get_mobile_chart_config(p4_compact_charts))


# ----------------- TAB 6: F&O STOCK-TO-SECTOR MATRIX -----------------
elif _p4_active == _p4_sections[5]:
    try:
        rot_res = get_sector_rotation_cached(
            bench_ticker, rot_window, rot_smooth, rot_rank_lb,
            rot_ema_period, rot_bull_breadth, rot_bear_breadth, rot_include_ext,
        )
        rot_summary_df = rot_res.get("summary_df", pd.DataFrame())
    except Exception:
        rot_summary_df = pd.DataFrame()
    st.markdown("#### 🔍 Stock-to-Sector Relative Strength Alignment")
    st.caption("Pair breakout setups with sector leadership tailwinds. High-conviction trades occur when both the stock and its sector outperform Nifty 750.")

    stock_sector_map = STOCK_SECTOR_MAP
    all_symbols = sorted(list(stock_sector_map.keys()))

    # Dual Search Box + Dropdown Selector
    col_search, col_select = st.columns([1, 1])

    with col_search:
        stk_search_input = st.text_input(
            "🔍 Search Stock Symbol or Sector:",
            placeholder="Type symbol or sector e.g. TATA, HDFC, SBIN, RELIANCE, BANK, IT...",
            key="sec_stk_search_box"
        ).strip().upper()

    # Dynamic filtering logic: matches stock symbol OR sector name
    if stk_search_input:
        filtered_symbols = [
            s for s in all_symbols
            if stk_search_input in s or stk_search_input in stock_sector_map.get(s, "").upper()
        ]
        if not filtered_symbols:
            st.caption(f"⚠️ No stock matching `{stk_search_input}`. Showing all {len(all_symbols)} available symbols.")
            filtered_symbols = all_symbols
        else:
            st.caption(f"🎯 Filtered **{len(filtered_symbols)}** symbols matching `{stk_search_input}`")
    else:
        filtered_symbols = all_symbols

    with col_select:
        prev_sym = st.session_state.get("last_selected_sec_stk")
        if prev_sym in filtered_symbols:
            def_idx = filtered_symbols.index(prev_sym)
        elif stk_search_input in filtered_symbols:
            def_idx = filtered_symbols.index(stk_search_input)
        else:
            def_idx = 0

        sym_inspect = st.selectbox(
            f"📌 Select F&O Symbol ({len(filtered_symbols)} options):",
            options=filtered_symbols,
            index=def_idx,
            key="sec_stk_select_dropdown"
        )
        st.session_state["last_selected_sec_stk"] = sym_inspect

    matched_sector = stock_sector_map.get(sym_inspect, "NIFTY_50")
    rs_lookup_sec = "NIFTY_PSU_BANK" if matched_sector == "NIFTY_PSUBANK" else matched_sector

    # Lookup 4-Quadrant Rotation status
    rot_lookup = {}
    if not rot_summary_df.empty:
        for _, rr in rot_summary_df.iterrows():
            rot_lookup[rr["Sector_Key"]] = rr.to_dict()

    rot_sec_info = rot_lookup.get(matched_sector)
    if rot_sec_info:
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric(f"{sym_inspect} Parent Sector", rot_sec_info.get("Sector_Name", matched_sector))
        rc2.metric("Rotation Quadrant", rot_sec_info.get("Quadrant", "N/A"), f"Rank Δ: {rot_sec_info.get('Rank_Delta', 0):+d}")
        rc3.metric("Internal Breadth (>20 EMA)", f"{rot_sec_info.get('Breadth_%', 0.0):.1f}%")
        rc4.metric("Gatekeeper Status", rot_sec_info.get("Gatekeeper_Status", "N/A"))

    sector_rank_row = ranking_df[ranking_df["sector"] == rs_lookup_sec]
    if not sector_rank_row.empty:
        s_row = sector_rank_row.iloc[0]
        s_rank = int(s_row["rank"])
        s_mrs = float(s_row["mansfield_rs"])
        s_comp = float(s_row["composite_rs_score"])
        s_ma = bool(s_row["above_signal_ma"])

        col_st1, col_st2, col_st3, col_st4 = st.columns(4)
        col_st1.metric(f"{sym_inspect} Sector", matched_sector)
        col_st2.metric("Sector RS Rank", f"#{s_rank} of {len(ranking_df)}")
        col_st3.metric("Sector Mansfield RS", f"{s_mrs:+.2f}")
        col_st4.metric("50-Day Signal MA", "🟢 Above (Bullish)" if s_ma else "🔴 Below (Lagging)")

        if s_rank <= 3 and s_mrs > 0:
            st.success(f"🚀 **Strong Sector Tailwinds:** {sym_inspect}'s parent sector `{matched_sector}` is currently in the **Top 3 Leadership** (Rank #{s_rank}) with Mansfield RS of `{s_mrs:+.2f}`. Breakouts on this stock have institutional confirmation!")
        elif s_mrs > 0:
            st.info(f"🟢 **Positive Sector RS:** `{matched_sector}` is outperforming Nifty 750 (Mansfield RS: `{s_mrs:+.2f}`, Rank #{s_rank}). Sector backdrop is supportive.")
        else:
            st.warning(f"⚠️ **Sector Headwind Alert:** `{matched_sector}` is lagging Nifty 750 (Mansfield RS: `{s_mrs:+.2f}`, Rank #{s_rank}). Long breakouts may face sector drag.")

        # Related Sector Peers
        sector_peers = [s for s, sec in stock_sector_map.items() if sec == matched_sector and s != sym_inspect]
        if sector_peers:
            st.markdown(
                f"**👥 Other F&O Peers in `{matched_sector}` ({len(sector_peers)} stocks):** " +
                " • ".join([f"`{p}`" for p in sorted(sector_peers)])
            )

    # Full Universe Stock-to-Sector Reference Expander
    with st.expander(f"📊 View Complete F&O Universe Stock-to-Sector Alignment Table ({len(all_symbols)} Stocks)"):
        univ_data = []
        for s in all_symbols:
            sec = stock_sector_map.get(s, "NIFTY_50")
            sec_rs = "NIFTY_PSU_BANK" if sec == "NIFTY_PSUBANK" else sec
            r_row = ranking_df[ranking_df["sector"] == sec_rs]
            rot_info = rot_lookup.get(sec, {})
            if not r_row.empty:
                r_val = r_row.iloc[0]
                rank_n = int(r_val["rank"])
                mrs_n = float(r_val["mansfield_rs"])
                ma_n = "🟢 Bullish" if bool(r_val["above_signal_ma"]) else "🔴 Lagging"
                tag = "🚀 Top 3 Leader" if (rank_n <= 3 and mrs_n > 0) else ("🟢 Outperforming" if mrs_n > 0 else "🔴 Lagging")
            else:
                rank_n = 99
                mrs_n = np.nan
                ma_n = "Custom F&O Proxy"
                tag = rot_info.get("Gatekeeper_Status", "Custom Proxy")
            univ_data.append({
                "Symbol": s,
                "Parent Sector": sec,
                "Quadrant": rot_info.get("Quadrant", "N/A"),
                "Breadth %": rot_info.get("Breadth_%", np.nan),
                "Sector Rank": f"#{rank_n}" if rank_n < 99 else "Proxy",
                "Mansfield RS": round(mrs_n, 2) if pd.notna(mrs_n) else np.nan,
                "50D Signal MA": ma_n,
                "Sector Status": tag
            })
        if univ_data:
            univ_df = pd.DataFrame(univ_data).sort_values(by=["Parent Sector", "Symbol"])
            st.dataframe(univ_df, width="stretch", height=min(450, 60 + len(univ_df) * 35))


# ----------------- TAB 6: WEINSTEIN A/D MARKET PULSE -----------------
elif _p4_active == _p4_sections[6]:
    @st.fragment(parallel=True)
    def _render_p4_weinstein_market_pulse_fragment():
        st.markdown("#### 📡 Stan Weinstein Advance-Decline & 200-Day Market Pulse")
        st.caption(
            "Computed strictly on the active NSE F&O constituent list (`get_fo_universe()`). "
            "Tracks Cumulative A/D Line, Bearish Divergence vs Nifty 50, and 200-Day Weinstein Momentum Index."
        )
        ad_df_p4, ad_sum_p4 = weinstein_ad_breadth_engine.load_or_compute_market_breadth_ad(
            allow_yfinance_fallback=True,
        )
        if ad_df_p4 is None or ad_df_p4.empty:
            st.info("ℹ️ Local F&O A/D breadth parquet is not yet built. Run Screener V2 or the background snapshot worker.")
            return
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(
            "A/D Mom (200D)",
            f"{float(ad_sum_p4.get('weinstein_mom_idx', 0.0)):+.1f}",
            ad_sum_p4.get("mom_zero_cross", "NONE"),
        )
        pm2.metric("Market Regime", ad_sum_p4.get("ad_regime", "Healthy Bull"))
        pm3.metric(
            "10/30 A/D Oscillator",
            f"{float(ad_sum_p4.get('ad_osc_10_30', 0.0)):+.1f}",
        )
        pm4.metric(
            "Bearish Divergence",
            "ACTIVE ⚠️" if ad_sum_p4.get("bearish_ad_divergence") else "None",
        )
        try:
            nifty_ohlc_p4 = weinstein_ad_breadth_engine.fetch_nifty50_daily(period="2y")
        except Exception:
            nifty_ohlc_p4 = None
        fig_p4_pulse = weinstein_ad_breadth_engine.build_market_pulse_3row_figure(
            ad_df_p4,
            nifty_ohlc=nifty_ohlc_p4,
            lookback_days=250,
        )
        st.plotly_chart(
            fig_p4_pulse,
            key="p4_weinstein_market_pulse_chart",
            width="stretch",
            config=ui_theme.get_mobile_chart_config(p4_compact_charts),
        )

    _render_p4_weinstein_market_pulse_fragment()


# ----------------- TAB 7: CSV INGESTION (BHAVCOPY) -----------------
elif _p4_active == _p4_sections[7]:
    st.markdown("#### 📁 Ingest Official Historical CSV Files")
    st.caption("Section 2.1: Upload wide-format EOD closing files from `niftyindices.com` or NSE index Bhavcopy archives.")

    uploaded_file = st.file_uploader(
        "Upload Wide-Format Historical Closes CSV (Columns: date, NIFTY_750, NIFTY_IT, NIFTY_BANK, ...)",
        type=["csv"]
    )
    if uploaded_file is not None:
        try:
            custom_df = pd.read_csv(uploaded_file, parse_dates=["date"]).set_index("date").sort_index().dropna(how="any")
            st.write("Uploaded Data Preview (Last 5 Rows):", custom_df.tail())
            custom_res = compute_relative_strength(custom_df, cfg=cfg)
            st.success("✅ Custom CSV Relative Strength Computed Successfully!")
            st.dataframe(custom_res["ranking_table"], width="stretch")
        except Exception as e:
            st.error(f"❌ Error parsing custom CSV: {e}")


# ----------------- TAB 7: ARCHITECTURE & RULES -----------------
else:
    st.markdown(r"""
    ### 🏛️ Sector Relative Strength Technical Architecture Guide

    #### 1. Scope & Benchmark
    - **Benchmark Index:** **Nifty 750 (Nifty Total Market Index)**. Combines Nifty 500 and Microcap 250, capturing 750 stocks for an unbiased broad-market baseline.
    - **Target Assets:** Major NSE Sectoral Indices (`NIFTY_IT`, `NIFTY_BANK`, `NIFTY_AUTO`, `NIFTY_METAL`, `NIFTY_PHARMA`, `NIFTY_FMCG`, `NIFTY_ENERGY`, `NIFTY_REALTY`, etc.).

    #### 2. Mathematical Specifications
    - **Simple RS Ratio:**
      $$\text{RS Ratio}_t = \frac{S_t}{B_t}$$
      An upward cross of RS Ratio above its 50-day SMA signals emerging leadership.
    - **Mansfield Relative Strength (Zero-Line Centered):**
      $$\text{Mansfield RS}_t = \left(\frac{\text{RS Ratio}_t}{\text{SMA}_n(\text{RS Ratio})} - 1\right) \times 100$$
      Where $n = 200$ sessions on daily data or $n = 52$ weeks on weekly resampled Friday closes.
    - **Multi-Horizon Excess Return:**
      $$\text{Excess Return}_k = \left[\left(\frac{S_t}{S_{t-k}} - 1\right) - \left(\frac{B_t}{B_{t-k}} - 1\right)\right] \times 100$$
    - **Composite RS Score:**
      $$\text{Composite} = 0.50 \times \text{Excess}_{63} + 0.30 \times \text{Excess}_{126} + 0.20 \times \text{Excess}_{252}$$

    #### 3. Output Contract (`sector_rs_ranking.csv`)
    The primary screener artifact exports the typed schema:
    `rank`, `sector`, `rs_ratio`, `above_signal_ma`, `mansfield_rs`, `excess_*d_pct`, `composite_rs_score`.
    """)

ui_theme.render_mobile_back_to_top_fab("p4-top-anchor", label="↑ Top")
