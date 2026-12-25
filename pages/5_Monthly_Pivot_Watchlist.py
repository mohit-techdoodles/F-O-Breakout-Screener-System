"""
Multi-Page Screener Module: Monthly Pivot Watchlist & Macro S1/S2/R1/R2 Radar
File: pages/5_Monthly_Pivot_Watchlist.py

Displays:
  - Visual Notification Banners for active Monthly Pivot / R1 / S1 Triggers & Projected Next-Month alerts.
  - Active Month Floor Pivots (PP, R1, R2, R3, S1, S2, S3) + Optional Camarilla (H3, H4, L3, L4).
  - Historical Last Month Pivots comparison (Prev_Monthly_PP/R1/R2/S1/S2 & Ascending/Descending Trend).
  - Projected Forward Next-Month Watchlist (Next_Month_PP/R1/R2/S1/S2 & CPR Squeeze alerts).
"""

import datetime
import importlib
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import streamlit as st

from fo_stocks import TOP_30_LIQUID, NIFTY_50, BANK_NIFTY, get_fo_universe
import screener_v2_engine
import monthly_pivot_engine
import dual_30w_sma_gatekeeper_engine

importlib.reload(screener_v2_engine)
importlib.reload(monthly_pivot_engine)
importlib.reload(dual_30w_sma_gatekeeper_engine)

from screener_v2_engine import fetch_daily_1y_data_v2
from monthly_pivot_engine import scan_universe_monthly_levels
from pwa_launcher import inject_pwa_headers, render_app_launcher_sidebar
import ui_theme


def _fmt_inr(val: Any) -> str:
    return f"₹{float(val):,.2f}" if pd.notna(val) else "N/A"


def _fmt_pct(val: Any) -> str:
    return f"{float(val):+.2f}%" if pd.notna(val) else "N/A"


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
    .alert-banner-r1 {
        background: linear-gradient(135deg, rgba(41, 98, 255, 0.14) 0%, rgba(16, 185, 129, 0.12) 100%);
        border-left: 5px solid #2962FF;
        border-top: 1px solid #2A3950;
        border-right: 1px solid #2A3950;
        border-bottom: 1px solid #2A3950;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .alert-banner-s1 {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(245, 158, 11, 0.08) 100%);
        border-left: 5px solid #10B981;
        border-top: 1px solid #26403B;
        border-right: 1px solid #26403B;
        border-bottom: 1px solid #26403B;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .alert-banner-next {
        background: linear-gradient(135deg, rgba(171, 71, 188, 0.14) 0%, rgba(41, 182, 246, 0.10) 100%);
        border-left: 5px solid #AB47BC;
        border-top: 1px solid #3C2D4D;
        border-right: 1px solid #3C2D4D;
        border-bottom: 1px solid #3C2D4D;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .pill-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 14px;
        padding: 2px 10px;
        margin: 2px 4px 2px 0px;
        font-size: 0.78rem;
        font-weight: 600;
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
    "S1 / R1 Proximity Tolerance %",
    min_value=0.10,
    max_value=2.50,
    value=0.75,
    step=0.05,
    help="Tolerance band used to flag whether price is near or testing Last-Month / Active S1 or R1."
) / 100.0

symbol_search = st.sidebar.text_input(
    "🔍 Filter by Symbol",
    value="",
    placeholder="e.g. RELIANCE, TRENT, TCS..."
).strip().upper()

stage0_cfg_mp = dual_30w_sma_gatekeeper_engine.render_stage0_sidebar_controls(key_prefix="mp_stage0")

show_full_dashboard = st.sidebar.checkbox(
    "🔓 Show Full Advanced View (All Tabs & Banners)",
    value=False,
    help="Hidden by default per client view. Enable to view alert banners, metric cards, and all 5 advanced tabs."
)

include_camarilla = False
pivot_trend_filter = "All Trends"
zone_filter = "All Zones"

if show_full_dashboard:
    include_camarilla = st.sidebar.checkbox(
        "Include Monthly Camarilla Levels (H3, H4, L3, L4)",
        value=False,
        help="When enabled, adds Monthly Camarilla H3, H4, L3, L4 boundary levels to the matrix."
    )

    pivot_trend_filter = st.sidebar.selectbox(
        "Filter by Last-Month Pivot Trend",
        ["All Trends", "📈 Ascending Pivots", "📉 Descending Pivots", "⚖️ Inside / Mixed"],
        index=0,
        help="Compares Active Month Pivots against Historical Last Month's Pivots."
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

if st.sidebar.button("🔄 Refresh Monthly Data", width="stretch"):
    st.cache_data.clear()
    st.rerun()


# ----------------- Data Ingestion & Engine -----------------
@st.cache_data(ttl=7200, show_spinner=False)
def get_daily_1y_data_cached(syms: List[str]) -> Dict[str, pd.DataFrame]:
    return fetch_daily_1y_data_v2(syms)


ui_theme.render_top_anchor("p5-top-anchor")
_p5_skel = st.empty()
with _p5_skel.container():
    ui_theme.render_skeleton_cards(
        count=6,
        cols=3,
        height_px=84,
        caption="Fetching daily history & computing Monthly Pivots (Active, Last Month & Projected Next Month)...",
    )
daily_cache = get_daily_1y_data_cached(universe_symbols)
df_raw = scan_universe_monthly_levels(
    symbols=universe_symbols,
    daily_cache=daily_cache,
    tol_pct=proximity_tol_pct,
    include_camarilla=include_camarilla
)
_p5_skel.empty()

if df_raw.empty:
    st.warning("No data retrieved for the selected universe. Please check data connection or refresh.")
    st.stop()

if dual_30w_sma_gatekeeper_engine._normalize_primary_regime(stage0_cfg_mp["primary_regime"]) != "OFF":
    s0_gates_mp = dual_30w_sma_gatekeeper_engine.get_or_compute_sector_30w_gates(
        require_slope=stage0_cfg_mp["require_slope"],
        slope_threshold_pct=stage0_cfg_mp["slope_threshold_pct"],
    )
    df_raw, s0_stats_mp = dual_30w_sma_gatekeeper_engine.filter_dataframe_by_stage0(
        df_raw,
        daily_cache=daily_cache,
        sector_gates=s0_gates_mp,
        primary_regime=stage0_cfg_mp["primary_regime"],
        strict_sector_stock_align=stage0_cfg_mp["strict_align"],
        require_slope=stage0_cfg_mp["require_slope"],
        slope_threshold_pct=stage0_cfg_mp["slope_threshold_pct"],
        bypass_30w_early_dist=stage0_cfg_mp["bypass_early_dist"],
    )
    if df_raw.empty:
        st.warning(
            f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_mp['primary_regime']}):** "
            "No symbols passed both Sector & Stock 30W SMA criteria. Switch Primary Regime to `Off (Show All Stocks)` in the sidebar to view unfiltered stocks."
        )
        st.stop()
    st.info(
        f"🛡️ **Stage 0 Dual 30W SMA Gatekeeper ({stage0_cfg_mp['primary_regime']}):** "
        f"**{s0_stats_mp['passed_count']}** / {s0_stats_mp['input_count']} stocks passed 30W alignment "
        f"(Sector skips: `{s0_stats_mp['skipped_0a']}`, Stock skips: `{s0_stats_mp['skipped_0b']}`)."
    )


def apply_common_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if symbol_search and not out.empty:
        out = out[out["Symbol"].str.contains(symbol_search, case=False, na=False)]
    if pivot_trend_filter != "All Trends" and "Monthly_Pivot_Trend" in out.columns and not out.empty:
        out = out[out["Monthly_Pivot_Trend"] == pivot_trend_filter]
    return out


def _evaluate_simple_s1_r1_status(row: pd.Series, tol_pct: float) -> tuple[bool, str]:
    """Evaluates whether Current price is at/near/triggering Current Month's S1 or R1."""
    ltp = row.get("LTP", np.nan)
    if pd.isna(ltp) or float(ltp) <= 0:
        return False, "N/A"
    ltp = float(ltp)

    m_s1 = row.get("Monthly_S1", np.nan)
    m_r1 = row.get("Monthly_R1", np.nan)
    pm_s1 = row.get("Prev_Monthly_S1", np.nan)
    pm_r1 = row.get("Prev_Monthly_R1", np.nan)
    trig_sig = str(row.get("Trigger_Signals", ""))

    curr_hits: List[str] = []
    near_curr_s1 = pd.notna(m_s1) and m_s1 > 0 and (
        abs(ltp - float(m_s1)) / float(m_s1) <= tol_pct or "Monthly S1" in trig_sig
    )
    near_curr_r1 = pd.notna(m_r1) and m_r1 > 0 and (
        abs(ltp - float(m_r1)) / float(m_r1) <= tol_pct or "Monthly R1" in trig_sig
    )

    if near_curr_s1:
        curr_hits.append("🟢 Current Month S1")
    if near_curr_r1:
        curr_hits.append("🔴 Current Month R1")

    if curr_hits:
        extra_last: List[str] = []
        if pd.notna(pm_s1) and pm_s1 > 0 and abs(ltp - float(pm_s1)) / float(pm_s1) <= tol_pct:
            extra_last.append("Last-M S1")
        if pd.notna(pm_r1) and pm_r1 > 0 and abs(ltp - float(pm_r1)) / float(pm_r1) <= tol_pct:
            extra_last.append("Last-M R1")
        label = " | ".join(curr_hits)
        if extra_last:
            label = f"{label} (+ {', '.join(extra_last)})"
        return True, label

    # Positional fallback when user toggles "All Stocks"
    if pd.notna(m_r1) and ltp > float(m_r1):
        return False, "🚀 Above Current R1"
    if pd.notna(m_s1) and ltp < float(m_s1):
        return False, "🔻 Below Current S1"
    return False, "⚖️ Between S1 & R1"


def _next_month_str(base_label: str, fallback: str = "Current Month") -> str:
    try:
        dt = pd.to_datetime(base_label, format="%B %Y")
        return (dt.to_period("M") + 1).to_timestamp().strftime("%B %Y")
    except Exception:
        return fallback


# ----------------- Header & Title -----------------
active_month_label = df_raw["Month_Label"].iloc[0] if "Month_Label" in df_raw.columns else "Active Prior Month"
prev_month_label = df_raw["Prev_Month_Label"].iloc[0] if "Prev_Month_Label" in df_raw.columns else "Previous Month"
next_month_label = df_raw["Next_Month_Label"].iloc[0] if "Next_Month_Label" in df_raw.columns else "Next Month (Projected)"
current_trading_month = _next_month_str(active_month_label)

if not show_full_dashboard:
    ui_theme.render_page_header(
        "🎯 Monthly Pivot Watchlist",
        subtitle=f"Last Month Ref: {prev_month_label} OHLC • Tolerance: ±{proximity_tol_pct * 100:.2f}%",
        meta_badge=f"Active: {current_trading_month}",
    )

    _sp_c1, _sp_c2 = st.columns([2.2, 1.2])
    with _sp_c1:
        view_mode = st.radio(
            "Filter:",
            ["Only Current Month S1 or R1 Matches", "All Stocks"],
            index=0,
            horizontal=True,
            key="simple_s1_r1_filter",
        )
    with _sp_c2:
        p5_simple_mode = st.selectbox(
            "Table / Mobile View",
            options=["📊 Full Table", "📋 Compact (6 Cols)", "📱 Signal Cards"],
            index=0,
            key="p5_simple_view_mode",
        )

    df_simple = apply_common_filters(df_raw)
    statuses = df_simple.apply(lambda r: _evaluate_simple_s1_r1_status(r, proximity_tol_pct), axis=1)
    df_simple["_is_s1_r1_hit"] = [s[0] for s in statuses]
    df_simple["_s1_r1_status"] = [s[1] for s in statuses]

    if view_mode == "Only Current Month S1 or R1 Matches":
        df_simple = df_simple[df_simple["_is_s1_r1_hit"] == True].copy()

    df_simple = df_simple.sort_values(
        by=["_is_s1_r1_hit", "Symbol"], ascending=[False, True]
    ).reset_index(drop=True)

    if df_simple.empty:
        ui_theme.render_empty_state_card(
            title="No Current Month S1 or R1 Matches",
            message="No stocks currently near/at Current Month's S1 or R1 within the selected tolerance. Switch filter to 'All Stocks' above.",
            icon="🎯",
        )
    else:
        disp_simple = pd.DataFrame()
        disp_simple["Symbol"] = df_simple["Symbol"]
        disp_simple["Current Month S1 / R1"] = df_simple["_s1_r1_status"]
        disp_simple["Current (₹)"] = df_simple["LTP"].map(_fmt_inr)
        disp_simple["Last-M Closing (₹)"] = df_simple["Prev_M_Close"].map(_fmt_inr)
        disp_simple["Current-M S1 (₹)"] = df_simple["Monthly_S1"].map(_fmt_inr)
        disp_simple["Current-M R1 (₹)"] = df_simple["Monthly_R1"].map(_fmt_inr)
        disp_simple["Last-M S1 (₹)"] = df_simple["Prev_Monthly_S1"].map(_fmt_inr)
        disp_simple["Last-M R1 (₹)"] = df_simple["Prev_Monthly_R1"].map(_fmt_inr)
        disp_simple = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            disp_simple, source_df=df_simple, currency="₹", preformatted=True,
        )

        if p5_simple_mode == "📱 Signal Cards":
            _sc_df = df_simple.copy()
            _sc_df["Trigger_Signals"] = _sc_df["_s1_r1_status"]
            _sc_df["Monthly R1 (₹)"] = _sc_df["Monthly_R1"]
            ui_theme.render_signal_cards_grid(_sc_df, max_cards=25)
        elif p5_simple_mode == "📋 Compact (6 Cols)":
            _c_cols = [c for c in ["Symbol", "Current (₹)", "30W Regime", "Current Month S1 / R1", "Current-M S1 (₹)", "Current-M R1 (₹)"] if c in disp_simple.columns]
            st.dataframe(disp_simple[_c_cols], width="stretch", hide_index=True)
        else:
            st.dataframe(disp_simple, width="stretch", hide_index=True)

        st.download_button(
            label="📥 Export Current Month S1 / R1 Watchlist (CSV)",
            data=disp_simple.to_csv(index=False).encode("utf-8"),
            file_name=f"monthly_s1_r1_watchlist_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_simple_s1_r1",
        )
    ui_theme.render_mobile_back_to_top_fab("p5-top-anchor", label="↑ Top")
    st.stop()

ui_theme.render_page_header(
    "🎯 Monthly Pivot Watchlist & Macro Radar",
    subtitle=f"Ref: {prev_month_label} • Forward: {next_month_label} • Tol: ±{proximity_tol_pct * 100:.2f}%",
    meta_badge=f"Base: {active_month_label}",
)


# ----------------- Visual Alert Notification Banners (Point 4) -----------------
df_pp_r1_alerts = df_raw[df_raw.get("Has_Pivot_Or_R1_Trigger", False) == True].copy()
df_s1_alerts = df_raw[df_raw.get("Has_S1_Trigger", False) == True].copy()
df_next_alerts = df_raw[df_raw.get("Is_Next_Month_Notify", False) == True].copy()

if not df_pp_r1_alerts.empty:
    pills = "".join(
        f'<span class="pill-badge">🔔 {r["Symbol"]} (₹{r["LTP"]:,.1f} • {r["Trigger_Signals"]})</span>'
        for _, r in df_pp_r1_alerts.head(12).iterrows()
    )
    extra_note = f" <i>(+{len(df_pp_r1_alerts) - 12} more in Part V tab)</i>" if len(df_pp_r1_alerts) > 12 else ""
    st.markdown(f"""
    <div class="alert-banner-r1">
        <div style="font-weight: 800; font-size: 0.95rem; color: #93C5FD; margin-bottom: 6px;">
            🚨 LIVE ALERT: {len(df_pp_r1_alerts)} Stock(s) Triggered Monthly Pivot (PP) or Monthly R1 (Option A)
        </div>
        <div>{pills}{extra_note}</div>
    </div>
    """, unsafe_allow_html=True)

if not df_s1_alerts.empty:
    s1_pills = "".join(
        f'<span class="pill-badge">🟢 {r["Symbol"]} (₹{r["LTP"]:,.1f} • {r["Trigger_Signals"]})</span>'
        for _, r in df_s1_alerts.head(10).iterrows()
    )
    extra_s1 = f" <i>(+{len(df_s1_alerts) - 10} more)</i>" if len(df_s1_alerts) > 10 else ""
    st.markdown(f"""
    <div class="alert-banner-s1">
        <div style="font-weight: 800; font-size: 0.95rem; color: #6EE7B7; margin-bottom: 6px;">
            🟢 S1 SUPPORT ALERT: {len(df_s1_alerts)} Stock(s) Testing or Bouncing off Active / Last-Month S1
        </div>
        <div>{s1_pills}{extra_s1}</div>
    </div>
    """, unsafe_allow_html=True)

if not df_next_alerts.empty:
    nxt_pills = "".join(
        f'<span class="pill-badge">🔮 {r["Symbol"]} (Next PP: ₹{r["Next_Month_PP"]:,.1f} • {r["Next_Month_Notify_Reason"]})</span>'
        for _, r in df_next_alerts.head(10).iterrows()
    )
    extra_nxt = f" <i>(+{len(df_next_alerts) - 10} more in Part V tab)</i>" if len(df_next_alerts) > 10 else ""
    st.markdown(f"""
    <div class="alert-banner-next">
        <div style="font-weight: 800; font-size: 0.95rem; color: #E9D5FF; margin-bottom: 6px;">
            🔮 NEXT-MONTH NOTIFY ({next_month_label}): {len(df_next_alerts)} Stock(s) At/Crossing Projected Pivot or R1
        </div>
        <div>{nxt_pills}{extra_nxt}</div>
    </div>
    """, unsafe_allow_html=True)


# ----------------- Top Metric Ribbon -----------------
total_scanned = len(df_raw)
pp_r1_trig_cnt = len(df_pp_r1_alerts)
s1_trig_cnt = len(df_s1_alerts)
breakout_count = int(df_raw["Is_Macro_Breakout"].sum())
next_notify_cnt = len(df_next_alerts)

ui_theme.render_bento_kpi_grid(
    [
        {"label": "Total Scanned", "value": total_scanned, "color": "#64B5F6"},
        {"label": "Pivot / R1 Triggers", "value": pp_r1_trig_cnt, "color": "#3B82F6"},
        {"label": "S1 / Last-M S1 Triggers", "value": s1_trig_cnt, "color": "#26A69A"},
        {"label": "Above R2 (Breakouts)", "value": breakout_count, "color": "#AB47BC"},
        {"label": "Next-M Pivot/R1 Notify", "value": next_notify_cnt, "color": "#F59E0B"},
    ],
    desktop_cols=5,
    mobile_cols=2,
    margin_bottom="14px",
)


# ----------------- Progressive Navigation & Mobile View Switcher -----------------
p5_view_mode = st.selectbox(
    "Table / Mobile View",
    options=["📊 Full Table", "📋 Compact (6 Cols)", "📱 Signal Cards"],
    index=0,
    key="p5_view_mode",
)
_p5_sections = [
    "🔴 Part I: Monthly Resistance Radar (R1 & R2)",
    "🟢 Part II: Monthly Support Radar (S1 & S2)",
    "🗺️ Part III: Universe & Last-Month Comparison",
    "⚡ Part IV: Macro Range Breakouts (> R2 / < S2)",
    "🔔 Part V: Live Triggers & Next-Month Forward Watchlist",
]
_p5_active = st.segmented_control(
    "Monthly Pivot Section",
    options=_p5_sections,
    default=_p5_sections[0],
    required=True,
    key="p5_main_seg",
    label_visibility="collapsed",
) or _p5_sections[0]


# ----------------- TAB 1: Resistance Radar (R1 & R2) -----------------
if _p5_active == _p5_sections[0]:
    st.markdown("### 🔴 Stocks Near or Inside Monthly Resistance (R1 & R2)")
    st.markdown(
        f"Displays stocks within **±{proximity_tol_pct * 100:.2f}%** of Monthly R1/R2, in the **R1–R2 Supply Zone**, "
        f"alongside **Historical Last Month R1/R2** and live **Option A Trigger** status."
    )

    df_res = df_raw[df_raw["Is_Testing_Resistance"] | (df_raw["Zone_Category"] == "Zone_R1_R2")].copy()
    df_res = apply_common_filters(df_res)
    df_res = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
        df_res, stage0_cfg_mp["primary_regime"], direction_cols=["Trigger_Signals"],
    )

    if df_res.empty:
        st.info("No stocks currently testing Monthly R1 or R2 within the selected tolerance.")
    else:
        display_res = pd.DataFrame()
        display_res["Symbol"] = df_res["Symbol"]
        display_res["LTP (₹)"] = df_res["LTP"].map(_fmt_inr)
        display_res["Chg %"] = df_res["Chg%"].map(_fmt_pct)
        display_res["Trigger Signal"] = df_res["Trigger_Signals"]
        display_res["Pivot Trend"] = df_res["Monthly_Pivot_Trend"]
        display_res["Monthly R1 (₹)"] = df_res["Monthly_R1"].map(_fmt_inr)
        display_res["Dist R1 %"] = df_res["Dist_R1%"].map(_fmt_pct)
        display_res["Monthly R2 (₹)"] = df_res["Monthly_R2"].map(_fmt_inr)
        display_res["Last-M R1 (₹)"] = df_res["Prev_Monthly_R1"].map(_fmt_inr)
        display_res["Last-M R2 (₹)"] = df_res["Prev_Monthly_R2"].map(_fmt_inr)
        display_res["Monthly PP (₹)"] = df_res["Monthly_PP"].map(_fmt_inr)
        display_res = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            display_res, source_df=df_res, currency="₹", preformatted=True,
        )

        if p5_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(df_res, max_cards=25)
        elif p5_view_mode == "📋 Compact (6 Cols)":
            st.dataframe(display_res[ui_theme.get_compact_table_columns("monthly_pivot", display_res.columns.tolist())], width="stretch", hide_index=True)
        else:
            st.dataframe(display_res, width="stretch", hide_index=True)

        csv_res = df_res.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Monthly Resistance Watchlist (CSV)",
            data=csv_res,
            file_name=f"monthly_resistance_radar_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_res"
        )


# ----------------- TAB 2: Support Radar (S1 & S2) -----------------
elif _p5_active == _p5_sections[1]:
    st.markdown("### 🟢 Stocks Near or Inside Monthly Support (S1 & S2)")
    st.markdown(
        f"Displays stocks within **±{proximity_tol_pct * 100:.2f}%** of Monthly S1/S2 (or Last Month's S1), "
        f"in the **S1–S2 Demand Zone**, with live **Option A Trigger** status."
    )

    df_sup = df_raw[
        df_raw["Is_Testing_Support"] | (df_raw["Zone_Category"] == "Zone_S1_S2") | df_raw["Has_S1_Trigger"]
    ].copy()
    df_sup = apply_common_filters(df_sup)
    df_sup = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
        df_sup, stage0_cfg_mp["primary_regime"], direction_cols=["Trigger_Signals"],
    )

    if df_sup.empty:
        st.info("No stocks currently testing Monthly S1 or S2 within the selected tolerance.")
    else:
        display_sup = pd.DataFrame()
        display_sup["Symbol"] = df_sup["Symbol"]
        display_sup["LTP (₹)"] = df_sup["LTP"].map(_fmt_inr)
        display_sup["Chg %"] = df_sup["Chg%"].map(_fmt_pct)
        display_sup["Trigger Signal"] = df_sup["Trigger_Signals"]
        display_sup["Pivot Trend"] = df_sup["Monthly_Pivot_Trend"]
        display_sup["Monthly S1 (₹)"] = df_sup["Monthly_S1"].map(_fmt_inr)
        display_sup["Dist S1 %"] = df_sup["Dist_S1%"].map(_fmt_pct)
        display_sup["Monthly S2 (₹)"] = df_sup["Monthly_S2"].map(_fmt_inr)
        display_sup["Last-M S1 (₹)"] = df_sup["Prev_Monthly_S1"].map(_fmt_inr)
        display_sup["Last-M S2 (₹)"] = df_sup["Prev_Monthly_S2"].map(_fmt_inr)
        display_sup["Monthly PP (₹)"] = df_sup["Monthly_PP"].map(_fmt_inr)
        display_sup = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            display_sup, source_df=df_sup, currency="₹", preformatted=True,
        )

        if p5_view_mode == "📱 Signal Cards":
            ui_theme.render_signal_cards_grid(df_sup, max_cards=25)
        elif p5_view_mode == "📋 Compact (6 Cols)":
            st.dataframe(display_sup[[c for c in ["Symbol", "LTP (₹)", "Chg %", "30W Regime", "Trigger Signal", "Monthly S1 (₹)"] if c in display_sup.columns]], width="stretch", hide_index=True)
        else:
            st.dataframe(display_sup, width="stretch", hide_index=True)

        csv_sup = df_sup.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Monthly Support Watchlist (CSV)",
            data=csv_sup,
            file_name=f"monthly_support_radar_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_sup"
        )


# ----------------- TAB 3: Universe Macro Levels Matrix & Last-Month Comparison -----------------
elif _p5_active == _p5_sections[2]:
    st.markdown("### 🗺️ Universe Macro Levels Matrix & Historical Last-Month Comparison")
    st.markdown(
        f"Compares **Active Monthly Pivots ({active_month_label})** side-by-side against "
        f"**Last Month Historical Pivots ({prev_month_label})** for all scanned F&O symbols."
    )

    df_mat = df_raw.copy()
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

    df_mat = apply_common_filters(df_mat)

    if df_mat.empty:
        st.info("No stocks match the selected matrix filter.")
    else:
        display_mat = pd.DataFrame()
        display_mat["Symbol"] = df_mat["Symbol"]
        display_mat["LTP (₹)"] = df_mat["LTP"].map(_fmt_inr)
        display_mat["Chg %"] = df_mat["Chg%"].map(_fmt_pct)
        display_mat["Macro Zone"] = df_mat["Macro_Zone"]
        display_mat["Pivot Trend"] = df_mat["Monthly_Pivot_Trend"]
        display_mat["Live Trigger"] = df_mat["Trigger_Signals"]
        display_mat["Monthly PP (₹)"] = df_mat["Monthly_PP"].map(_fmt_inr)
        display_mat["Monthly R1 (₹)"] = df_mat["Monthly_R1"].map(_fmt_inr)
        display_mat["Monthly R2 (₹)"] = df_mat["Monthly_R2"].map(_fmt_inr)
        display_mat["Monthly S1 (₹)"] = df_mat["Monthly_S1"].map(_fmt_inr)
        display_mat["Monthly S2 (₹)"] = df_mat["Monthly_S2"].map(_fmt_inr)
        display_mat["Last-M PP (₹)"] = df_mat["Prev_Monthly_PP"].map(_fmt_inr)
        display_mat["Last-M R1 (₹)"] = df_mat["Prev_Monthly_R1"].map(_fmt_inr)
        display_mat["Last-M R2 (₹)"] = df_mat["Prev_Monthly_R2"].map(_fmt_inr)
        display_mat["Last-M S1 (₹)"] = df_mat["Prev_Monthly_S1"].map(_fmt_inr)
        display_mat["Last-M S2 (₹)"] = df_mat["Prev_Monthly_S2"].map(_fmt_inr)

        if include_camarilla and "Monthly_Cam_H3" in df_mat.columns:
            display_mat["Cam H3 (₹)"] = df_mat["Monthly_Cam_H3"].map(_fmt_inr)
            display_mat["Cam H4 (₹)"] = df_mat["Monthly_Cam_H4"].map(_fmt_inr)
            display_mat["Cam L3 (₹)"] = df_mat["Monthly_Cam_L3"].map(_fmt_inr)
            display_mat["Cam L4 (₹)"] = df_mat["Monthly_Cam_L4"].map(_fmt_inr)
        display_mat = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            display_mat, source_df=df_mat, currency="₹", preformatted=True,
        )

        st.dataframe(display_mat, width="stretch", hide_index=True)

        csv_mat = df_mat.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Complete Macro & Historical Comparison Matrix (CSV)",
            data=csv_mat,
            file_name=f"monthly_macro_matrix_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_mat"
        )


# ----------------- TAB 4: Macro Breakout Radar -----------------
elif _p5_active == _p5_sections[3]:
    st.markdown("### ⚡ Macro Range Breakouts & Breakdowns")
    st.markdown("Identifies extreme statistical expansion beyond Monthly R2 (Bullish Macro Breakout) or below Monthly S2 (Bearish Macro Breakdown).")

    _p5_dir_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_cfg_mp["primary_regime"])
    if _p5_dir_bias == "BULL":
        df_bo = df_raw[df_raw["Is_Macro_Breakout"] == True].copy()
    elif _p5_dir_bias == "BEAR":
        df_bo = df_raw[df_raw["Is_Macro_Breakdown"] == True].copy()
    else:
        df_bo = df_raw[df_raw["Is_Macro_Breakout"] | df_raw["Is_Macro_Breakdown"]].copy()
    df_bo = apply_common_filters(df_bo)

    if df_bo.empty:
        st.info("No stocks currently outside the monthly R2/S2 statistical boundaries.")
    else:
        display_bo = pd.DataFrame()
        display_bo["Symbol"] = df_bo["Symbol"]
        display_bo["LTP (₹)"] = df_bo["LTP"].map(_fmt_inr)
        display_bo["Chg %"] = df_bo["Chg%"].map(_fmt_pct)
        display_bo["Breakout Status"] = df_bo.apply(
            lambda r: "🚀 Macro Bullish Breakout (> R2)" if r["Is_Macro_Breakout"] else "🔻 Macro Bearish Breakdown (< S2)",
            axis=1
        )
        display_bo["Pivot Trend"] = df_bo["Monthly_Pivot_Trend"]
        display_bo["Monthly R2 (₹)"] = df_bo["Monthly_R2"].map(_fmt_inr)
        display_bo["Dist Above R2 %"] = df_bo["Dist_R2%"].map(_fmt_pct)
        display_bo["Monthly S2 (₹)"] = df_bo["Monthly_S2"].map(_fmt_inr)
        display_bo["Dist Below S2 %"] = df_bo["Dist_S2%"].map(_fmt_pct)
        display_bo["Prev Month High (₹)"] = df_bo["Prev_M_High"].map(_fmt_inr)
        display_bo["Prev Month Low (₹)"] = df_bo["Prev_M_Low"].map(_fmt_inr)
        display_bo = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
            display_bo, source_df=df_bo, currency="₹", preformatted=True,
        )

        st.dataframe(display_bo, width="stretch", hide_index=True)

        csv_bo = df_bo.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Macro Breakout/Breakdown Watchlist (CSV)",
            data=csv_bo,
            file_name=f"monthly_macro_breakouts_{datetime.date.today()}.csv",
            mime="text/csv",
            key="btn_csv_bo"
        )


# ----------------- TAB 5: Live Triggers & Forward Next-Month Watchlist -----------------
else:
    st.markdown("### 🔔 Live Option A Triggers & Projected Next-Month Watchlist")

    _p5_sub_opts = [
        "⚡ Option A Live Triggers (S1 / Pivot / R1)",
        "🔮 Projected Next-Month Forward Watchlist & Notify",
    ]
    _p5_sub_active = st.segmented_control(
        "Trigger / Next-Month View",
        options=_p5_sub_opts,
        default=_p5_sub_opts[0],
        required=True,
        key="p5_sub_seg",
        label_visibility="collapsed",
    ) or _p5_sub_opts[0]

    if _p5_sub_active == _p5_sub_opts[0]:
        st.markdown("#### Active Option A Triggers: Monthly S1 (Active + Last Month), Monthly Pivot (PP), & Monthly R1")
        trig_filter = st.radio(
            "Filter Trigger Type:",
            ["All Live Triggers", "Pivot (PP) & R1 Triggers Only", "S1 & Last-Month S1 Triggers Only"],
            horizontal=True
        )
        if trig_filter == "Pivot (PP) & R1 Triggers Only":
            df_trig = df_raw[df_raw["Has_Pivot_Or_R1_Trigger"] == True].copy()
        elif trig_filter == "S1 & Last-Month S1 Triggers Only":
            df_trig = df_raw[df_raw["Has_S1_Trigger"] == True].copy()
        else:
            df_trig = df_raw[df_raw["Has_Any_Trigger"] == True].copy()

        df_trig = apply_common_filters(df_trig)
        df_trig = dual_30w_sma_gatekeeper_engine.filter_df_by_regime_direction(
            df_trig, stage0_cfg_mp["primary_regime"], direction_cols=["Trigger_Signals"],
        )

        if df_trig.empty:
            st.info("No stocks currently matching the selected Option A Monthly S1 / Pivot / R1 trigger criteria.")
        else:
            disp_trig = pd.DataFrame()
            disp_trig["Symbol"] = df_trig["Symbol"]
            disp_trig["LTP (₹)"] = df_trig["LTP"].map(_fmt_inr)
            disp_trig["Chg %"] = df_trig["Chg%"].map(_fmt_pct)
            disp_trig["Active Trigger(s)"] = df_trig["Trigger_Signals"]
            disp_trig["Pivot Trend"] = df_trig["Monthly_Pivot_Trend"]
            disp_trig["Monthly S1 (₹)"] = df_trig["Monthly_S1"].map(_fmt_inr)
            disp_trig["Last-M S1 (₹)"] = df_trig["Prev_Monthly_S1"].map(_fmt_inr)
            disp_trig["Monthly PP (₹)"] = df_trig["Monthly_PP"].map(_fmt_inr)
            disp_trig["Monthly R1 (₹)"] = df_trig["Monthly_R1"].map(_fmt_inr)
            disp_trig = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                disp_trig, source_df=df_trig, currency="₹", preformatted=True,
            )

            st.dataframe(disp_trig, width="stretch", hide_index=True)

            st.download_button(
                label="📥 Export Live Monthly Triggers (CSV)",
                data=df_trig.to_csv(index=False).encode("utf-8"),
                file_name=f"monthly_live_triggers_{datetime.date.today()}.csv",
                mime="text/csv",
                key="btn_csv_trig"
            )

    else:
        st.markdown(f"#### 🔮 Forward Next-Month Projected Watchlist ({next_month_label})")
        st.caption(
            "Dynamically projects Next Month's Pivot, R1, R2, S1, S2 from current month-to-date High, Low, and Close. "
            "Notifies when LTP crosses/tests Projected Pivot or R1, or when Projected CPR Width < 1.0% (Monthly Squeeze)."
        )

        only_notified = st.checkbox("Show Only Next-Month Pivot / R1 Notified Stocks", value=False)
        df_nxt = df_raw[df_raw["Is_Next_Month_Notify"] == True].copy() if only_notified else df_raw.copy()
        df_nxt = apply_common_filters(df_nxt)

        if df_nxt.empty:
            st.info("No stocks currently triggering Next-Month Pivot / R1 notifications.")
        else:
            disp_nxt = pd.DataFrame()
            disp_nxt["Symbol"] = df_nxt["Symbol"]
            disp_nxt["LTP (₹)"] = df_nxt["LTP"].map(_fmt_inr)
            disp_nxt["Chg %"] = df_nxt["Chg%"].map(_fmt_pct)
            disp_nxt["Notify Alert"] = df_nxt["Next_Month_Notify_Reason"]
            disp_nxt["Next-M Trend"] = df_nxt["Next_Month_Trend"]
            disp_nxt["Next-M PP (₹)"] = df_nxt["Next_Month_PP"].map(_fmt_inr)
            disp_nxt["Next-M R1 (₹)"] = df_nxt["Next_Month_R1"].map(_fmt_inr)
            disp_nxt["Next-M R2 (₹)"] = df_nxt["Next_Month_R2"].map(_fmt_inr)
            disp_nxt["Next-M S1 (₹)"] = df_nxt["Next_Month_S1"].map(_fmt_inr)
            disp_nxt["Next-M S2 (₹)"] = df_nxt["Next_Month_S2"].map(_fmt_inr)
            disp_nxt["Next-M CPR Width %"] = df_nxt["Next_Month_CPR_Width%"].map(
                lambda x: f"{float(x):.3f}%" if pd.notna(x) else "N/A"
            )
            disp_nxt = dual_30w_sma_gatekeeper_engine.attach_30w_columns_near_price(
                disp_nxt, source_df=df_nxt, currency="₹", preformatted=True,
            )

            st.dataframe(disp_nxt, width="stretch", hide_index=True)

            st.download_button(
                label="📥 Export Projected Next-Month Watchlist (CSV)",
                data=df_nxt.to_csv(index=False).encode("utf-8"),
                file_name=f"next_month_projected_pivots_{datetime.date.today()}.csv",
                mime="text/csv",
                key="btn_csv_nxt"
            )

ui_theme.render_mobile_back_to_top_fab("p5-top-anchor", label="↑ Top")
