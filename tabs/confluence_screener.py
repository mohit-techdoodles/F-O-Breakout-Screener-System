"""
Module: tabs/confluence_screener.py
Developer Specification Section 5 & 5.1: Dedicated Confluence Screener & Swing Playbook Tab

Wrapped in `@st.fragment` so filtering and row selection never trigger full-app reruns:
  1. Top Control Ribbon: Direction (BOTH/LONG/SHORT), Min Score (auto 80 if Breadth < 35%, else 70),
     Friday Confirmed toggle, Hide Snoozed toggle, multi-select Playbook st.pills.
  2. Ranked Confluence Leaderboard: single-row selectable st.dataframe sorted by confluence_score DESC,
     abs_ext_atr ASC, with ProgressColumn & round-number nudged Structural Stop.
  3. Lazy-Loaded Execution Drawer: triggered only on row click, loading 200 bars of OHLCV via
     `load_ohlcv_fn` and delegating deep-dive chart / guardrails / F&O lot sizing to `render_deep_dive_fn`.
"""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
import pandas as pd
import streamlit as st

from confluence_screener_engine import PLAYBOOK_LABELS


def _render_default_execution_drawer(
    row: pd.Series,
    ohlcv_df: Optional[pd.DataFrame],
) -> None:
    """Fallback Lazy-Loaded Execution Drawer if caller does not supply custom `render_deep_dive_fn`."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import dual_30w_sma_gatekeeper_engine

    sym = str(row.get("ticker", row.get("Symbol", "N/A")))
    pb_lbl = str(row.get("playbook_display", row.get("Playbook_Tag", "Watchlist")))
    bias = str(row.get("bias", "LONG"))
    w_conf = str(row.get("weekly_confirm_status", "") or "")
    pilot_cap = float(row.get("pilot_size_cap", 1.0) or 1.0)

    dual_30w_sma_gatekeeper_engine.render_stage0_deep_dive_warnings(row)
    if w_conf.startswith("UNCONFIRMED") or pilot_cap < 1.0:
        st.warning(
            f"⚠️ **50% Pilot Sizing Cap Enforced (`{w_conf}`):** "
            f"Mid-week cross not yet locked on Friday close; cap F&O lot allocation to **50%**."
        )

    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Playbook", pb_lbl)
    c_m2.metric("Score", f"{int(row.get('confluence_score', 0) or 0)}/100", f"Sub-Stage {row.get('sub_stage', 'N/A')}")
    c_m3.metric("Structural Stop (Nudged)", f"₹{float(row.get('structural_stop', 0) or 0):,.2f}", f"{bias}")
    c_m4.metric("Clear Air / Base", f"{row.get('clear_air_tag', 'N/A')}", f"{int(row.get('base_weeks', 0) or 0)}W Base")

    stk_atr = row.get("Stock_30W_ATR_Mult", row.get("ext_atr", np.nan))
    sec_atr = row.get("Sector_30W_ATR_Mult", np.nan)
    if pd.notna(stk_atr):
        fig_rb = dual_30w_sma_gatekeeper_engine.build_rubber_band_gauge_figure(
            stock_atr_mult=stk_atr,
            sector_atr_mult=sec_atr,
            stock_label=sym,
            sector_label=str(row.get("sector", "Sector")),
            stock_dist_pct=row.get("stock_dist_30w_pct", row.get("Stock_30W_Dist%")),
            sector_dist_pct=row.get("Sector_30W_Dist%"),
            compact=True,
        )
        st.plotly_chart(fig_rb, key=f"conf_rb_gauge_{sym}", width="stretch", config={"displayModeBar": False, "scrollZoom": False})

    if ohlcv_df is not None and not ohlcv_df.empty:
        c_slice = ohlcv_df.tail(200).copy()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24])
        fig.add_trace(
            go.Candlestick(
                x=c_slice.index, open=c_slice["Open"], high=c_slice["High"], low=c_slice["Low"], close=c_slice["Close"],
                name=sym, increasing_line_color="#00E676", decreasing_line_color="#FF5252",
            ),
            row=1, col=1,
        )
        dual_30w_sma_gatekeeper_engine.add_slope_colored_30w_sma_ribbon(
            fig, df_daily_full=ohlcv_df, plot_index=c_slice.index, row=1, col=1,
        )
        for lvl_key, lbl, color in (
            ("monthly_vah", "Monthly VAH", "#38BDF8"),
            ("monthly_val", "Monthly VAL", "#FB7185"),
            ("structural_stop", "Structural Stop", "#F59E0B"),
            ("target_1", "Target 1 (1.272)", "#10B981"),
        ):
            v = row.get(lvl_key, np.nan)
            if pd.notna(v) and float(v) > 0:
                fig.add_hline(y=float(v), line_dash="dot", line_color=color, annotation_text=lbl, row=1, col=1)
        if "Volume" in c_slice.columns:
            fig.add_trace(go.Bar(x=c_slice.index, y=c_slice["Volume"], name="Volume", marker_color="#455A64"), row=2, col=1)
        fig.update_layout(
            title=f"{sym} • Lazy-Loaded 200-Bar Chart + Slope-Colored 30W Ribbon + Money Zone",
            template="plotly_dark",
            height=440,
            margin=dict(l=8, r=8, t=34, b=12),
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(fig, key=f"conf_lazy_chart_{sym}", width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    else:
        st.info(f"Parquet OHLCV not cached locally for `{sym}` yet; run a live scan to populate lazy OHLCV history.")


@st.fragment
def render_confluence_screener_tab(
    snapshot_df: pd.DataFrame,
    market_breadth_pct: float,
    load_ohlcv_fn: Callable[[str], Optional[pd.DataFrame]],
    render_deep_dive_fn: Optional[Callable[[pd.Series, Optional[pd.DataFrame]], None]] = None,
) -> None:
    """Render the dedicated Stan Weinstein + Money Zone + Fib Confluence Screener tab."""
    st.markdown("#### 🎯 Confluence Screener & Swing Playbooks (Stan Weinstein + Money Zone + Fib)")
    if snapshot_df is None or snapshot_df.empty:
        st.info("No F&O tickers available in the active snapshot.")
        return

    only_triggered = st.toggle(
        "Only Triggered Playbooks (L1–L3 / S1–S3)",
        value=True,
        key="conf_only_triggered",
        help="When enabled (Spec default), shows tickers with an active L1–L3 or S1–S3 playbook trigger; turn off to rank all Stage-0 aligned F&O candidates by Confluence Score.",
    )
    if only_triggered and "playbook" in snapshot_df.columns:
        df = snapshot_df[snapshot_df["playbook"].notna()].copy()
    else:
        df = snapshot_df.copy()

    breadth_val = float(market_breadth_pct) if pd.notna(market_breadth_pct) else 50.0
    default_min = 80 if breadth_val < 35.0 else 70

    c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.2, 1.4])
    with c1:
        bias = st.segmented_control("Direction", ["BOTH", "LONG", "SHORT"], default="BOTH", key="conf_bias") or "BOTH"
    with c2:
        min_score = st.slider("Min Score", 0, 100, default_min, step=5, key="conf_min_score")
    with c3:
        fri_only = st.toggle("Friday Confirmed", value=False, key="conf_fri_only")
    with c4:
        hide_snz = st.toggle("Hide Snoozed", value=True, key="conf_hide_snz")

    picked = st.pills(
        "Playbooks",
        list(PLAYBOOK_LABELS.keys()),
        format_func=lambda k: PLAYBOOK_LABELS[k],
        selection_mode="multi",
        key="conf_pb",
    )

    if bias != "BOTH" and "bias" in df.columns:
        df = df[df["bias"].astype(str).str.upper() == bias]
    if picked and "playbook" in df.columns:
        df = df[df["playbook"].isin(picked)]
    if fri_only and "weekly_confirm_status" in df.columns:
        df = df[df["weekly_confirm_status"].isin(["CONFIRMED_BULL", "CONFIRMED_BEAR"])]
    if hide_snz and "ticker" in df.columns:
        df = df[~df["ticker"].isin(st.session_state.get("snoozed_today", set()))]

    if "confluence_score" in df.columns:
        df = df[pd.to_numeric(df["confluence_score"], errors="coerce").fillna(0) >= min_score]
    sort_cols = [c for c in ("confluence_score", "abs_ext_atr") if c in df.columns]
    if sort_cols:
        asc = [False if c == "confluence_score" else True for c in sort_cols]
        df = df.sort_values(sort_cols, ascending=asc).reset_index(drop=True)

    if df.empty:
        st.info("No F&O tickers match the active Confluence filters. Try lowering `Min Score` or toggling off `Only Triggered Playbooks` above.")
        return

    df["playbook_display"] = df["playbook"].map(PLAYBOOK_LABELS).fillna("Watchlist Candidate") if "playbook" in df.columns else "Watchlist Candidate"
    disp_cols = [
        c for c in (
            "ticker", "sector", "Aligned_Regime", "Stock_30W_Slope%",
            "playbook_display", "confluence_score", "sub_stage", "clear_air_tag",
            "base_weeks", "stock_dist_30w_pct", "ext_atr", "close",
            "structural_stop", "target_1", "rr_ratio", "guardrail_summary",
        ) if c in df.columns
    ]

    sel = st.dataframe(
        df[disp_cols],
        key="confluence_leaderboard_table",
        width="stretch",
        height=min(480, max(220, 56 + len(df) * 36)),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "ticker": st.column_config.Column("Symbol", pinned=True),
            "sector": st.column_config.Column("Sector"),
            "Aligned_Regime": st.column_config.Column("30W Regime"),
            "Stock_30W_Slope%": st.column_config.NumberColumn("30W Slope %", format="%.2f%%"),
            "playbook_display": st.column_config.Column("Playbook"),
            "confluence_score": st.column_config.ProgressColumn("Confluence", min_value=0, max_value=100, format="%.0f"),
            "sub_stage": st.column_config.Column("Sub-Stage"),
            "clear_air_tag": st.column_config.Column("Clear Air"),
            "base_weeks": st.column_config.NumberColumn("Base (W)", format="%d"),
            "stock_dist_30w_pct": st.column_config.NumberColumn("30W Dist %", format="%.2f%%"),
            "ext_atr": st.column_config.NumberColumn("ATR Ext", format="%.2fx"),
            "close": st.column_config.NumberColumn("Close (₹)", format="₹%.2f"),
            "structural_stop": st.column_config.NumberColumn("Stop (Nudged ₹)", format="₹%.2f"),
            "target_1": st.column_config.NumberColumn("T1 (1.272 ₹)", format="₹%.2f"),
            "rr_ratio": st.column_config.NumberColumn("R:R", format="%.2fx"),
            "guardrail_summary": st.column_config.Column("Guardrails"),
        },
    )

    sel_rows = getattr(getattr(sel, "selection", None), "rows", None) or []
    if sel_rows and 0 <= sel_rows[0] < len(df):
        picked_row = df.iloc[sel_rows[0]]
        picked_sym = str(picked_row.get("ticker", picked_row.get("Symbol", "")))
        st.markdown("---")
        st.markdown(f"##### 🔍 Execution Drawer: **{picked_sym}** (`{picked_row.get('playbook_display', '')}`)")
        ohlcv_200 = load_ohlcv_fn(picked_sym) if load_ohlcv_fn else None
        if render_deep_dive_fn is not None:
            render_deep_dive_fn(picked_row, ohlcv_200)
        else:
            _render_default_execution_drawer(picked_row, ohlcv_200)
