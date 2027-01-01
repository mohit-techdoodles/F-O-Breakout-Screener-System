"""
Module: tabs/confluence_screener.py
Developer Specification Section 5, 5.1 & 5.2: Dedicated Confluence Screener & Swing Playbook Tab

Wrapped in `@st.fragment` so filtering and row selection never trigger full-app reruns:
  1. Global Control Bar & 3-State Slope Pills: Min Confluence Score slider (40-100; auto 80 if Breadth < 35%,
     else 70), Friday Confirmed Only, Hide Snoozed Today, Only Triggered Playbooks toggle, and multi-select
     30W SMA Slope Filter st.pills exposing RISING, FLAT, and FALLING (default RISING + FALLING).
  2. Dual Visible Filter Deck (Rising / Long Left | Falling / Short Right):
     - Rising / Long: L1-L3 pills, Block Climax Overbought (>= +4.5x ATR), Max Upside Dist Above 30W SMA (%)
     - Falling / Short: S1-S3 pills, Allow S3 Override (> 30W SMA), Block Capitulation (<= -4.0x ATR),
       Max Downside Dist Below 30W SMA (%), and static Asymmetric Vol: No 2x Gate badge.
  3. Split Leaderboards: Separate Long Setups & Falling / Short Setups sub-tabs with sector_slope_badge,
     stock_slope_badge, ProgressColumn Confluence Score, 30W Dist %, ATR Ext, LTP, Nudged Stop, T1, R:R,
     and Guardrails.
  4. Lazy-Loaded Execution Drawer: 200-bar OHLCV chart + Slope-Colored 30W SMA (Emerald/Grey/Coral) +
     Money Zone + Fib + Rubber-Band ATR Gauge + F&O Lot Sizer (50% pilot cap on UNCONFIRMED crosses).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd
import streamlit as st

import dual_30w_sma_gatekeeper_engine
import ui_theme
from confluence_screener_engine import (
    LONG_PLAYBOOKS,
    PLAYBOOK_LABELS,
    SHORT_PLAYBOOKS,
    SLOPE_LABELS,
)


def _render_default_execution_drawer(
    row: pd.Series,
    ohlcv_df: Optional[pd.DataFrame],
) -> None:
    """Fallback Lazy-Loaded Execution Drawer if caller does not supply custom `render_deep_dive_fn`."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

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

    is_mobile = bool(
        st.session_state.get("sv2_mobile_preset", False)
        or st.session_state.get("tab4_compact_chart", False)
        or st.session_state.get("sv2_view_mode", "") == "📱 Signal Cards"
    )
    ui_theme.render_bento_kpi_grid(
        [
            {"label": "Playbook", "value": pb_lbl, "color": "#38BDF8"},
            {"label": "Score", "value": f"{int(row.get('confluence_score', 0) or 0)}/100", "sub": f"Sub-Stage {row.get('sub_stage', 'N/A')}", "color": "#FACC15"},
            {"label": "Structural Stop", "value": f"₹{float(row.get('structural_stop', 0) or 0):,.2f}", "sub": bias, "color": "#FB7185"},
            {"label": "Clear Air / Base", "value": str(row.get("clear_air_tag", "N/A")), "sub": f"{int(row.get('base_weeks', 0) or 0)}W Base", "color": "#10B981"},
        ],
        desktop_cols=4,
        mobile_cols=2,
        margin_bottom="10px",
    )

    chart_cfg = ui_theme.get_mobile_chart_config(compact=is_mobile)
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
        st.plotly_chart(fig_rb, key=f"conf_rb_gauge_{sym}", width="stretch", config=chart_cfg)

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
            title=f"{sym} • 200-Bar Chart + Slope-Colored 30W Ribbon",
            template="plotly_dark",
            height=340 if is_mobile else 440,
            margin=dict(l=8, r=8, t=34, b=12),
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(fig, key=f"conf_lazy_chart_{sym}", width="stretch", config=chart_cfg)
    else:
        st.info(f"Parquet OHLCV not cached locally for `{sym}` yet; run a live scan to populate lazy OHLCV history.")


def _normalize_slope_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee stock_slope_state, stock_slope_badge & sector_slope_badge exist even on minimal fixtures."""
    out = df.copy()
    if "stock_slope_state" not in out.columns:
        if "Stock_30W_Slope" in out.columns:
            out["stock_slope_state"] = out["Stock_30W_Slope"].astype(str).str.upper()
        elif "Stock_30W_Slope%" in out.columns:
            sp = pd.to_numeric(out["Stock_30W_Slope%"], errors="coerce")
            out["stock_slope_state"] = np.where(sp >= 0.25, "RISING", np.where(sp <= -0.25, "FALLING", "FLAT"))
        else:
            reg_u = out.get("Aligned_Regime", pd.Series("", index=out.index)).astype(str).str.upper()
            out["stock_slope_state"] = np.where(reg_u.str.contains("2|BULL"), "RISING", np.where(reg_u.str.contains("4|BEAR"), "FALLING", "FLAT"))

    if "stock_slope_badge" not in out.columns:
        pct_col = out["stock_slope_4w_pct"] if "stock_slope_4w_pct" in out.columns else out.get("Stock_30W_Slope%", pd.Series(np.nan, index=out.index))
        out["stock_slope_badge"] = [
            dual_30w_sma_gatekeeper_engine.format_30w_slope_badge(st_v, p_v)
            for st_v, p_v in zip(out["stock_slope_state"], pct_col)
        ]

    if "sector_slope_state" not in out.columns:
        if "Sector_30W_Slope" in out.columns:
            out["sector_slope_state"] = out["Sector_30W_Slope"].astype(str).str.upper()
        elif "Sector_30W_Regime" in out.columns:
            sr = out["Sector_30W_Regime"].astype(str).str.upper()
            out["sector_slope_state"] = np.where(sr == "BULL", "RISING", np.where(sr == "BEAR", "FALLING", "FLAT"))
        else:
            out["sector_slope_state"] = out["stock_slope_state"]

    if "sector_slope_badge" not in out.columns:
        sec_pct = out["sector_slope_4w_pct"] if "sector_slope_4w_pct" in out.columns else out.get("Sector_30W_Slope%", pd.Series(np.nan, index=out.index))
        out["sector_slope_badge"] = [
            dual_30w_sma_gatekeeper_engine.format_30w_slope_badge(st_v, p_v)
            for st_v, p_v in zip(out["sector_slope_state"], sec_pct)
        ]
    return out


def _render_leaderboard_table(df_sub: pd.DataFrame, table_key: str) -> Optional[int]:
    """Render standardized selectable Confluence Leaderboard dataframe and return selected row index."""
    df_view = df_sub.copy()
    if "playbook" in df_view.columns:
        df_view["playbook_display"] = df_view["playbook"].map(PLAYBOOK_LABELS).fillna("Watchlist Candidate")
    else:
        df_view["playbook_display"] = "Watchlist Candidate"

    disp_cols = [
        c for c in (
            "ticker", "sector", "sector_slope_badge", "stock_slope_badge",
            "playbook_display", "confluence_score", "sub_stage", "clear_air_tag",
            "base_weeks", "stock_dist_30w_pct", "ext_atr", "close",
            "structural_stop", "target_1", "rr_ratio", "guardrail_summary",
        ) if c in df_view.columns
    ]

    view_mode = str(st.session_state.get("sv2_view_mode", "📊 Full Table") or "📊 Full Table")
    if view_mode == "📱 Signal Cards":
        ui_theme.render_signal_cards_grid(df_view, max_cards=25, selected_sym=st.session_state.get("selected_ticker"))
        if not df_view.empty and "ticker" in df_view.columns:
            sym_opts = ["— Select Stock to Inspect Chart & Lot Sizer —"] + df_view["ticker"].astype(str).tolist()
            picked_opt = st.selectbox(
                "📱 Inspect Execution Drawer",
                options=sym_opts,
                index=0,
                key=f"{table_key}_mobile_pick",
            )
            if picked_opt != sym_opts[0]:
                hits = df_view.index[df_view["ticker"].astype(str) == picked_opt].tolist()
                if hits:
                    return int(hits[0])
        return None

    if view_mode == "📋 Compact (6 Cols)":
        disp_cols = ui_theme.get_compact_table_columns("playbooks", disp_cols)

    sel = st.dataframe(
        df_view[disp_cols],
        key=table_key,
        width="stretch",
        height=min(460, max(220, 56 + len(df_view) * 36)),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "ticker": st.column_config.Column("Symbol", pinned=True),
            "sector": st.column_config.Column("Sector"),
            "sector_slope_badge": st.column_config.Column("Sector Slope"),
            "stock_slope_badge": st.column_config.Column("Stock Slope"),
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
    return int(sel_rows[0]) if sel_rows and 0 <= sel_rows[0] < len(df_view) else None


@st.fragment
def render_confluence_screener_tab(
    snapshot_df: pd.DataFrame,
    market_breadth_pct: float,
    load_ohlcv_fn: Callable[[str], Optional[pd.DataFrame]],
    render_deep_dive_fn: Optional[Callable[[pd.Series, Optional[pd.DataFrame]], None]] = None,
    ad_breadth_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Render Dual-Deck Stan Weinstein + Money Zone + Fib Confluence Screener tab (Spec Sec 5 / 5.1 / 5.2)."""
    st.markdown("#### 🎯 Confluence Screener & Swing Playbooks (Stan Weinstein + Money Zone + Fib)")
    if snapshot_df is None or snapshot_df.empty:
        st.info("No F&O tickers available in the active snapshot.")
        return

    df_base = _normalize_slope_columns(snapshot_df)
    breadth_val = float(market_breadth_pct) if pd.notna(market_breadth_pct) else 50.0
    ad_sum = dict(ad_breadth_summary or {})
    ad_mom_val = pd.to_numeric(ad_sum.get("weinstein_mom_idx", np.nan), errors="coerce")
    is_ad_bear = bool(pd.notna(ad_mom_val) and float(ad_mom_val) < 0.0)
    is_ad_div = bool(ad_sum.get("bearish_ad_divergence", False))
    woe_score = ad_sum.get("woe_score")
    woe_tier = str(ad_sum.get("woe_tier", "") or "").upper()
    woe_action = str(ad_sum.get("woe_action", "") or "")
    woe_pref = str(ad_sum.get("woe_preferred_playbook", "") or "")
    n_struct_lbl = str(ad_sum.get("nifty_structure_label", "") or "")
    auto_s3_on = bool(is_ad_div or ad_sum.get("auto_enable_s3_override", False))

    if woe_tier == "BEAR_CONFIRMED":
        default_min = 85
    elif breadth_val < 35.0 or is_ad_bear:
        default_min = 80
    elif woe_tier == "NEUTRAL_MIXED":
        default_min = 75
    else:
        default_min = 70

    if woe_tier == "BEAR_CONFIRMED":
        st.warning(
            f"📉 **0–1 (`BEAR_CONFIRMED`) • {n_struct_lbl}:** "
            f"{woe_action or 'Long Min Score auto-raised to 85+ and Falling / Short Setups prioritized.'}"
        )
    elif is_ad_bear:
        st.warning(
            f"📉 **Bearish A/D Momentum Regime (`A/D Mom 200D: {float(ad_mom_val):+.1f}`):** "
            f"Long Min Score auto-raised to **{default_min}+** and **Falling / Short Setups** prioritized as primary."
        )
    elif woe_tier == "NEUTRAL_MIXED" or is_ad_div:
        st.info(
            f"⚠️ **Weight of Evidence {woe_score if woe_score is not None else 2}/4 (`{woe_tier or 'Narrowing'}`) • {n_struct_lbl or 'Nifty'}:** "
            f"{woe_action or 'Cap at 50% pilot size; S3_CLIMAX_50EMA_BREAK short override auto-enabled.'}"
        )
    elif woe_pref == "L2_GOLDEN_VAH_RETEST":
        st.success(
            f"🎯 **{woe_score}/4 (`BULL_CONFIRMED`) • {n_struct_lbl}:** {woe_action}"
        )

    # Surface any Stage 4 Climax VAL Trap short-cover & Stage 1 watchlist seeds cleanly
    if "climax_val_trap" in df_base.columns and df_base["climax_val_trap"].any():
        trap_syms = df_base.loc[df_base["climax_val_trap"] == True, "ticker"].astype(str).tolist()
        if trap_syms:
            st.info(
                f"🔔 **`CLIMAX_VAL_TRAP` Short-Cover & Stage 1 Watchlist Seed ({len(trap_syms)}):** "
                + ", ".join(f"`{s}`" for s in trap_syms[:12])
            )

    # 1. Global Control Bar & 3-State Slope Pills (Spec Sec 5.1, 5.2 & 7.2)
    g0, g1, g2, g3, g4 = st.columns([1.25, 1.65, 1.05, 1.05, 1.15])
    with g0:
        only_triggered = st.toggle(
            "Only Triggered Playbooks",
            value=True,
            key="conf_only_triggered",
            help="Show active L1-L3 / S1-S3 triggers only; turn OFF to inspect all Stage-0/FLAT watchlist candidates.",
        )
    with g1:
        min_score = st.slider("Min Confluence Score", 40, 100, default_min, step=5, key="conf_min_score")
    with g2:
        fri_only = st.toggle("Friday Confirmed Only", value=False, key="conf_fri_only")
    with g3:
        hide_snz = st.toggle("Hide Snoozed Today", value=True, key="conf_hide_snz")
    with g4:
        enforce_rr_2 = st.toggle(
            "1:2 Min R:R Gate (≥ 2.0×)",
            value=False,
            key="conf_enforce_rr_2",
            help="Require R:R ≥ 2.0× after capping targets at overhead Quarterly/Yearly Virgin POCs & VAH/VAL.",
        )

    sel_slopes = st.pills(
        "30W SMA Slope Filter",
        list(SLOPE_LABELS.keys()),
        format_func=lambda k: SLOPE_LABELS[k],
        selection_mode="multi",
        default=["RISING", "FALLING"],
        key="conf_30w_slopes",
    )

    if fri_only and "weekly_confirm_status" in df_base.columns:
        df_base = df_base[df_base["weekly_confirm_status"].isin(["CONFIRMED_BULL", "CONFIRMED_BEAR"])]
    if hide_snz and "ticker" in df_base.columns:
        df_base = df_base[~df_base["ticker"].isin(st.session_state.get("snoozed_today", set()))]
    if enforce_rr_2:
        if "passes_rr_gate" in df_base.columns:
            df_base = df_base[df_base["passes_rr_gate"] == True]
        elif "rr_ratio" in df_base.columns:
            df_base = df_base[pd.to_numeric(df_base["rr_ratio"], errors="coerce").fillna(0.0) >= 2.0]

    # 2. Dual Visible Filter Deck: Rising / Long Left | Falling / Short Right
    deck_l, deck_r = st.columns(2, gap="medium")
    with deck_l:
        with st.container(border=True):
            st.markdown("##### 📈 Rising / Long Deck")
            picked_long = st.pills(
                "Long Playbooks",
                list(LONG_PLAYBOOKS.keys()),
                format_func=lambda k: LONG_PLAYBOOKS[k],
                selection_mode="multi",
                key="conf_pb_long",
            )
            l_c1, l_c2 = st.columns([1.15, 1.35])
            with l_c1:
                block_climax = st.toggle("Block Climax Overbought (≥ +4.5× ATR)", value=True, key="conf_block_climax")
            with l_c2:
                max_upside_pct = st.slider("Max Upside Dist Above 30W SMA (%)", 5, 60, 25, step=1, key="conf_max_upside_pct")

    with deck_r:
        with st.container(border=True):
            st.markdown("##### 📉 Falling / Short Deck")
            picked_short = st.pills(
                "Short Playbooks",
                list(SHORT_PLAYBOOKS.keys()),
                format_func=lambda k: SHORT_PLAYBOOKS[k],
                selection_mode="multi",
                key="conf_pb_short",
            )
            r_c1, r_c2 = st.columns(2)
            with r_c1:
                allow_s3_override = st.toggle(
                    "Allow S3 Override (> 30W SMA)",
                    value=bool(auto_s3_on),
                    key="conf_allow_s3_override",
                    help="Surface 52W High -> 50 EMA climax breakdowns (Stage 2C->3) even above the 30W SMA (auto-enabled on Bearish A/D Divergence or Neutral/Rejected Nifty VAH).",
                )
            with r_c2:
                block_capitulation = st.toggle(
                    "Block Capitulation (≤ −4.0× ATR)",
                    value=True,
                    key="conf_block_capitulation",
                )
            r_s1, r_s2 = st.columns([1.45, 1.05])
            with r_s1:
                max_downside_pct = st.slider("Max Downside Dist Below 30W SMA (%)", -60, -5, -20, step=1, key="conf_max_downside_pct")
            with r_s2:
                st.caption("🛡️ **Asymmetric Vol: No 2× Gate** — Stage 4 shorts fall without needing 2.0× breakout volume.")

    active_slopes = list(sel_slopes) if sel_slopes is not None else ["RISING", "FALLING"]

    def _filter_side(
        df_src: pd.DataFrame,
        side: str,
        picked_pbs: Any,
        req_triggered: bool,
        eff_min_score: int,
    ) -> pd.DataFrame:
        is_long = side == "LONG"
        pb_dict = LONG_PLAYBOOKS if is_long else SHORT_PLAYBOOKS
        mask = pd.Series(False, index=df_src.index)
        if "playbook" in df_src.columns:
            mask = mask | df_src["playbook"].isin(pb_dict.keys())
        if "bias" in df_src.columns:
            mask = mask | (df_src["bias"].astype(str).str.upper() == side)
        sub = df_src[mask].copy()
        if req_triggered and "playbook" in sub.columns:
            sub = sub[sub["playbook"].isin(pb_dict.keys())]
        if active_slopes and not sub.empty:
            s_ok = sub["stock_slope_state"].isin(active_slopes)
            if (not is_long) and allow_s3_override and "playbook" in sub.columns:
                s_ok = s_ok | (sub["playbook"] == "S3_CLIMAX_50EMA_BREAK")
            sub = sub[s_ok]
        elif not active_slopes:
            sub = sub.iloc[0:0]
        if picked_pbs and "playbook" in sub.columns:
            sub = sub[sub["playbook"].isin(picked_pbs)]
        if not sub.empty:
            ext_v = pd.to_numeric(sub.get("ext_atr", pd.Series(0.0, index=sub.index)), errors="coerce").fillna(0.0)
            ext_t = sub.get("extension_tag", pd.Series("NORMAL", index=sub.index)).astype(str).str.upper()
            if is_long and block_climax:
                sub = sub[(ext_v < 4.5) & (ext_t != "CLIMAX_OVERBOUGHT")]
            elif (not is_long) and block_capitulation:
                sub = sub[(ext_v > -4.0) & (~ext_t.isin(["CAPITULATION_OVERSOLD", "CLIMAX_VAL_TRAP"]))]
        if not sub.empty and "stock_dist_30w_pct" in sub.columns:
            dist_v = pd.to_numeric(sub["stock_dist_30w_pct"], errors="coerce")
            if is_long:
                sub = sub[dist_v.isna() | (dist_v <= float(max_upside_pct))]
            else:
                is_s3 = (sub["playbook"] == "S3_CLIMAX_50EMA_BREAK") if (allow_s3_override and "playbook" in sub.columns) else pd.Series(False, index=sub.index)
                sub = sub[dist_v.isna() | (dist_v >= float(max_downside_pct)) | is_s3]
        if "confluence_score" in sub.columns and not sub.empty:
            sub = sub[pd.to_numeric(sub["confluence_score"], errors="coerce").fillna(0) >= eff_min_score]
        s_cols = [c for c in ("confluence_score", "abs_ext_atr") if c in sub.columns]
        if s_cols and not sub.empty:
            sub = sub.sort_values(s_cols, ascending=[False if c == "confluence_score" else True for c in s_cols]).reset_index(drop=True)
        return sub

    # Partition Long Setups
    long_df = _filter_side(df_base, "LONG", picked_long, only_triggered, min_score)
    long_fallback_msg = ""
    if long_df.empty and only_triggered and not picked_long:
        wl_long = _filter_side(df_base, "LONG", picked_long, False, min(min_score, 40))
        if not wl_long.empty:
            long_df = wl_long
            long_fallback_msg = (
                f"ℹ️ 0 triggered L1–L3 setups reached Min Confluence Score `{min_score}` today — "
                f"displaying top **{len(wl_long)}** Stage-0 **Watchlist Candidates** (Score ≥ `40`) matching your 30W Slope, ATR & Max Distance filters."
            )

    # Partition Falling / Short Setups (promoting S3 > 30W SMA override candidates live when enabled)
    df_short_src = df_base.copy()
    if allow_s3_override and "s3_override_eligible" in df_short_src.columns:
        s3_mask = (df_short_src["s3_override_eligible"] == True) & (df_short_src["playbook"].isna() if "playbook" in df_short_src.columns else True)
        if s3_mask.any():
            df_short_src.loc[s3_mask, "playbook"] = "S3_CLIMAX_50EMA_BREAK"
            df_short_src.loc[s3_mask, "bias"] = "SHORT"
            for dst_c, src_c in (
                ("confluence_score", "s3_override_score"),
                ("structural_stop", "s3_override_stop"),
                ("target_1", "s3_override_target_1"),
                ("rr_ratio", "s3_override_rr"),
                ("guardrail_summary", "s3_override_guardrail"),
            ):
                if src_c in df_short_src.columns:
                    df_short_src.loc[s3_mask, dst_c] = df_short_src.loc[s3_mask, src_c]
    elif (not allow_s3_override) and "playbook" in df_short_src.columns:
        # Exclude S3 override (> 30W SMA) setups when override toggle is OFF
        reg_u = df_short_src.get("Aligned_Regime", pd.Series("", index=df_short_src.index)).astype(str).str.upper()
        non_bear_s3 = (df_short_src["playbook"] == "S3_CLIMAX_50EMA_BREAK") & (~reg_u.str.contains("4|BEAR"))
        df_short_src = df_short_src[~non_bear_s3]

    short_df = _filter_side(df_short_src, "SHORT", picked_short, only_triggered, min_score)
    short_fallback_msg = ""
    if short_df.empty and only_triggered and not picked_short:
        wl_short = _filter_side(df_short_src, "SHORT", picked_short, False, min(min_score, 40))
        if not wl_short.empty:
            short_df = wl_short
            short_fallback_msg = (
                f"ℹ️ 0 triggered S1–S3 setups reached Min Confluence Score `{min_score}` today — "
                f"displaying top **{len(wl_short)}** Stage-0 **Watchlist Candidates** (Score ≥ `40`) matching your 30W Slope, Capitulation & Max Distance filters."
            )

    # 3. Split Long & Falling/Short Leaderboards (highlight Falling / Short primary when A/D Mom < 0)
    long_tab_lbl = f"📈 Long Setups ({len(long_df)})"
    short_tab_lbl = (
        f"📉 Falling / Short Setups ({len(short_df)}) • PRIMARY"
        if is_ad_bear else f"📉 Falling / Short Setups ({len(short_df)})"
    )
    long_sel_idx: Optional[int] = None
    short_sel_idx: Optional[int] = None

    def _render_long_panel() -> Optional[int]:
        if long_fallback_msg:
            st.caption(long_fallback_msg)
        if long_df.empty:
            st.info("No Long Setups match the active Rising / Long filters. Try lowering Min Confluence Score, toggling on FLAT slopes, or widening Max Upside Dist.")
            return None
        return _render_leaderboard_table(long_df, "confluence_long_leaderboard_table")

    def _render_short_panel() -> Optional[int]:
        if short_fallback_msg:
            st.caption(short_fallback_msg)
        if short_df.empty:
            st.info("No Falling / Short Setups match the active filters. Try enabling Allow S3 Override (> 30W SMA), toggling on FLAT slopes, or lowering Min Confluence Score.")
            return None
        return _render_leaderboard_table(short_df, "confluence_short_leaderboard_table")

    if is_ad_bear:
        sub_short, sub_long = st.tabs([short_tab_lbl, long_tab_lbl])
        with sub_short:
            short_sel_idx = _render_short_panel()
        with sub_long:
            long_sel_idx = _render_long_panel()
    else:
        sub_long, sub_short = st.tabs([long_tab_lbl, short_tab_lbl])
        with sub_long:
            long_sel_idx = _render_long_panel()
        with sub_short:
            short_sel_idx = _render_short_panel()

    # 4. Lazy-Loaded Execution Drawer for whichever sub-tab row is clicked
    picked_row: Optional[pd.Series] = None
    if long_sel_idx is not None and short_sel_idx is None:
        picked_row = long_df.iloc[long_sel_idx]
        st.session_state["conf_last_side"] = "LONG"
    elif short_sel_idx is not None and long_sel_idx is None:
        picked_row = short_df.iloc[short_sel_idx]
        st.session_state["conf_last_side"] = "SHORT"
    elif long_sel_idx is not None and short_sel_idx is not None:
        if st.session_state.get("conf_last_side") == "SHORT":
            picked_row = short_df.iloc[short_sel_idx]
        else:
            picked_row = long_df.iloc[long_sel_idx]

    if picked_row is not None:
        picked_row = picked_row.copy()
        pb_code = picked_row.get("playbook")
        picked_row["playbook_display"] = PLAYBOOK_LABELS.get(pb_code, "Watchlist Candidate")
        picked_sym = str(picked_row.get("ticker", picked_row.get("Symbol", "")))
        st.markdown("---")
        st.markdown(f"##### 🔍 Execution Drawer: **{picked_sym}** (`{picked_row['playbook_display']}`)")
        ohlcv_200 = load_ohlcv_fn(picked_sym) if load_ohlcv_fn else None
        if render_deep_dive_fn is not None:
            render_deep_dive_fn(picked_row, ohlcv_200)
        else:
            _render_default_execution_drawer(picked_row, ohlcv_200)
