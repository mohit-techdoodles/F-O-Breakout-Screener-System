"""
Module: ui_theme.py
Shared Modern Responsive Design System & Bento KPI Components across all 9 Streamlit pages.

Features:
  - Cohesive dark-slate palette, tabular numerals (`tabular-nums`), and non-wrapping status badges.
  - Responsive Bento KPI Grids (`render_bento_kpi_grid`): 4-7 columns on desktop -> crisp 2-column grid on mobile.
  - Strictly `@media (max-width: 768px)` scoped mobile overrides:
      * Tighter `.block-container` padding (`0.65rem` sides)
      * Single-row horizontally scrollable `st.tabs` with touch momentum (`overflow-x: auto`)
      * Minimum `44px` touch targets on buttons & controls
      * Non-wrapping status/category badges (prevents 3-line stacked pills on phones)
  - Sleek actionable empty-state cards (`render_empty_state_card`).
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


SHARED_RESPONSIVE_CSS = """
<style>
    /* Tabular numbers for aligned prices, percentages, and scores */
    html {
        scroll-behavior: smooth;
    }
    .bento-kpi-val, .metric-val, [data-testid="stMetricValue"], [data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums !important;
    }

    /* Hide 1px helper iframe strip cleanly while preserving JS execution */
    iframe[height="1"],
    div[data-testid="stElementContainer"]:has(> iframe[height="1"]) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        overflow: hidden !important;
        opacity: 0 !important;
    }

    /* Unified Header & Card Surface Polish across all 9 pages */
    .page-header-strip {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        margin-bottom: 10px;
    }
    .page-header-title {
        font-size: 1.48rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .page-header-meta {
        font-size: 0.78rem;
        font-weight: 700;
        color: #93C5FD;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 999px;
        padding: 4px 10px;
        white-space: nowrap;
    }
    .metric-card,
    .category-header-card {
        border-color: rgba(51, 65, 85, 0.75) !important;
    }

    /* Responsive Bento KPI Grid */
    .bento-kpi-grid {
        display: grid;
        grid-template-columns: repeat(var(--bento-cols, 6), minmax(0, 1fr));
        gap: 10px;
        margin-bottom: var(--bento-mb, 12px);
    }
    .bento-kpi-card {
        background: linear-gradient(145deg, rgba(26, 31, 44, 0.96) 0%, rgba(15, 19, 30, 0.98) 100%);
        border: 1px solid rgba(51, 65, 85, 0.75);
        border-radius: 10px;
        padding: 12px 14px;
        text-align: center;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.22);
        transition: border-color 0.15s ease, transform 0.15s ease;
        min-width: 0;
        overflow: hidden;
    }
    .bento-kpi-card:hover {
        border-color: rgba(96, 165, 250, 0.55);
    }
    .bento-kpi-lbl {
        font-size: 0.74rem;
        color: #94A3B8;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.45px;
        line-height: 1.25;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .bento-kpi-val {
        font-size: 1.48rem;
        font-weight: 800;
        margin-top: 4px;
        line-height: 1.2;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
        word-break: break-word;
    }
    .bento-kpi-sub {
        font-size: 0.72rem;
        color: #94A3B8;
        margin-top: 3px;
        line-height: 1.2;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    /* Prevent category/status badges from splitting across 3 jagged lines on narrow cards */
    .category-badge-active,
    .category-badge-empty,
    .badge-bull,
    .badge-bear,
    .badge-squeeze,
    .badge-cpr,
    .badge-swing,
    .badge-coil {
        display: inline-flex !important;
        align-items: center;
        white-space: nowrap !important;
        flex-shrink: 0 !important;
    }

    /* Sleek Actionable Empty State Card */
    .empty-state-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.65) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px dashed rgba(100, 116, 139, 0.65);
        border-radius: 12px;
        padding: 18px 20px;
        margin: 10px 0 12px 0;
        display: flex;
        align-items: flex-start;
        gap: 14px;
    }
    .empty-state-icon {
        font-size: 1.65rem;
        line-height: 1;
        flex-shrink: 0;
    }
    .empty-state-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 4px;
    }
    .empty-state-msg {
        font-size: 0.86rem;
        color: #CBD5E1;
        line-height: 1.45;
    }

    /* Responsive Signal Trade Cards (Mobile / Card View) */
    .signal-card-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(295px, 1fr));
        gap: 10px;
        margin-bottom: 10px;
    }
    .signal-card {
        background: linear-gradient(145deg, rgba(23, 29, 43, 0.98) 0%, rgba(13, 17, 26, 0.98) 100%);
        border: 1px solid rgba(51, 65, 85, 0.85);
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
        font-variant-numeric: tabular-nums;
    }
    .signal-card-selected {
        border-color: rgba(56, 189, 248, 0.9) !important;
        box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35), 0 6px 16px rgba(0, 0, 0, 0.35);
    }
    .signal-card-hdr {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        margin-bottom: 8px;
    }
    .signal-card-sym {
        font-size: 1.04rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: 0.2px;
    }
    .signal-pill {
        display: inline-flex;
        align-items: center;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .signal-card-kv {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 6px;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(51, 65, 85, 0.45);
        border-radius: 8px;
        padding: 8px;
        margin-bottom: 8px;
    }
    .signal-kv-lbl {
        font-size: 0.64rem;
        text-transform: uppercase;
        color: #94A3B8;
        font-weight: 700;
    }
    .signal-kv-val {
        font-size: 0.84rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-top: 2px;
    }
    .signal-card-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        font-size: 0.73rem;
        color: #CBD5E1;
    }

    /* Shimmering Skeleton Loaders */
    @keyframes sv2-shimmer {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }
    .skeleton-wrap {
        margin: 8px 0 12px 0;
    }
    .skeleton-caption {
        font-size: 0.80rem;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .skeleton-grid {
        display: grid;
        grid-template-columns: repeat(var(--skel-cols, 3), minmax(0, 1fr));
        gap: 10px;
    }
    .skeleton-card {
        border-radius: 10px;
        border: 1px solid rgba(51, 65, 85, 0.7);
        padding: 12px;
        background: linear-gradient(
            90deg,
            rgba(22, 28, 41, 0.92) 25%,
            rgba(38, 49, 71, 0.95) 50%,
            rgba(22, 28, 41, 0.92) 75%
        );
        background-size: 200% 100%;
        animation: sv2-shimmer 1.55s ease-in-out infinite;
    }
    .skeleton-line {
        height: 10px;
        border-radius: 6px;
        background: rgba(148, 163, 184, 0.16);
        margin-bottom: 8px;
    }
    .skeleton-line.lg { height: 18px; width: 58%; }
    .skeleton-line.sm { width: 40%; margin-bottom: 0; }

    /* Watchlist-First Focus Banner */
    .watchlist-focus-bar {
        background: linear-gradient(90deg, rgba(250, 204, 21, 0.10) 0%, rgba(15, 23, 42, 0.92) 60%);
        border: 1px solid rgba(250, 204, 21, 0.35);
        border-left: 4px solid #FACC15;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 8px 0 10px 0;
    }

    /* Hidden on Desktop; revealed only on Mobile */
    .mobile-fab-top,
    .mobile-page-nav {
        display: none;
    }

    /* ===================================================================== */
    /* Mobile & Tablet Responsive Overrides (<= 768px)                       */
    /* Strictly scoped so Desktop layout remains 100% preserved              */
    /* ===================================================================== */
    @media (max-width: 768px) {
        .main .block-container,
        [data-testid="stAppViewBlockContainer"] {
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
            padding-top: 0.75rem !important;
            padding-bottom: 2.5rem !important;
        }

        /* Compact 2-column Bento grid on phones */
        .bento-kpi-grid {
            grid-template-columns: repeat(var(--bento-mobile-cols, 2), minmax(0, 1fr)) !important;
            gap: 8px !important;
        }
        .bento-kpi-card {
            padding: 9px 10px !important;
            border-radius: 8px !important;
        }
        .bento-kpi-lbl {
            font-size: 0.67rem !important;
            letter-spacing: 0.25px !important;
        }
        .bento-kpi-val {
            font-size: 1.18rem !important;
        }
        .bento-kpi-sub {
            font-size: 0.66rem !important;
        }

        /* Single-row horizontally scrollable sticky tabs with touch momentum */
        [data-testid="stTabs"] [role="tablist"],
        .stTabs [role="tablist"] {
            position: sticky !important;
            top: 0 !important;
            z-index: 40 !important;
            background: rgba(14, 17, 23, 0.94) !important;
            backdrop-filter: blur(8px) !important;
            -webkit-backdrop-filter: blur(8px) !important;
            border-bottom: 1px solid rgba(51, 65, 85, 0.65) !important;
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            scroll-snap-type: x proximity !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            gap: 6px !important;
            padding: 4px 2px !important;
        }
        [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar,
        .stTabs [role="tablist"]::-webkit-scrollbar {
            display: none !important;
        }
        [data-testid="stTabs"] [role="tab"],
        .stTabs [role="tab"] {
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            scroll-snap-align: start !important;
            min-height: 40px !important;
            padding: 6px 12px !important;
            font-size: 0.84rem !important;
        }

        /* Compact 2x2 Quick Triage Grid on phones instead of 5 vertical full-width rows */
        div[data-testid="stVerticalBlock"]:has(.sv2-triage-marker) [data-testid="stHorizontalBlock"] {
            display: grid !important;
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            gap: 6px !important;
            align-items: end !important;
        }
        div[data-testid="stVerticalBlock"]:has(.sv2-triage-marker) [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
            min-width: 0 !important;
        }

        /* Touch-friendly pill sizing & floating mobile Back-to-Top action */
        [data-testid="stSegmentedControl"] button {
            min-height: 38px !important;
            font-size: 0.78rem !important;
        }
        [data-testid="stPills"] {
            display: flex !important;
            flex-wrap: wrap !important;
            gap: 6px !important;
        }
        [data-testid="stPills"] button {
            min-height: 38px !important;
            padding: 5px 10px !important;
            font-size: 0.78rem !important;
            white-space: nowrap !important;
        }
        [data-testid="stSlider"] {
            padding-top: 2px !important;
            padding-bottom: 4px !important;
        }
        .skeleton-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            gap: 8px !important;
        }
        .mobile-page-nav {
            display: flex !important;
            align-items: center;
            gap: 6px;
            overflow-x: auto;
            overflow-y: hidden;
            -webkit-overflow-scrolling: touch;
            scroll-snap-type: x proximity;
            scrollbar-width: none;
            padding: 4px 2px 8px 2px;
            margin-bottom: 6px;
            border-bottom: 1px solid rgba(51, 65, 85, 0.5);
        }
        .mobile-page-nav::-webkit-scrollbar {
            display: none !important;
        }
        .mobile-nav-pill {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            flex-shrink: 0;
            scroll-snap-align: start;
            padding: 6px 11px;
            border-radius: 999px;
            background: rgba(22, 28, 41, 0.94);
            border: 1px solid rgba(71, 85, 105, 0.7);
            color: #CBD5E1 !important;
            font-size: 0.76rem;
            font-weight: 700;
            text-decoration: none !important;
            white-space: nowrap;
        }
        .mobile-nav-pill:hover,
        .mobile-nav-pill.active {
            border-color: #38BDF8;
            color: #F8FAFC !important;
            background: rgba(41, 98, 255, 0.25);
        }
        .mobile-fab-top {
            display: inline-flex !important;
            align-items: center;
            gap: 5px;
            position: fixed;
            bottom: 14px;
            right: 14px;
            z-index: 90;
            background: rgba(30, 41, 59, 0.94);
            color: #F8FAFC !important;
            border: 1px solid rgba(56, 189, 248, 0.55);
            border-radius: 999px;
            padding: 8px 14px;
            font-size: 0.78rem;
            font-weight: 700;
            text-decoration: none !important;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(8px);
        }

        /* Minimum 44px touch targets on primary action buttons */
        [data-testid="stButton"] button,
        [data-testid="stPopover"] button,
        [data-testid="stDownloadButton"] button {
            min-height: 44px !important;
            padding-top: 8px !important;
            padding-bottom: 8px !important;
            font-size: 0.84rem !important;
        }

        /* Compact typography and flex wrapping for banners */
        h1 { font-size: 1.35rem !important; }
        h2 { font-size: 1.18rem !important; }
        h3 { font-size: 1.04rem !important; }
        h4 { font-size: 0.96rem !important; }
        .nav-banner {
            flex-wrap: wrap !important;
            gap: 8px !important;
            padding: 8px 12px !important;
        }
        .empty-state-card {
            padding: 13px 14px !important;
            gap: 10px !important;
        }
        .signal-card-grid {
            grid-template-columns: 1fr !important;
        }
        .signal-card-kv {
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        }
    }
</style>
"""


def get_raw_css_body() -> str:
    """Return compact responsive CSS without <style> wrapper, blank lines, or Markdown-breaking 4-space indents."""
    lines = []
    for raw in SHARED_RESPONSIVE_CSS.splitlines():
        s = raw.strip()
        if not s or s in ("<style>", "</style>"):
            continue
        lines.append(s)
    return "\n".join(lines)


def inject_responsive_theme() -> None:
    """Inject shared desktop + `@media (max-width: 768px)` responsive CSS into the active Streamlit page."""
    st.markdown(f"<style>\n{get_raw_css_body()}\n</style>", unsafe_allow_html=True)


def render_bento_kpi_grid(
    cards: List[Dict[str, Any]],
    desktop_cols: int = 6,
    mobile_cols: int = 2,
    margin_bottom: str = "12px",
) -> None:
    """Render KPI cards in a CSS Grid that shows `desktop_cols` across on desktop
    and automatically collapses into a clean `mobile_cols` (default 2) bento grid on phones.
    """
    if not cards:
        return
    d_cols = max(1, int(desktop_cols))
    m_cols = max(1, int(mobile_cols))
    card_blocks: List[str] = []
    for c in cards:
        lbl = html.escape(str(c.get("label", "")))
        val_html = str(c.get("value_html")) if "value_html" in c else html.escape(str(c.get("value", "")))
        color = str(c.get("color", "#EAECEF"))
        accent = c.get("accent")
        val_style_extra = str(c.get("val_style", ""))
        sub = c.get("sub")
        tip = c.get("tooltip")

        border_style = f"border-left: 3px solid {accent};" if accent else ""
        title_attr = f' title="{html.escape(str(tip))}"' if tip else ""
        sub_html = (
            f'<div class="bento-kpi-sub" style="font-size:0.72rem;color:#94A3B8;margin-top:3px;line-height:1.2;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">'
            f'{html.escape(str(sub))}</div>'
            if sub
            else ""
        )
        card_style = (
            "background:linear-gradient(145deg,rgba(26,31,44,0.96) 0%,rgba(15,19,30,0.98) 100%);"
            "border:1px solid rgba(51,65,85,0.75);border-radius:10px;padding:12px 14px;"
            "text-align:center;box-shadow:0 3px 10px rgba(0,0,0,0.22);min-width:0;overflow:hidden;"
            + border_style
        )
        card_blocks.append(
            f'<div class="bento-kpi-card" style="{card_style}"{title_attr}>'
            f'<div class="bento-kpi-lbl" style="font-size:0.74rem;color:#94A3B8;font-weight:700;text-transform:uppercase;letter-spacing:0.45px;line-height:1.25;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{lbl}</div>'
            f'<div class="bento-kpi-val" style="font-size:1.48rem;font-weight:800;margin-top:4px;line-height:1.2;color:{color};{val_style_extra}">{val_html}</div>'
            f"{sub_html}"
            f"</div>"
        )

    grid_style = (
        f"display:grid;grid-template-columns:repeat({d_cols},minmax(0,1fr));gap:10px;"
        f"--bento-cols: {d_cols}; --bento-mobile-cols: {m_cols}; --bento-mb: {margin_bottom}; margin-bottom:{margin_bottom};"
    )
    grid_html = f'<div class="bento-kpi-grid" style="{grid_style}">' + "".join(card_blocks) + "</div>"
    st.markdown(grid_html, unsafe_allow_html=True)


def render_empty_state_card(
    title: str,
    message: str,
    icon: str = "🔍",
) -> None:
    """Render a consistent styled empty-state banner paired with recovery actions."""
    st.markdown(
        f'<div class="empty-state-card" style="background:linear-gradient(135deg,rgba(30,41,59,0.65) 0%,rgba(15,23,42,0.85) 100%);border:1px dashed rgba(100,116,139,0.65);border-radius:12px;padding:18px 20px;margin:10px 0 12px 0;display:flex;align-items:flex-start;gap:14px;">'
        f'<div class="empty-state-icon" style="font-size:1.65rem;line-height:1;flex-shrink:0;">{html.escape(icon)}</div>'
        f'<div><div class="empty-state-title" style="font-size:0.98rem;font-weight:700;color:#F1F5F9;margin-bottom:4px;">{html.escape(title)}</div>'
        f'<div class="empty-state-msg" style="font-size:0.86rem;color:#CBD5E1;line-height:1.45;">{message}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def get_compact_table_columns(view_type: str, available_cols: List[str]) -> List[str]:
    """Return the essential ~6 decision columns for mobile/compact table preset."""
    presets = {
        "leaderboard": [
            "Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%",
            "Master_Confluence_Score", "Plan_Entry",
        ],
        "core_mtf": [
            "Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%",
            "MTF_Signal", "Sector_30W_Regime",
        ],
        "money_zone": [
            "Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%",
            "Next_W_Pivot", "Watchlist_Setups",
        ],
        "swing": [
            "Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%",
            "Master_Confluence_Score", "Swing_Setup_Tag",
        ],
        "risk": [
            "Symbol", "Confluence_Score", "Risk_Direction",
            "Plan_Entry", "Plan_SL", "Recommended_Lots",
        ],
        "mon_r1_s1": [
            "Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%",
            "Setup_Status", "Weekly_PP",
        ],
        "watchlist_cat": [
            "Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%",
            "Target 1 Hit Rate %", "Target 1 (₹)",
        ],
        "monthly_pivot": [
            "Symbol", "LTP (₹)", "30W Regime", "30W Slope %",
            "Trigger Signal", "Monthly PP (₹)",
        ],
        "playbooks": [
            "ticker", "stock_slope_badge", "playbook_display",
            "confluence_score", "structural_stop", "target_1",
        ],
        "slope_30w": [
            "Symbol", "LTP", "Aligned_Regime",
            "Stock_30W_Slope%", "Stock_30W_Slope", "Stock_30W_Dist%",
        ],
    }
    wanted = presets.get(view_type, [])
    avail_set = set(available_cols)
    chosen = [c for c in wanted if c in avail_set]
    return chosen if chosen else available_cols[:6]


def build_signal_card_html(row: Any, is_selected: bool = False) -> str:
    """Build sleek HTML for one responsive Signal Trade Card."""
    def _g(k: str, default: Any = "") -> Any:
        try:
            v = row.get(k, default) if hasattr(row, "get") else default
            return default if (v is None or (isinstance(v, float) and pd.isna(v))) else v
        except Exception:
            return default

    sym = str(_g("Symbol", _g("ticker", _g("Index / Sector", "N/A"))))
    ltp = _g("LTP", _g("close", _g("LTP (₹)", None)))
    chg = _g("Chg%", _g("Chg %", _g("Day Chg %", None)))
    score = _g("confluence_score", _g("Master_Confluence_Score", _g("Confluence_Score", _g("Target 1 Hit Rate %", None))))
    direction = str(_g("bias", _g("Master_Direction", _g("Risk_Direction", _g("Cluster Bias", _g("Monthly_Pivot_Trend", "NEUTRAL"))))) or "NEUTRAL").upper()
    regime = str(_g("Aligned_Regime", _g("30W Regime", "NEUTRAL")) or "NEUTRAL")
    slope_pct = _g("Stock_30W_Slope%", _g("stock_slope_4w_pct", _g("Index_30W_Slope%", _g("30W Slope %", None))))
    dist_pct = _g("Stock_30W_Dist%", _g("stock_dist_30w_pct", _g("Index_30W_Dist%", _g("30W Dist %", None))))
    atr_m = _g("Stock_30W_ATR_Mult", _g("ext_atr", None))
    entry = _g("Plan_Entry", _g("close", _g("Monthly PP (₹)", _g("Weekly Pivot PP (₹)", _g("Monthly_PP", _g("PD_VAH", None))))))
    sl = _g("structural_stop", _g("Plan_SL", _g("Stop Loss", _g("Monthly S1 (₹)", _g("Monthly_S1", None)))))
    t1 = _g("target_1", _g("Plan_T1", _g("Target 1 (₹)", _g("Target 1 [-0.272] (₹)", _g("Target 1", _g("Monthly R1 (₹)", None))))))
    sizing = str(_g("playbook_display", _g("Playbook_Tag", _g("Sizing_Status", _g("MTF_Signal", _g("Trigger Signal", _g("Trigger_Signals", _g("MS2 Match Type", "OK"))))))) or "OK")
    if sizing in ("None", ""):
        sizing = str(_g("Sizing_Status", _g("Stock_30W_Slope", "OK")) or "OK")
    w_conf = str(_g("Weekly_Confirm_Status", _g("weekly_confirm_status", "")) or "")
    chop = str(_g("Chop_Zone_Badge", "") or "")
    fresh = str(_g("Freshness_Tag", _g("sub_stage", "")) or "")
    struct_st = str(_g("Master_Structural_State", _g("guardrail_summary", _g("MTF_Signal", _g("Macro Zone", "")))) or "")
    stk_badge = str(_g("stock_slope_badge", "") or "")
    sec_badge = str(_g("sector_slope_badge", "") or "")

    def _to_float(val: Any) -> Optional[float]:
        if val in (None, ""):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s_clean = str(val).replace("₹", "").replace("%", "").replace(",", "").strip()
        try:
            return float(s_clean)
        except Exception:
            return None

    ltp_f = _to_float(ltp)
    chg_f = _to_float(chg)
    score_f = _to_float(score)
    entry_f = _to_float(entry)
    sl_f = _to_float(sl)
    t1_f = _to_float(t1)

    ltp_str = f"₹{ltp_f:,.2f}" if ltp_f is not None else "N/A"
    chg_str = f"{chg_f:+.2f}%" if chg_f is not None else ""
    chg_col = "#10B981" if (chg_f is not None and chg_f >= 0) else "#FB7185"
    score_str = f"{score_f:.0f}%" if (score_f is not None and "Target 1 Hit Rate %" in str(getattr(row, "index", ""))) else (f"{score_f:.0f}/100" if score_f is not None else "")
    entry_str = f"₹{entry_f:,.2f}" if (entry_f is not None and entry_f > 0) else "—"
    sl_str = f"₹{sl_f:,.2f}" if (sl_f is not None and sl_f > 0) else "—"
    t1_str = f"₹{t1_f:,.2f}" if (t1_f is not None and t1_f > 0) else "—"

    is_bull = "BULL" in direction or "STAGE 2" in regime.upper()
    is_bear = "BEAR" in direction or "STAGE 4" in regime.upper()
    dir_col, dir_bg = ("#10B981", "rgba(16,185,129,0.16)") if is_bull else (("#FB7185", "rgba(244,63,94,0.16)") if is_bear else ("#94A3B8", "rgba(148,163,184,0.14)"))

    tags: List[str] = []
    if regime and regime not in ("N/A", "NEUTRAL"):
        r_txt = regime
        slope_f = _to_float(slope_pct)
        if slope_f is not None:
            r_txt += f" • Slope {slope_f:+.2f}%"
        dist_f = _to_float(dist_pct)
        if dist_f is not None:
            r_txt += f" ({dist_f:+.1f}%)"
        atr_f = _to_float(atr_m)
        if atr_f is not None:
            r_txt += f" • {atr_f:+.1f}×ATR"
        tags.append(f'<span class="signal-pill" style="background:rgba(56,189,248,0.14); color:#7DD3FC;">{html.escape(r_txt)}</span>')
    if w_conf.startswith("UNCONFIRMED"):
        tags.append('<span class="signal-pill" style="background:rgba(245,158,11,0.16); color:#FCD34D;">⚠️ Unconfirmed</span>')
    if chop:
        tags.append(f'<span class="signal-pill" style="background:rgba(249,115,22,0.16); color:#FDBA74;">{html.escape(chop)}</span>')
    if fresh and fresh not in ("N/A", "INSUFFICIENT_DATA"):
        tags.append(f'<span class="signal-pill" style="background:rgba(148,163,184,0.14); color:#CBD5E1;">{html.escape(fresh)}</span>')
    if struct_st and struct_st not in ("None", "FORMING", "NEUTRAL"):
        tags.append(f'<span class="signal-pill" style="background:rgba(168,85,247,0.14); color:#D8B4FE;">{html.escape(struct_st[:26])}</span>')
    if stk_badge and "N/A" not in stk_badge:
        tags.append(f'<span class="signal-pill" style="background:rgba(16,185,129,0.14); color:#6EE7B7;">Stk: {html.escape(stk_badge)}</span>')
    if sec_badge and "N/A" not in sec_badge:
        tags.append(f'<span class="signal-pill" style="background:rgba(148,163,184,0.14); color:#CBD5E1;">Sec: {html.escape(sec_badge)}</span>')

    sel_cls = " signal-card-selected" if is_selected else ""
    sc_pill = (
        f'<span class="signal-pill" style="background:rgba(250,204,21,0.16); color:#FDE047;">★ {html.escape(score_str)}</span>'
        if score_str else ""
    )
    tv_sym = sym.strip().upper()
    tv_link = (
        f'<a class="signal-pill" href="https://www.tradingview.com/chart/?symbol=NSE:{html.escape(tv_sym)}" '
        f'target="_blank" rel="noopener noreferrer" '
        f'style="background:rgba(59,130,246,0.16);color:#93C5FD;text-decoration:none;border:1px solid rgba(59,130,246,0.35);">'
        f'📈 Chart ↗</a>'
        if (tv_sym.isalnum() and "NIFTY" not in tv_sym and "VIX" not in tv_sym)
        else ""
    )

    return (
        f'<div class="signal-card{sel_cls}" style="background:linear-gradient(145deg,rgba(23,29,43,0.98) 0%,rgba(13,17,26,0.98) 100%);border:1px solid rgba(51,65,85,0.85);border-radius:12px;padding:12px 14px;box-shadow:0 4px 14px rgba(0,0,0,0.28);">'
        f'<div class="signal-card-hdr" style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">'
        f'<div><span class="signal-card-sym" style="font-size:1.04rem;font-weight:800;color:#F8FAFC;">{html.escape(sym)}</span> '
        f'<span style="font-size:0.86rem; font-weight:700; color:{chg_col}; margin-left:6px;">{html.escape(ltp_str)} {html.escape(chg_str)}</span></div>'
        f'<div style="display:flex; gap:5px; align-items:center;">{sc_pill}'
        f'<span class="signal-pill" style="background:{dir_bg}; color:{dir_col};padding:2px 8px;border-radius:999px;font-size:0.72rem;font-weight:700;">{html.escape(direction)}</span></div>'
        f'</div>'
        f'<div class="signal-card-kv" style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;background:rgba(15,23,42,0.65);border:1px solid rgba(51,65,85,0.45);border-radius:8px;padding:8px;margin-bottom:8px;">'
        f'<div><div class="signal-kv-lbl" style="font-size:0.64rem;text-transform:uppercase;color:#94A3B8;font-weight:700;">Entry</div><div class="signal-kv-val" style="font-size:0.84rem;font-weight:700;color:#E2E8F0;margin-top:2px;">{html.escape(entry_str)}</div></div>'
        f'<div><div class="signal-kv-lbl" style="font-size:0.64rem;text-transform:uppercase;color:#94A3B8;font-weight:700;">Stop Loss</div><div class="signal-kv-val" style="font-size:0.84rem;font-weight:700;color:#FDA4AF;margin-top:2px;">{html.escape(sl_str)}</div></div>'
        f'<div><div class="signal-kv-lbl" style="font-size:0.64rem;text-transform:uppercase;color:#94A3B8;font-weight:700;">Target 1</div><div class="signal-kv-val" style="font-size:0.84rem;font-weight:700;color:#6EE7B7;margin-top:2px;">{html.escape(t1_str)}</div></div>'
        f'<div><div class="signal-kv-lbl" style="font-size:0.64rem;text-transform:uppercase;color:#94A3B8;font-weight:700;">Sizing</div><div class="signal-kv-val" style="font-size:0.74rem;font-weight:700;color:#E2E8F0;margin-top:2px;">{html.escape(sizing[:18])}</div></div>'
        f'</div>'
        f'<div class="signal-card-tags" style="display:flex;flex-wrap:wrap;gap:5px;font-size:0.73rem;color:#CBD5E1;">{"".join(tags)}{tv_link}</div>'
        f'</div>'
    )


def render_signal_cards_grid(df: pd.DataFrame, max_cards: int = 20, selected_sym: Optional[str] = None) -> None:
    """Render a responsive multi-column/mobile-1-column grid of Signal Trade Cards."""
    if df is None or df.empty:
        return
    sub = df.head(max_cards)
    cards_html = "".join(
        build_signal_card_html(row, is_selected=(str(row.get("Symbol", row.get("ticker", ""))) == str(selected_sym or "")))
        for _, row in sub.iterrows()
    )
    st.markdown(
        f'<div class="signal-card-grid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(295px,1fr));gap:10px;margin-bottom:10px;">{cards_html}</div>',
        unsafe_allow_html=True,
    )


def build_skeleton_cards_html(
    count: int = 4,
    cols: int = 2,
    height_px: int = 86,
    caption: Optional[str] = None,
) -> str:
    """Build shimmering skeleton card grid HTML for progressive data loading."""
    n = max(1, int(count))
    c = max(1, int(cols))
    h = max(48, int(height_px))
    cap_html = f'<div class="skeleton-caption" style="font-size:0.80rem;color:#94A3B8;font-weight:600;margin-bottom:8px;">⏳ {html.escape(caption)}</div>' if caption else ""
    cards = "".join(
        f'<div class="skeleton-card" style="min-height:{h}px;border-radius:10px;border:1px solid rgba(51,65,85,0.7);padding:12px;background:rgba(22,28,41,0.92);">'
        f'<div class="skeleton-line" style="height:10px;border-radius:6px;background:rgba(148,163,184,0.16);margin-bottom:8px;"></div>'
        f'<div class="skeleton-line lg" style="height:18px;width:58%;border-radius:6px;background:rgba(148,163,184,0.16);margin-bottom:8px;"></div>'
        f'<div class="skeleton-line sm" style="height:10px;width:40%;border-radius:6px;background:rgba(148,163,184,0.16);"></div>'
        f"</div>"
        for _ in range(n)
    )
    return (
        f'<div class="skeleton-wrap" aria-busy="true" style="margin:8px 0 12px 0;">'
        f"{cap_html}"
        f'<div class="skeleton-grid" style="display:grid;grid-template-columns:repeat({c},minmax(0,1fr));gap:10px;--skel-cols:{c};">{cards}</div>'
        f"</div>"
    )


def render_skeleton_cards(
    count: int = 4,
    cols: int = 2,
    height_px: int = 86,
    caption: Optional[str] = None,
) -> None:
    """Render shimmering skeleton placeholders in the active container/placeholder."""
    st.markdown(
        build_skeleton_cards_html(count=count, cols=cols, height_px=height_px, caption=caption),
        unsafe_allow_html=True,
    )


def render_top_anchor(anchor_id: str = "sv2-top-anchor") -> None:
    """Render an invisible top anchor target for zero-JS mobile quick-jump FAB."""
    st.markdown(f'<div id="{html.escape(anchor_id)}"></div>', unsafe_allow_html=True)


def render_mobile_back_to_top_fab(
    target_id: str = "sv2-top-anchor",
    label: str = "↑ Top & Filters",
) -> None:
    """Render a floating Back-to-Top quick-jump pill visible only on mobile screens."""
    st.markdown(
        f'<a class="mobile-fab-top" href="#{html.escape(target_id)}">{html.escape(label)}</a>',
        unsafe_allow_html=True,
    )


def get_mobile_chart_config(compact: bool = False) -> Optional[Dict[str, Any]]:
    """Return touch-safe Plotly config that hides floating modebar and prevents accidental scroll zoom traps."""
    return {"displayModeBar": False, "scrollZoom": False} if compact else None


_MOBILE_NAV_PAGES: List[tuple] = [
    ("/", "🏠 V1"),
    ("/Screener_V2", "🚀 V2"),
    ("/Fibonacci_Watchlist", "📐 Fib"),
    ("/Money_Zone_Watchlist", "🔮 Money Zone"),
    ("/Sector_Relative_Strength", "🏛️ Sector RS"),
    ("/Monthly_Pivot_Watchlist", "🎯 M-Pivots"),
    ("/Index_Tracker", "📈 Indices"),
    ("/Index_Fibonacci_Watchlist", "🧭 Idx Fib"),
    ("/Monthly_R2_S2_Weekly_Pivot", "📅 R2/S2"),
]


def render_mobile_page_switcher(current_path: str = "") -> None:
    """Render a 1-tap horizontal quick page switcher visible only on mobile viewports."""
    pills = "".join(
        f'<a class="mobile-nav-pill{" active" if current_path == href else ""}" '
        f'href="{html.escape(href)}" target="_self">{html.escape(lbl)}</a>'
        for href, lbl in _MOBILE_NAV_PAGES
    )
    st.markdown(f'<nav class="mobile-page-nav" aria-label="Quick Page Navigation">{pills}</nav>', unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str = "", meta_badge: str = "") -> None:
    """Render a crisp unified page header strip with optional compact session badge."""
    badge_html = f'<span class="page-header-meta">{html.escape(meta_badge)}</span>' if meta_badge else ""
    sub_html = f'<div style="font-size:0.84rem;color:#94A3B8;margin:-4px 0 10px 0;">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="page-header-strip">'
        f'<div class="page-header-title">{html.escape(title)}</div>'
        f"{badge_html}"
        f"</div>{sub_html}",
        unsafe_allow_html=True,
    )


_CLEAN_COL_LABELS: Dict[str, str] = {
    "Aligned_Regime": "30W Regime",
    "Sector_30W_Regime": "Sector 30W",
    "Stock_30W_SMA": "30W SMA",
    "Stock_30W_Dist%": "30W Dist %",
    "Stock_30W_Slope%": "30W Slope %",
    "Index_30W_SMA": "30W SMA",
    "Index_30W_Dist%": "30W Dist %",
    "Index_30W_Slope%": "30W Slope %",
    "Stock_30W_ATR_Mult": "ATR Mult",
    "Weekly_Confirm_Status": "Weekly Lock",
    "Chop_Zone_Badge": "Chop",
    "Freshness_Tag": "Freshness",
    "ATR%_14D": "ATR %",
    "UD_Vol_Ratio_50D": "U/D Vol",
    "Extended_Flag": "Extended",
    "Master_Direction": "Direction",
    "Master_Structural_State": "State",
    "Plan_Entry": "Entry",
    "Plan_SL": "Stop Loss",
    "Plan_T1": "Target 1",
    "Plan_T2": "Target 2",
    "Sizing_Status": "Sizing",
    "Recommended_Lots": "Lots",
    "Trading_Days_To_Expiry": "DTE",
    "Risk_Per_Lot_INR": "Risk / Lot",
    "Risk_Direction": "Direction",
    "Primary_Setup_Type": "Setup",
    "Contract_Series": "Series",
    "Next_W_Pivot": "Next W-PP",
    "Next_W_High_CPR": "Next W-TC",
    "Next_W_Low_CPR": "Next W-BC",
    "Next_W_CPR_Width%": "Next CPR %",
    "Next_W_Cam_H4": "Next H4",
    "Next_W_VAH": "Next VAH",
    "Next_W_VAL": "Next VAL",
    "Watchlist_Setups": "Setups",
    "MTF_Signal": "MTF Signal",
    "Dist_VWAP%": "VWAP Dist %",
    "Swing_Setup_Tag": "Swing Tag",
    "RS_Alpha%": "RS Alpha %",
    "OI_2D_Change%": "2D OI %",
    "Bullish_Gate_Pass": "Bull Gate",
    "Bearish_Gate_Pass": "Bear Gate",
    "Stage0_Matrix_Verdict": "Matrix Verdict",
    "Playbook_Tag": "Playbook",
    "Sub_Stage": "Sub-Stage",
    "Clear_Air_Tag": "Clear Air",
    "Stage1_Base_Weeks": "Base (W)",
    "Stage3_Churn_Flag": "Stage 3 Churn",
}


def build_clean_column_config(
    data: Any,
    existing_config: Optional[Dict[Any, Any]] = None,
) -> Optional[Dict[Any, Any]]:
    """Attach clean human-readable headers and visual score bars while preserving caller column_config."""
    if data is None:
        return existing_config
    raw_df = getattr(data, "data", data)
    if isinstance(raw_df, pd.DataFrame):
        if isinstance(raw_df.columns, pd.MultiIndex):
            return existing_config
        cols = list(raw_df.columns)
    elif isinstance(raw_df, dict) and raw_df:
        cols = list(raw_df.keys())
    else:
        return existing_config
    if not cols:
        return existing_config

    merged: Dict[Any, Any] = dict(existing_config) if existing_config else {}
    for col in cols:
        if col in merged:
            continue
        col_str = str(col)
        if col_str in ("Master_Confluence_Score", "Confluence_Score"):
            try:
                merged[col] = st.column_config.ProgressColumn(
                    "Score", min_value=0, max_value=100, format="%.0f"
                )
                continue
            except Exception:
                pass
        if col_str in _CLEAN_COL_LABELS:
            merged[col] = st.column_config.Column(_CLEAN_COL_LABELS[col_str])
    return merged or existing_config
