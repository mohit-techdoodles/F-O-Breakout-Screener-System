import unittest

from streamlit.testing.v1 import AppTest

import dual_30w_sma_gatekeeper_engine as d30w
import ui_theme


class UiThemeAndStep1Tests(unittest.TestCase):
    def test_shared_css_contains_mobile_rules_and_bento_grid(self):
        css = ui_theme.SHARED_RESPONSIVE_CSS
        self.assertIn("@media (max-width: 768px)", css)
        self.assertIn(".bento-kpi-grid", css)
        self.assertIn("min-height: 44px", css)
        self.assertIn("overflow-x: auto", css)
        self.assertIn("white-space: nowrap", css)

    def test_bento_grid_and_empty_state_render_in_apptest(self):
        code = """
import pwa_launcher
import ui_theme

pwa_launcher.inject_pwa_headers()
ui_theme.render_bento_kpi_grid(
    [
        {"label": "Total", "value": 30, "color": "#60A5FA"},
        {"label": "Bull", "value": 12, "color": "#10B981", "sub": "Stage 2"},
    ],
    desktop_cols=6,
    mobile_cols=2,
)
ui_theme.render_empty_state_card("No Matches", "Relax Stage 0 Gate", icon="🛡️")
"""
        at = AppTest.from_string(code)
        at.run()
        self.assertEqual(len(at.exception), 0)
        joined = "\n".join(m.value for m in at.markdown)
        self.assertIn("bento-kpi-grid", joined)
        self.assertIn("empty-state-card", joined)
        self.assertIn("--bento-mobile-cols: 2", joined)

    def test_rubber_band_compact_mode_ticks(self):
        fig_desktop = d30w.build_rubber_band_gauge_figure(1.4, 0.8, compact=False)
        fig_mobile = d30w.build_rubber_band_gauge_figure(1.4, 0.8, compact=True)
        self.assertEqual(len(fig_desktop.layout.xaxis.tickvals), 9)
        self.assertEqual(len(fig_mobile.layout.xaxis.tickvals), 5)
        self.assertLess(fig_mobile.layout.height, fig_desktop.layout.height)

    def test_step2_compact_columns_and_signal_cards(self):
        import pandas as pd
        from streamlit.testing.v1 import AppTest
        import ui_theme

        cols_all = [
            "Symbol", "Price", "Chg%", "Stage", "Master Score", "Setup",
            "Target_1", "Stop_Loss", "Extra1", "Extra2", "30W_Status",
            "Vol_Ratio", "R_Multiple", "Strategy", "Entry", "Score",
        ]
        for view_type in ("leaderboard", "core_mtf", "money_zone", "swing", "risk"):
            compact = ui_theme.get_compact_table_columns(view_type, cols_all)
            self.assertIsInstance(compact, list)
            self.assertGreater(len(compact), 0)
            self.assertLessEqual(len(compact), 6)
            self.assertEqual(compact[0], "Symbol")
            self.assertTrue(all(c in cols_all for c in compact))

        row = pd.Series({
            "Symbol": "RELIANCE",
            "Price": 2950.50,
            "Chg%": 1.85,
            "Master Score": 88,
            "Stage": "Stage 2",
            "Entry": 2940.0,
            "Target_1": 3100.0,
            "Stop_Loss": 2860.0,
            "30W_Status": "✅ Bullish",
        })
        card_html = ui_theme.build_signal_card_html(row, is_selected=True)
        self.assertIn("RELIANCE", card_html)
        self.assertIn("signal-card", card_html)

        def _app():
            import pandas as pd
            import ui_theme

            df = pd.DataFrame([
                {
                    "Symbol": "RELIANCE",
                    "Price": 2950.50,
                    "Chg%": 1.85,
                    "Master Score": 88,
                    "Stage": "Stage 2",
                    "Entry": 2940.0,
                    "Target_1": 3100.0,
                    "Stop_Loss": 2860.0,
                },
                {
                    "Symbol": "TCS",
                    "Price": 4120.00,
                    "Chg%": -0.45,
                    "Master Score": 72,
                    "Stage": "Stage 1",
                    "Entry": 4100.0,
                    "Target_1": 4300.0,
                    "Stop_Loss": 3990.0,
                },
            ])
            ui_theme.render_signal_cards_grid(df, max_cards=2, selected_sym="RELIANCE")

        at = AppTest.from_function(_app)
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        md_joined = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("RELIANCE", md_joined)
        self.assertIn("TCS", md_joined)

    def test_step3_skeletons_sticky_mobile_and_anchors(self):
        from streamlit.testing.v1 import AppTest
        import ui_theme

        # Sticky mobile CSS & shimmer keyframes present in shared theme
        css = ui_theme.SHARED_RESPONSIVE_CSS
        self.assertIn("@keyframes sv2-shimmer", css)
        self.assertIn(".sv2-triage-marker", css)
        self.assertIn(".mobile-fab-top", css)
        self.assertIn("scroll-snap-type: x proximity", css)

        skel_html = ui_theme.build_skeleton_cards_html(count=4, cols=2, height_px=80, caption="Loading indices...")
        self.assertIn('aria-busy="true"', skel_html)
        self.assertEqual(skel_html.count("skeleton-card"), 4)
        self.assertIn("Loading indices...", skel_html)

        def _app():
            import ui_theme
            ui_theme.inject_responsive_theme()
            ui_theme.render_top_anchor("sv2-top-anchor")
            ui_theme.render_skeleton_cards(count=3, cols=3, caption="Progressive load...")
            ui_theme.render_mobile_back_to_top_fab("sv2-top-anchor", label="↑ Top & Filters")

        at = AppTest.from_function(_app)
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        md_joined = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn('id="sv2-top-anchor"', md_joined)
        self.assertIn("Progressive load...", md_joined)
        self.assertIn('href="#sv2-top-anchor"', md_joined)

    def test_pwa_manifest_and_meta_tags(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parent
        manifest = json.loads((root / "static" / "manifest.json").read_text(encoding="utf-8"))
        srcs = [ic.get("src", "") for ic in manifest.get("icons", [])]
        self.assertIn("icon-192.png", srcs)
        self.assertIn("icon-512.png", srcs)
        self.assertFalse(any("app/static/" in s for s in srcs))
        for s in srcs:
            self.assertTrue((root / "static" / s).exists(), f"Missing icon {s}")

        pwa_src = (root / "pwa_launcher.py").read_text(encoding="utf-8")
        self.assertIn("mobile-web-app-capable", pwa_src)
        self.assertIn("/app/static/manifest.json", pwa_src)

    def test_full_mobile_nav_chart_config_and_card_fallbacks(self):
        from pathlib import Path
        import pandas as pd
        from streamlit.testing.v1 import AppTest
        import ui_theme

        self.assertEqual(ui_theme.get_mobile_chart_config(True), {"displayModeBar": False, "scrollZoom": False})
        self.assertIsNone(ui_theme.get_mobile_chart_config(False))
        self.assertIn(".mobile-page-nav", ui_theme.SHARED_RESPONSIVE_CSS)

        row_formatted = pd.Series({
            "Symbol": "HDFCBANK",
            "LTP (₹)": "₹1,750.25",
            "Chg %": "+1.40%",
            "30W Regime": "✅ Stage 2 Bullish",
            "Monthly PP (₹)": "₹1,720.00",
            "Monthly S1 (₹)": "₹1,680.00",
            "Monthly R1 (₹)": "₹1,790.00",
            "Trigger Signal": "🟢 Monthly R1 Breakout",
        })
        card_html = ui_theme.build_signal_card_html(row_formatted)
        self.assertIn("HDFCBANK", card_html)
        self.assertIn("1,750.25", card_html)
        self.assertIn("1,790.00", card_html)

        def _app():
            import ui_theme
            ui_theme.inject_responsive_theme()
            ui_theme.render_mobile_page_switcher("/Screener_V2")

        at = AppTest.from_function(_app)
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        md_joined = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("mobile-page-nav", md_joined)
        self.assertIn('href="/Screener_V2"', md_joined)

        pages_dir = Path(__file__).resolve().parent / "pages"
        for pf in pages_dir.glob("*.py"):
            txt = pf.read_text(encoding="utf-8")
            self.assertNotIn("(/1_Screener_V2)", txt, f"Broken sidebar route in {pf.name}")

    def test_cloud_css_compaction_and_head_injection(self):
        from pathlib import Path
        import ui_theme

        raw_css = ui_theme.get_raw_css_body()
        self.assertNotIn("\n\n", raw_css)
        self.assertNotIn("<style>", raw_css)
        self.assertNotIn("</style>", raw_css)
        self.assertTrue(all(not line.startswith(" ") for line in raw_css.splitlines()))

        pwa_src = (Path(__file__).resolve().parent / "pwa_launcher.py").read_text(encoding="utf-8")
        self.assertIn("sv2-shared-responsive-theme", pwa_src)
        self.assertIn("get_raw_css_body", pwa_src)

    def test_clean_column_config_page_header_and_tv_link(self):
        import pandas as pd
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        import ui_theme

        df = pd.DataFrame([{
            "Symbol": "TCS",
            "LTP": 4100.0,
            "Aligned_Regime": "Stage 2",
            "Master_Confluence_Score": 82.0,
            "Stock_30W_Dist%": 3.4,
            "Stock_30W_Slope%": 1.45,
            "Index_30W_Slope%": 0.95,
            "Plan_Entry": 4100.0,
        }])
        cfg = ui_theme.build_clean_column_config(df, existing_config={"Symbol": st.column_config.Column("Ticker", pinned=True)})
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["Symbol"]["label"], "Ticker")
        self.assertEqual(cfg["Master_Confluence_Score"]["label"], "Score")
        self.assertEqual(cfg["Stock_30W_Dist%"]["label"], "30W Dist %")
        self.assertEqual(cfg["Stock_30W_Slope%"]["label"], "30W Slope %")
        self.assertEqual(cfg["Index_30W_Slope%"]["label"], "30W Slope %")
        self.assertEqual(cfg["Plan_Entry"]["label"], "Entry")

        compact_lb = ui_theme.get_compact_table_columns("leaderboard", list(df.columns))
        self.assertEqual(compact_lb, ["Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%", "Master_Confluence_Score", "Plan_Entry"])

        card_html = ui_theme.build_signal_card_html(df.iloc[0])
        self.assertIn("tradingview.com/chart/?symbol=NSE:TCS", card_html)
        self.assertIn("Slope +1.45%", card_html)

        def _app():
            import ui_theme
            ui_theme.inject_responsive_theme()
            ui_theme.render_page_header("📈 Test Header", subtitle="Clean layout", meta_badge="Session: Today")

        at = AppTest.from_function(_app).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        md_joined = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("page-header-strip", md_joined)
        self.assertIn("Session: Today", md_joined)


if __name__ == "__main__":
    unittest.main()
