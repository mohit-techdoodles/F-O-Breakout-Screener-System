"""Unit tests for Confluence Screener & Swing Playbook Engine (Stan Weinstein + Money Zone + Fib + UI Tab)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import confluence_screener_engine as cse
import screener_snapshot_worker as ssw


def _make_base_then_breakout_daily(base_days: int = 160) -> pd.DataFrame:
    """Build 160d flat Stage 1 base around 500 followed by 3 weeks of high-volume Stage 2A breakout."""
    total = base_days + 20
    dates = pd.bdate_range("2025-11-03", periods=total)
    rng = np.random.default_rng(7)
    base_c = 500.0 + np.sin(np.linspace(0, 6 * np.pi, base_days)) * 12.0 + rng.normal(0, 1.5, base_days)
    bo_c = np.linspace(518.0, 595.0, 20)
    closes = np.concatenate([base_c, bo_c])
    vols = np.concatenate([np.full(base_days, 100_000.0), np.full(15, 110_000.0), np.full(5, 320_000.0)])
    return pd.DataFrame(
        {
            "Open": closes * 0.996,
            "High": closes * 1.012,
            "Low": closes * 0.988,
            "Close": closes,
            "Volume": vols,
        },
        index=dates,
    )


def _make_churn_daily(days: int = 180) -> pd.DataFrame:
    """Build Stage 3 churning series: elevated >=1.3x recent 4W volume, flat +-3% 4W price, expanding W range."""
    dates = pd.bdate_range("2025-11-03", periods=days)
    closes = np.concatenate([np.linspace(400.0, 600.0, days - 20), np.full(20, 602.0) + np.sin(np.arange(20)) * 3.0])
    highs = np.concatenate([closes[:-20] * 1.008, closes[-20:] * 1.035])
    lows = np.concatenate([closes[:-20] * 0.992, closes[-20:] * 0.965])
    vols = np.concatenate([np.full(days - 20, 100_000.0), np.full(20, 220_000.0)])
    return pd.DataFrame(
        {"Open": closes, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )


class TestConfluenceScreenerEngine(unittest.TestCase):
    def test_round_number_stop_nudge(self):
        # Round ₹1,000 / ₹500 stops nudged away by +-0.5%
        self.assertAlmostEqual(cse.nudge_round_number_stop(1000.0, bias="LONG"), 995.0, places=2)
        self.assertAlmostEqual(cse.nudge_round_number_stop(1000.0, bias="SHORT"), 1005.0, places=2)
        self.assertAlmostEqual(cse.nudge_round_number_stop(500.0, bias="LONG"), 497.5, places=2)
        self.assertAlmostEqual(cse.nudge_round_number_stop(800.0, bias="LONG"), 796.0, places=2)
        # Non-round stop left intact (snapped to 0.05 tick)
        self.assertAlmostEqual(cse.nudge_round_number_stop(734.23, bias="LONG"), 734.25, places=2)

    def test_classify_all_6_swing_playbooks_and_guardrails(self):
        base_bull = {
            "aligned_regime": "BULL",
            "extension_tag": "NORMAL",
            "close": 1020.0,
            "base_weeks": 14,
            "clear_air": True,
            "broke_darvas_top": True,
            "monthly_vah": 1010.0,
            "monthly_val": 960.0,
            "monthly_poc": 985.0,
            "weekly_vah": 1005.0,
            "base_low": 970.0,
            "weekly_vol_ratio_4w": 2.3,
            "in_golden_pocket_long": False,
            "near_vah_support": False,
            "pullback_vol_ratio_4w": 1.1,
            "bullish_reversal_close": False,
            "fib_786_long": 950.0,
            "bb_kc_bull_fire": False,
            "darvas_floor": 990.0,
            "up_down_vol_50d": 1.3,
        }
        p1 = cse.classify_swing_trigger(base_bull)
        self.assertEqual(p1["playbook"], "L1_STAGE2A_LAUNCH")
        self.assertEqual(p1["bias"], "LONG")
        self.assertLess(p1["stop"], 960.0)

        # Climax overbought blocked from L1-L3
        climax = {**base_bull, "extension_tag": "CLIMAX_OVERBOUGHT"}
        self.assertIsNone(cse.classify_swing_trigger(climax))

        # L2 Golden VAH Retest (dry-up < 0.70x)
        l2_row = {
            **base_bull,
            "base_weeks": 4,
            "broke_darvas_top": False,
            "in_golden_pocket_long": True,
            "near_vah_support": True,
            "pullback_vol_ratio_4w": 0.55,
            "bullish_reversal_close": True,
        }
        p2 = cse.classify_swing_trigger(l2_row)
        self.assertEqual(p2["playbook"], "L2_GOLDEN_VAH_RETEST")
        self.assertEqual(p2["bias"], "LONG")

        # L3 Stage 2B Squeeze (blocked when EXTENDED)
        l3_row = {**base_bull, "base_weeks": 4, "clear_air": False, "weekly_vol_ratio_4w": 1.1, "bb_kc_bull_fire": True}
        p3 = cse.classify_swing_trigger(l3_row)
        self.assertEqual(p3["playbook"], "L3_STAGE2B_SQUEEZE")
        self.assertIsNone(cse.classify_swing_trigger({**l3_row, "extension_tag": "EXTENDED"}))

        # S1 Stage 4A Trapdoor (Asymmetric: no volume gate)
        s1_row = {
            "aligned_regime": "BEAR",
            "extension_tag": "NORMAL",
            "close": 480.0,
            "broke_darvas_bottom": True,
            "monthly_val": 495.0,
            "monthly_poc": 510.0,
            "monthly_vah": 525.0,
            "darvas_bottom": 500.0,
            "ext_atr": -1.2,
            "in_golden_pocket_short": False,
            "near_30w_or_val_resist": False,
            "bounce_vol_ratio_4w": 1.0,
            "bearish_reversal_close": False,
            "fib_786_short": 540.0,
        }
        ps1 = cse.classify_swing_trigger(s1_row)
        self.assertEqual(ps1["playbook"], "S1_STAGE4A_TRAPDOOR")
        self.assertEqual(ps1["bias"], "SHORT")
        self.assertIsNone(cse.classify_swing_trigger({**s1_row, "extension_tag": "CAPITULATION_OVERSOLD"}))

        # S2 Bear Rally Reject
        s2_row = {
            **s1_row,
            "broke_darvas_bottom": False,
            "in_golden_pocket_short": True,
            "near_30w_or_val_resist": True,
            "bounce_vol_ratio_4w": 0.60,
            "bearish_reversal_close": True,
        }
        ps2 = cse.classify_swing_trigger(s2_row)
        self.assertEqual(ps2["playbook"], "S2_BEAR_RALLY_REJECT")

        # S3 Climax 50EMA Break requires allow_early_dist_override=True
        s3_row = {
            "aligned_regime": "BULL",
            "extension_tag": "CLIMAX_OVERBOUGHT",
            "close": 900.0,
            "stage3_vah_rejection": True,
            "broke_50ema_down": True,
            "monthly_val": 920.0,
            "monthly_vah": 980.0,
        }
        self.assertIsNone(cse.classify_swing_trigger(s3_row, allow_early_dist_override=False))
        ps3 = cse.classify_swing_trigger(s3_row, allow_early_dist_override=True)
        self.assertEqual(ps3["playbook"], "S3_CLIMAX_50EMA_BREAK")
        self.assertEqual(ps3["bias"], "SHORT")

    def test_weinstein_enhancements_and_0_to_100_scoring(self):
        df_bo = _make_base_then_breakout_daily(160)
        enh = cse.compute_weinstein_enhancements(
            df_bo,
            row_dict={"Aligned_Regime": "Stage 2", "Weeks_Since_30W_Cross": 3, "Stock_30W_ATR_Mult": 1.1, "Stock_30W_Dist%": 9.5},
        )
        self.assertEqual(enh["sub_stage"], "2A")
        self.assertGreaterEqual(enh["base_weeks"], 6)
        self.assertEqual(enh["clear_air_tag"], "CLEAR_AIR")
        self.assertGreaterEqual(enh["weekly_vol_ratio_4w"], 2.0)

        df_churn = _make_churn_daily(180)
        enh_ch = cse.compute_weinstein_enhancements(
            df_churn,
            row_dict={"Aligned_Regime": "Stage 2", "Weeks_Since_30W_Cross": 14, "Stock_30W_ATR_Mult": 1.8, "Stock_30W_Dist%": 14.0},
        )
        self.assertTrue(enh_ch["stage3_churn"])
        self.assertEqual(enh_ch["sub_stage"], "2C->3")

        # 0-100 Scoring & Guardrail Penalties (+25+25+20+15+15 = 100 clean; -10-10-15 = 65 penalized)
        perfect_row = {
            "aligned_regime": "BULL",
            "sector_30w_regime": "BULL",
            "slope_state": "RISING",
            "close": 1020.0,
            "monthly_vah": 1010.0,
            "clear_air": True,
            "clear_air_tag": "CLEAR_AIR",
            "weekly_vol_ratio_4w": 2.4,
            "base_weeks": 14,
            "weekly_confirm_status": "CONFIRMED_BULL",
            "extension_tag": "NORMAL",
            "is_chop_zone": False,
        }
        sc_clean = cse.score_confluence_playbook(perfect_row, {"playbook": "L1_STAGE2A_LAUNCH", "bias": "LONG"})
        self.assertEqual(sc_clean["confluence_score"], 100)
        self.assertEqual(sc_clean["pilot_size_cap"], 1.0)

        penalized_row = {
            **perfect_row,
            "weekly_confirm_status": "UNCONFIRMED_BULL",
            "extension_tag": "EXTENDED",
            "clear_air": False,
            "clear_air_tag": "OVERHEAD_SUPPLY",
            "is_chop_zone": True,
        }
        # Missing clear_air/GP removes +15 Fib layer -> base 85 minus (10+10+10+15=45) = 40
        sc_pen = cse.score_confluence_playbook(penalized_row, {"playbook": "L1_STAGE2A_LAUNCH", "bias": "LONG"})
        self.assertEqual(sc_pen["confluence_score"], 40)
        self.assertEqual(sc_pen["pilot_size_cap"], 0.5)
        self.assertIn("UNCONFIRMED(-10)", sc_pen["guardrail_summary"])
        self.assertIn("CHOP_ZONE(-15)", sc_pen["guardrail_summary"])

    def test_snapshot_enrichment_and_streamlit_tab_apptest(self):
        # Verify dedicated tab renders cleanly & auto-adjusts min_score when breadth < 35%
        snap = pd.DataFrame([
            {
                "ticker": "INFY", "Symbol": "INFY", "sector": "NIFTY_IT",
                "Aligned_Regime": "Stage 2", "Stock_30W_Slope%": 1.45,
                "playbook": "L1_STAGE2A_LAUNCH", "bias": "LONG",
                "confluence_score": 88, "sub_stage": "2A", "clear_air_tag": "CLEAR_AIR",
                "base_weeks": 14, "stock_dist_30w_pct": 8.5, "ext_atr": 1.1, "abs_ext_atr": 1.1,
                "close": 1560.0, "structural_stop": 1492.5, "target_1": 1680.0, "rr_ratio": 1.78,
                "weekly_confirm_status": "CONFIRMED_BULL", "guardrail_summary": "Clean", "pilot_size_cap": 1.0,
            },
            {
                "ticker": "TCS", "Symbol": "TCS", "sector": "NIFTY_IT",
                "Aligned_Regime": "Stage 2", "Stock_30W_Slope%": 0.92,
                "playbook": "L2_GOLDEN_VAH_RETEST", "bias": "LONG",
                "confluence_score": 74, "sub_stage": "2B", "clear_air_tag": "MODERATE",
                "base_weeks": 10, "stock_dist_30w_pct": 12.1, "ext_atr": 1.9, "abs_ext_atr": 1.9,
                "close": 4120.0, "structural_stop": 3980.0, "target_1": 4380.0, "rr_ratio": 1.86,
                "weekly_confirm_status": "UNCONFIRMED_BULL", "guardrail_summary": "UNCONFIRMED(-10)", "pilot_size_cap": 0.5,
            },
        ])

        def _app_low_breadth():
            import pandas as pd
            import tabs.confluence_screener as tcs
            df_in = pd.DataFrame({
                "ticker": ["INFY", "TCS"], "Symbol": ["INFY", "TCS"], "sector": ["NIFTY_IT", "NIFTY_IT"],
                "Aligned_Regime": ["Stage 2", "Stage 2"], "Stock_30W_Slope%": [1.45, 0.92],
                "playbook": ["L1_STAGE2A_LAUNCH", "L2_GOLDEN_VAH_RETEST"], "bias": ["LONG", "LONG"],
                "confluence_score": [88, 74], "sub_stage": ["2A", "2B"], "clear_air_tag": ["CLEAR_AIR", "MODERATE"],
                "base_weeks": [14, 10], "stock_dist_30w_pct": [8.5, 12.1], "ext_atr": [1.1, 1.9], "abs_ext_atr": [1.1, 1.9],
                "close": [1560.0, 4120.0], "structural_stop": [1492.5, 3980.0], "target_1": [1680.0, 4380.0], "rr_ratio": [1.78, 1.86],
                "weekly_confirm_status": ["CONFIRMED_BULL", "UNCONFIRMED_BULL"],
                "guardrail_summary": ["Clean", "UNCONFIRMED(-10)"], "pilot_size_cap": [1.0, 0.5],
            })
            tcs.render_confluence_screener_tab(df_in, 28.0, lambda s: None, None)

        at = AppTest.from_function(_app_low_breadth).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        # Breadth 28% < 35% auto-defaults Min Score slider to 80!
        self.assertEqual(at.session_state["conf_min_score"], 80)

    def test_three_state_slope_classifier_and_dual_deck_split_tabs(self):
        # Verify classify_30w_slope exact 4-week +/-0.25% classification & badge format
        s_rise = cse.classify_30w_slope(pd.Series([100.0, 100.2, 100.5, 101.0, 102.0]))
        self.assertEqual(s_rise["slope_state"], "RISING")
        self.assertEqual(s_rise["slope_4w_pct"], 2.0)
        self.assertEqual(s_rise["slope_badge"], "Rising (+2.00%)")

        s_flat = cse.classify_30w_slope(pd.Series([100.0, 100.05, 100.08, 100.10, 100.12]))
        self.assertEqual(s_flat["slope_state"], "FLAT")
        self.assertEqual(s_flat["slope_4w_pct"], 0.12)
        self.assertEqual(s_flat["slope_badge"], "Flat (+0.12%)")

        s_fall = cse.classify_30w_slope(pd.Series([100.0, 99.5, 99.0, 98.5, 98.0]))
        self.assertEqual(s_fall["slope_state"], "FALLING")
        self.assertEqual(s_fall["slope_4w_pct"], -2.0)
        self.assertEqual(s_fall["slope_badge"], "Falling (-2.00%)")

        def _app_dual_deck():
            import pandas as pd
            import tabs.confluence_screener as tcs
            df_in = pd.DataFrame([
                {
                    "ticker": "INFY", "Symbol": "INFY", "sector": "NIFTY_IT",
                    "Aligned_Regime": "Stage 2", "Stock_30W_Slope": "RISING", "Stock_30W_Slope%": 1.45,
                    "stock_slope_state": "RISING", "stock_slope_badge": "Rising (+1.45%)",
                    "sector_slope_state": "RISING", "sector_slope_badge": "Rising (+0.95%)",
                    "playbook": "L1_STAGE2A_LAUNCH", "bias": "LONG",
                    "confluence_score": 88, "sub_stage": "2A", "clear_air_tag": "CLEAR_AIR",
                    "base_weeks": 14, "stock_dist_30w_pct": 8.5, "ext_atr": 1.1, "abs_ext_atr": 1.1,
                    "extension_tag": "NORMAL", "close": 1560.0, "structural_stop": 1492.5,
                    "target_1": 1680.0, "rr_ratio": 1.78, "weekly_confirm_status": "CONFIRMED_BULL",
                    "guardrail_summary": "Clean", "pilot_size_cap": 1.0,
                    "s3_override_eligible": False,
                },
                {
                    "ticker": "RELIANCE", "Symbol": "RELIANCE", "sector": "NIFTY_ENERGY",
                    "Aligned_Regime": "Stage 2", "Stock_30W_Slope": "FLAT", "Stock_30W_Slope%": 0.10,
                    "stock_slope_state": "FLAT", "stock_slope_badge": "Flat (+0.10%)",
                    "sector_slope_state": "FLAT", "sector_slope_badge": "Flat (+0.05%)",
                    "playbook": "L2_GOLDEN_VAH_RETEST", "bias": "LONG",
                    "confluence_score": 82, "sub_stage": "2A", "clear_air_tag": "CLEAR_AIR",
                    "base_weeks": 12, "stock_dist_30w_pct": 6.0, "ext_atr": 0.8, "abs_ext_atr": 0.8,
                    "extension_tag": "NORMAL", "close": 2950.0, "structural_stop": 2840.0,
                    "target_1": 3180.0, "rr_ratio": 2.09, "weekly_confirm_status": "CONFIRMED_BULL",
                    "guardrail_summary": "Clean", "pilot_size_cap": 1.0,
                    "s3_override_eligible": False,
                },
                {
                    "ticker": "WIPRO", "Symbol": "WIPRO", "sector": "NIFTY_IT",
                    "Aligned_Regime": "Stage 4", "Stock_30W_Slope": "FALLING", "Stock_30W_Slope%": -1.10,
                    "stock_slope_state": "FALLING", "stock_slope_badge": "Falling (-1.10%)",
                    "sector_slope_state": "FALLING", "sector_slope_badge": "Falling (-0.65%)",
                    "playbook": "S1_STAGE4A_TRAPDOOR", "bias": "SHORT",
                    "confluence_score": 84, "sub_stage": "4A", "clear_air_tag": "MODERATE",
                    "base_weeks": 8, "stock_dist_30w_pct": -7.5, "ext_atr": -1.3, "abs_ext_atr": 1.3,
                    "extension_tag": "NORMAL", "close": 445.0, "structural_stop": 472.0,
                    "target_1": 405.0, "rr_ratio": 1.48, "weekly_confirm_status": "CONFIRMED_BEAR",
                    "guardrail_summary": "Clean", "pilot_size_cap": 1.0,
                    "s3_override_eligible": False,
                },
                {
                    "ticker": "TRENT", "Symbol": "TRENT", "sector": "NIFTY_CONSUMPTION",
                    "Aligned_Regime": "Stage 2", "Stock_30W_Slope": "RISING", "Stock_30W_Slope%": 0.80,
                    "stock_slope_state": "RISING", "stock_slope_badge": "Rising (+0.80%)",
                    "sector_slope_state": "RISING", "sector_slope_badge": "Rising (+0.40%)",
                    "playbook": None, "bias": "LONG",
                    "confluence_score": 60, "sub_stage": "2C->3", "clear_air_tag": "MODERATE",
                    "base_weeks": 4, "stock_dist_30w_pct": 14.0, "ext_atr": 2.2, "abs_ext_atr": 2.2,
                    "extension_tag": "EXTENDED", "close": 6120.0, "structural_stop": 5890.0,
                    "target_1": 6500.0, "rr_ratio": 1.65, "weekly_confirm_status": "CONFIRMED_BULL",
                    "guardrail_summary": "EXTENDED(-10)", "pilot_size_cap": 1.0,
                    "s3_override_eligible": True, "s3_override_score": 85,
                    "s3_override_stop": 6350.0, "s3_override_target_1": 5720.0,
                    "s3_override_rr": 1.74, "s3_override_guardrail": "STAGE3_CHURN",
                },
            ])
            tcs.render_confluence_screener_tab(df_in, 55.0, lambda s: None, None)

        at = AppTest.from_function(_app_dual_deck).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        # Default 30W slope filter is ["RISING", "FALLING"] -> excludes FLAT RELIANCE initially
        self.assertEqual(set(at.session_state["conf_30w_slopes"]), {"RISING", "FALLING"})
        self.assertEqual(len(at.dataframe), 2)
        df_long_out = at.dataframe[0].value
        df_short_out = at.dataframe[1].value
        self.assertEqual(df_long_out["ticker"].tolist(), ["INFY"])
        self.assertEqual(df_short_out["ticker"].tolist(), ["WIPRO"])
        self.assertIn("sector_slope_badge", df_long_out.columns)
        self.assertIn("stock_slope_badge", df_long_out.columns)

        # Turning ON Allow S3 Override surfaces TRENT (> 30W SMA breakdown) inside Falling / Short Setups
        s3_toggles = [t for t in at.toggle if t.key == "conf_allow_s3_override"]
        self.assertEqual(len(s3_toggles), 1)
        s3_toggles[0].set_value(True).run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(set(at.dataframe[1].value["ticker"].tolist()), {"WIPRO", "TRENT"})

    def test_mobile_signal_cards_and_compact_columns_for_playbooks_and_30w_slope(self):
        import ui_theme

        css = ui_theme.SHARED_RESPONSIVE_CSS
        self.assertIn('[data-testid="stPills"]', css)

        pb_compact = ui_theme.get_compact_table_columns(
            "playbooks",
            ["ticker", "sector", "sector_slope_badge", "stock_slope_badge", "playbook_display", "confluence_score", "structural_stop", "target_1", "rr_ratio"],
        )
        self.assertEqual(
            pb_compact,
            ["ticker", "stock_slope_badge", "playbook_display", "confluence_score", "structural_stop", "target_1"],
        )

        slp_compact = ui_theme.get_compact_table_columns(
            "slope_30w",
            ["Symbol", "LTP", "Chg%", "30W Position", "Aligned_Regime", "Stock_30W_Slope%", "Stock_30W_Slope", "Stock_30W_SMA", "Stock_30W_Dist%", "Parent_Sector"],
        )
        self.assertEqual(
            slp_compact,
            ["Symbol", "LTP", "Aligned_Regime", "Stock_30W_Slope%", "Stock_30W_Slope", "Stock_30W_Dist%"],
        )

        card_html = ui_theme.build_signal_card_html({
            "ticker": "SOLARINDS",
            "close": 11200.0,
            "confluence_score": 85,
            "bias": "LONG",
            "Aligned_Regime": "Stage 2",
            "stock_slope_badge": "Rising (+1.23%)",
            "sector_slope_badge": "Rising (+0.85%)",
            "playbook_display": "L2: Golden VAH Retest",
            "structural_stop": 10750.0,
            "target_1": 12100.0,
        })
        self.assertIn("SOLARINDS", card_html)
        self.assertIn("Stk: Rising (+1.23%)", card_html)
        self.assertIn("Sec: Rising (+0.85%)", card_html)

        def _app_mobile_cards():
            import pandas as pd
            import streamlit as st
            import tabs.confluence_screener as tcs
            st.session_state["sv2_view_mode"] = "📱 Signal Cards"
            st.session_state["sv2_mobile_preset"] = True
            df_in = pd.DataFrame([
                {
                    "ticker": "INFY", "Symbol": "INFY", "sector": "NIFTY_IT",
                    "Aligned_Regime": "Stage 2", "Stock_30W_Slope": "RISING", "Stock_30W_Slope%": 1.45,
                    "stock_slope_state": "RISING", "stock_slope_badge": "Rising (+1.45%)",
                    "sector_slope_state": "RISING", "sector_slope_badge": "Rising (+0.95%)",
                    "playbook": "L1_STAGE2A_LAUNCH", "bias": "LONG",
                    "confluence_score": 88, "sub_stage": "2A", "clear_air_tag": "CLEAR_AIR",
                    "base_weeks": 14, "stock_dist_30w_pct": 8.5, "ext_atr": 1.1, "abs_ext_atr": 1.1,
                    "extension_tag": "NORMAL", "close": 1560.0, "structural_stop": 1492.5,
                    "target_1": 1680.0, "rr_ratio": 1.78, "weekly_confirm_status": "CONFIRMED_BULL",
                    "guardrail_summary": "Clean", "pilot_size_cap": 1.0,
                }
            ])
            tcs.render_confluence_screener_tab(df_in, 55.0, lambda s: None, None)

        at = AppTest.from_function(_app_mobile_cards).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(any(s.key == "confluence_long_leaderboard_table_mobile_pick" for s in at.selectbox))

    def test_inverted_ext_target_rejected_for_long_and_short(self):
        from confluence_screener_engine import enrich_confluence_playbook_df

        dates = pd.bdate_range("2026-01-01", periods=220)
        closes = np.linspace(800.0, 1083.0, len(dates))
        df_d = pd.DataFrame({
            "Open": closes * 0.995,
            "High": closes * 1.008,
            "Low": closes * 0.992,
            "Close": closes,
            "Volume": np.full(len(dates), 2500000.0),
        }, index=dates)

        snap = pd.DataFrame([
            {
                "Symbol": "SBIN",
                "LTP": 1083.0,
                "Aligned_Regime": "Stage 2",
                "Sector_30W_Regime": "BULL",
                "Stock_30W_Slope": "RISING",
                "Stock_30W_Slope%": 1.25,
                "Weekly_Confirm_Status": "CONFIRMED_BULL",
                # Wrong-side bearish 1H Fib extension (< Close 1083.0) on a LONG Stage 2B setup
                "Ext_Target_1": 1059.93,
                "Fib_Target_1": 1055.00,
                "Swing_High_1H": 1070.0,
                "Swing_Low_1H": 1030.0,
                "Darvas_Any_Breakout": True,
                "Plan_SL": 984.80,
            }
        ])
        out = enrich_confluence_playbook_df(snap, daily_cache={"SBIN": df_d})
        self.assertEqual(out.loc[0, "bias"], "LONG")
        self.assertGreater(float(out.loc[0, "target_1"]), 1083.0)
        self.assertGreater(float(out.loc[0, "rr_ratio"]), 0.0)


if __name__ == "__main__":
    unittest.main()
