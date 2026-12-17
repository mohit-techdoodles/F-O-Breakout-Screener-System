"""Unit tests for Master Confluence Engine (0-100) & SQLite Alert Deduplication Gate."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import live_automation_workflow as law
import master_confluence_dedup as mcd


class MasterConfluenceDedupTests(unittest.TestCase):
    def test_confluence_scoring_matrix_and_overlap_penalty(self):
        # Perfect 100/100 bullish setup (30 + 25 + 20 + 15 + 10)
        perfect_row = {
            "darvas_state": "BREAKOUT",
            "darvas_upgrade_signal": "NONE",
            "darvas_stack_state": "STACKED_UP",
            "is_golden_pocket": True,
            "vol_fib_confluence_flag": True,
            "alert_trigger": "BULL_SQUEEZE_FIRE",
            "sector_aligned": True,
            "oi_buildup_aligned": True,
            "is_in_ban": False,
            "sizing_status": "OK",
        }
        self.assertEqual(mcd.compute_confluence_score(perfect_row), 100)

        # Partial setup: Coiling (BLACK dot = +10) + Fibonacci Cluster (+15) + Retest (+20) + Non-ban OK (+5) = 50
        partial_row = {
            "darvas_state": "INSIDE_BOX",
            "darvas_upgrade_signal": "RETEST_HOLD_LONG",
            "darvas_stack_state": "NONE",
            "is_cluster_active": True,
            "dot_color": "BLACK",
            "sector_aligned": False,
            "oi_buildup_aligned": False,
            "is_in_ban": False,
            "sizing_status": "OK",
        }
        self.assertEqual(mcd.compute_confluence_score(partial_row), 50)

        # Choppy OVERLAP penalty (-10 from base score)
        overlap_row = dict(partial_row)
        overlap_row["darvas_stack_state"] = "OVERLAP"
        self.assertEqual(mcd.compute_confluence_score(overlap_row), 40)

        # Screener V2 DataFrame enrichment & Top 5 Leaderboard (>= 65)
        rows = []
        for idx, sc_extras in enumerate([
            {"Symbol": "TOP1", "Darvas_State_D": "BREAKOUT", "Darvas_Stack_State_D": "STACKED_UP", "Is_Golden_Pocket": True, "Vol_Fib_Confluence_Flag": True, "BB_KC_Alert_D": "BULL_SQUEEZE_FIRE", "Sector_Quadrant": "Leading", "Sector_Breadth%": 70.0, "OI_Buildup": "Long Buildup", "Sizing_Status": "OK"},
            {"Symbol": "TOP2", "Darvas_Upgrade_Signal_D": "RETEST_HOLD_LONG", "Darvas_Stack_State_D": "STACKED_UP", "Is_Golden_Pocket": True, "BB_KC_Alert_D": "BULL_SQUEEZE_FIRE", "Sector_Quadrant": "Improving", "Sector_Breadth%": 60.0, "Sizing_Status": "OK"},
            {"Symbol": "TOP3", "Darvas_State_D": "BREAKOUT", "Is_Golden_Pocket": True, "Vol_Fib_Confluence_Flag": True, "BB_KC_Alert_D": "BULL_SQUEEZE_FIRE", "Sizing_Status": "OK"},
            {"Symbol": "TOP4", "Darvas_State_D": "BREAKDOWN", "Darvas_Stack_State_D": "STACKED_DOWN", "Is_Cluster_Active": True, "BB_KC_Dot_D": "BLACK", "BB_KC_Mom_Color_D": "BRIGHT_RED", "Sector_Quadrant": "Lagging", "Sector_Breadth%": 25.0},
            {"Symbol": "TOP5", "Darvas_State_D": "BREAKOUT", "Darvas_Stack_State_D": "STACKED_UP", "Is_Golden_Pocket": True, "BB_KC_Dot_D": "BLACK", "BB_KC_Mom_Color_D": "BRIGHT_GREEN", "Sector_Quadrant": "Leading", "Sector_Breadth%": 65.0},
            {"Symbol": "TOP6", "Darvas_State_D": "BREAKOUT", "Is_Golden_Pocket": True, "BB_KC_Alert_D": "BULL_SQUEEZE_FIRE", "Sector_Quadrant": "Leading", "Sector_Breadth%": 65.0},
            {"Symbol": "LOW1", "Darvas_State_D": "FORMING", "Sizing_Status": "OK"},
        ]):
            rows.append(sc_extras)
        df_enriched = mcd.enrich_master_confluence_df(pd.DataFrame(rows))
        top5 = mcd.get_top5_master_leaderboard(df_enriched, min_score=65.0, top_n=5)
        self.assertEqual(len(top5), 5)
        self.assertTrue((top5["Master_Confluence_Score"] >= 65).all())
        self.assertNotIn("LOW1", top5["Symbol"].tolist())
        self.assertEqual(top5["Symbol"].iloc[0], "TOP1")
        self.assertEqual(top5["Master_Confluence_Score"].iloc[0], 100)

    def test_sqlite_cooldown_and_state_upgrade_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "alert_cooldown.db")

            # Score < min_score (65.0) is rejected and does not populate DB
            self.assertFalse(
                mcd.should_dispatch_alert(
                    db_path, "INFY", "BREAKOUT", 60.0, min_score=65.0, cooldown_sec=14400, now_ts=1000
                )
            )

            # First BREAKOUT >= 65 passes at t=1000
            self.assertTrue(
                mcd.should_dispatch_alert(
                    db_path, "INFY", "BREAKOUT", 75.0, min_score=65.0, cooldown_sec=14400, now_ts=1000
                )
            )

            # Duplicate BREAKOUT 30 mins later (t=2800 < 1000 + 14400) is blocked
            self.assertFalse(
                mcd.should_dispatch_alert(
                    db_path, "INFY", "BREAKOUT", 80.0, min_score=65.0, cooldown_sec=14400, now_ts=2800
                )
            )

            # Immediate structural upgrade BREAKOUT (rank 2) -> RETEST_HOLD_LONG (rank 3) bypasses cooldown
            self.assertTrue(
                mcd.should_dispatch_alert(
                    db_path, "INFY", "RETEST_HOLD_LONG", 85.0, min_score=65.0, cooldown_sec=14400, now_ts=2900
                )
            )

            # Same upgraded state 10 mins later is suppressed during 4h cooldown, then allowed after cooldown expires
            self.assertFalse(
                mcd.should_dispatch_alert(
                    db_path, "INFY", "RETEST_HOLD_LONG", 85.0, min_score=65.0, cooldown_sec=14400, now_ts=3500
                )
            )
            self.assertTrue(
                mcd.should_dispatch_alert(
                    db_path, "INFY", "RETEST_HOLD_LONG", 88.0, min_score=65.0, cooldown_sec=14400, now_ts=2900 + 14400
                )
            )

            # Dry-run read-only check returns True without inserting a cooldown row
            self.assertTrue(
                mcd.should_dispatch_alert(
                    db_path, "TCS", "BREAKOUT", 80.0, min_score=65.0, cooldown_sec=14400, now_ts=5000,
                    record_if_dispatched=False,
                )
            )
            with sqlite3.connect(db_path) as conn:
                cnt_infy = conn.execute("SELECT COUNT(*) FROM alert_cooldown WHERE symbol='INFY'").fetchone()[0]
                cnt_tcs = conn.execute("SELECT COUNT(*) FROM alert_cooldown WHERE symbol='TCS'").fetchone()[0]
                self.assertEqual(cnt_infy, 1)
                self.assertEqual(cnt_tcs, 0)

    def test_workflow_cooldown_gating_intraday_and_eod(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "wf_cooldown.db")
            sample_raw = pd.DataFrame([
                {
                    "Symbol": "RELIANCE",
                    "LTP": 2950.0,
                    "Chg%": 2.4,
                    "Opt_A_Bull": True,
                    "Opt_A_Bear": False,
                    "Opt_B_Bull": True,
                    "Opt_B_Bear": False,
                    "Opt_C_Bull": False,
                    "Opt_C_Bear": False,
                    "MTF_Bullish": True,
                    "Is_RVOL_Valid": True,
                    "Is_High_Delivery": True,
                    "PD_VAH": 2948.0,
                    "PD_VAL": 2940.0,
                    "PDH": 2948.0,
                    "PDL": 2940.0,
                    "OI_Buildup": "Long Buildup",
                    "Sector_Quadrant": "Leading",
                    "Sector_Breadth%": 70.0,
                    "Darvas_State_D": "BREAKOUT",
                    "Darvas_Stack_State_D": "STACKED_UP",
                    "Is_Golden_Pocket": True,
                    "Vol_Fib_Confluence_Flag": True,
                    "BB_KC_Alert_D": "BULL_SQUEEZE_FIRE",
                }
            ])
            bundle = {"d_1y": {}, "d_intra": pd.DataFrame(), "d_bench": pd.DataFrame(), "raw_df": sample_raw}

            with patch("live_automation_workflow.is_nse_trading_day", return_value=True), \
                 patch("fno_derivatives_risk_layer.fetch_nse_ban_list", return_value=set()), \
                 patch("fno_derivatives_risk_layer.fetch_nse_lot_sizes", return_value={"RELIANCE": 250}), \
                 patch("live_automation_workflow.send_telegram_alert", return_value=True) as mock_tg:
                # 1. Dry-run returns candidate without mutating cooldown DB
                dry_res = law.run_intraday_ih_scan(
                    universe_symbols=["RELIANCE"],
                    send_alert=False,
                    skip_holiday_check=True,
                    precomputed_bundle=bundle,
                    cooldown_db_path=db_path,
                )
                self.assertEqual(dry_res["count"], 1)
                self.assertEqual(dry_res["setups"][0]["master_score"], 100)
                mock_tg.assert_not_called()

                # 2. First live alert dispatches and records cooldown in SQLite
                res1 = law.run_intraday_ih_scan(
                    universe_symbols=["RELIANCE"],
                    send_alert=True,
                    skip_holiday_check=True,
                    precomputed_bundle=bundle,
                    cooldown_db_path=db_path,
                )
                self.assertEqual(res1["count"], 1)
                self.assertTrue(res1["dispatched"])
                mock_tg.assert_called_once()

                # 3. Immediate duplicate intraday run is suppressed by 4h (14400s) SQLite cooldown
                res2 = law.run_intraday_ih_scan(
                    universe_symbols=["RELIANCE"],
                    send_alert=True,
                    skip_holiday_check=True,
                    precomputed_bundle=bundle,
                    cooldown_db_path=db_path,
                )
                self.assertEqual(res2["count"], 0)
                self.assertFalse(res2["dispatched"])

                # 4. Upgrade to RETEST_HOLD_LONG bypasses cooldown immediately
                upgraded_raw = sample_raw.copy()
                upgraded_raw["Darvas_Upgrade_Signal_D"] = "RETEST_HOLD_LONG"
                bundle_upg = {"d_1y": {}, "d_intra": pd.DataFrame(), "d_bench": pd.DataFrame(), "raw_df": upgraded_raw}
                res3 = law.run_intraday_ih_scan(
                    universe_symbols=["RELIANCE"],
                    send_alert=True,
                    skip_holiday_check=True,
                    precomputed_bundle=bundle_upg,
                    cooldown_db_path=db_path,
                )
                self.assertEqual(res3["count"], 1)
                self.assertEqual(res3["setups"][0]["structural_state"], "RETEST_HOLD_LONG")
                self.assertTrue(res3["dispatched"])

                # 5. EOD swing scan suppresses same state within 24h (86400s)
                res_eod = law.run_eod_swing_scan(
                    universe_symbols=["RELIANCE"],
                    send_alert=True,
                    skip_holiday_check=True,
                    precomputed_bundle=bundle_upg,
                    cooldown_db_path=db_path,
                )
                self.assertEqual(res_eod["count"], 0)
                self.assertFalse(res_eod["dispatched"])


if __name__ == "__main__":
    unittest.main()
