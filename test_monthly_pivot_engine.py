import unittest
import pandas as pd
import numpy as np
from monthly_pivot_engine import (
    calculate_monthly_pivots,
    evaluate_stock_monthly_levels,
    scan_universe_monthly_levels,
)


class TestMonthlyPivotEngine(unittest.TestCase):
    def setUp(self):
        # Create 3 months of daily data (Sept, Oct, Nov 2026)
        dates = pd.date_range(start="2026-09-01", end="2026-11-28", freq="B")
        n = len(dates)
        np.random.seed(42)
        base_price = 1000.0
        prices = [base_price]
        for _ in range(n - 1):
            prices.append(prices[-1] + np.random.uniform(-10, 10))

        self.df_d = pd.DataFrame(
            {
                "Open": [p - 2.0 for p in prices],
                "High": [p + 15.0 for p in prices],
                "Low": [p - 15.0 for p in prices],
                "Close": prices,
                "Volume": [100000] * n,
            },
            index=dates,
        )

    def test_calculate_monthly_pivots_math_and_history(self):
        target_date = pd.Timestamp("2026-11-15")
        pivots = calculate_monthly_pivots(self.df_d, target_date=target_date)
        self.assertIsNotNone(pivots)

        # Active Month Pivots come from October 2026 (M-1)
        oct_data = self.df_d[self.df_d.index.month == 10]
        exp_h = oct_data["High"].max()
        exp_l = oct_data["Low"].min()
        exp_c = oct_data["Close"].iloc[-1]
        exp_pp = (exp_h + exp_l + exp_c) / 3.0
        exp_r1 = 2.0 * exp_pp - exp_l
        exp_s1 = 2.0 * exp_pp - exp_h

        self.assertAlmostEqual(pivots["Monthly_PP"], round(exp_pp, 2), places=2)
        self.assertAlmostEqual(pivots["Monthly_R1"], round(exp_r1, 2), places=2)
        self.assertAlmostEqual(pivots["Monthly_S1"], round(exp_s1, 2), places=2)

        # Previous Historical Month Pivots come from September 2026 (M-2)
        sep_data = self.df_d[self.df_d.index.month == 9]
        sep_h = sep_data["High"].max()
        sep_l = sep_data["Low"].min()
        sep_c = sep_data["Close"].iloc[-1]
        sep_pp = (sep_h + sep_l + sep_c) / 3.0
        self.assertAlmostEqual(pivots["Prev_Monthly_PP"], round(sep_pp, 2), places=2)
        self.assertEqual(pivots["Prev_Month_Label"], "September 2026")
        self.assertIn("Monthly_Pivot_Trend", pivots)

        # Forward Projected Next-Month Pivots come from November MTD
        self.assertTrue(pd.notna(pivots["Next_Month_PP"]))
        self.assertTrue(pd.notna(pivots["Next_Month_R1"]))
        self.assertTrue(pd.notna(pivots["Next_Month_S1"]))
        self.assertIn("December 2026", pivots["Next_Month_Label"])

    def test_evaluate_stock_monthly_levels_zones_and_triggers(self):
        target_date = pd.Timestamp("2026-11-15")
        pivots = calculate_monthly_pivots(self.df_d, target_date=target_date)
        r1 = pivots["Monthly_R1"]
        r2 = pivots["Monthly_R2"]
        s1 = pivots["Monthly_S1"]
        s2 = pivots["Monthly_S2"]
        pp = pivots["Monthly_PP"]

        # Breakout > R2
        eval_bo = evaluate_stock_monthly_levels("TEST", self.df_d, ltp=r2 + 50.0, target_date=target_date)
        self.assertEqual(eval_bo["Zone_Category"], "Breakout_R2")
        self.assertTrue(eval_bo["Is_Macro_Breakout"])

        # Breakdown < S2
        eval_bd = evaluate_stock_monthly_levels("TEST", self.df_d, ltp=s2 - 50.0, target_date=target_date)
        self.assertEqual(eval_bd["Zone_Category"], "Breakdown_S2")
        self.assertTrue(eval_bd["Is_Macro_Breakdown"])

        # Trigger: Near / Bounce at R1 or Pivot
        eval_pp = evaluate_stock_monthly_levels("TEST", self.df_d, ltp=pp, target_date=target_date)
        self.assertTrue(eval_pp["Is_Pivot_Trigger"])
        self.assertTrue(eval_pp["Has_Pivot_Or_R1_Trigger"])

        eval_r1 = evaluate_stock_monthly_levels("TEST", self.df_d, ltp=r1, target_date=target_date)
        self.assertTrue(eval_r1["Is_R1_Trigger"])
        self.assertTrue(eval_r1["Has_Pivot_Or_R1_Trigger"])

        eval_s1 = evaluate_stock_monthly_levels("TEST", self.df_d, ltp=s1, target_date=target_date)
        self.assertTrue(eval_s1["Is_S1_Trigger"])
        self.assertTrue(eval_s1["Has_S1_Trigger"])

    def test_camarilla_toggle(self):
        target_date = pd.Timestamp("2026-11-15")
        res_no_cam = evaluate_stock_monthly_levels(
            "TEST", self.df_d, ltp=1000.0, include_camarilla=False, target_date=target_date
        )
        self.assertNotIn("Monthly_Cam_H3", res_no_cam)

        res_cam = evaluate_stock_monthly_levels(
            "TEST", self.df_d, ltp=1000.0, include_camarilla=True, target_date=target_date
        )
        self.assertIn("Monthly_Cam_H3", res_cam)
        self.assertIn("Monthly_Cam_H4", res_cam)
        self.assertIn("Monthly_Cam_L3", res_cam)
        self.assertIn("Monthly_Cam_L4", res_cam)

    def test_scan_universe(self):
        cache = {"STOCK_A": self.df_d, "STOCK_B": self.df_d}
        df_scan = scan_universe_monthly_levels(["STOCK_A", "STOCK_B"], daily_cache=cache)
        self.assertEqual(len(df_scan), 2)
        for col in [
            "Nearest_Level", "Monthly_R1", "Prev_Monthly_R1",
            "Next_Month_PP", "Next_Month_R1", "Trigger_Signals",
            "Has_Pivot_Or_R1_Trigger", "Is_Next_Month_Notify"
        ]:
            self.assertIn(col, df_scan.columns)


if __name__ == "__main__":
    unittest.main()
