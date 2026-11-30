"""
Unit Tests for monday_s1_bounce_scanner.py
Validates full compliance with:
- Monday Weekly S1 1st-Hour Support Reversal & Resistance Confluence Scanner
- Core Rejection / Bounce Criteria (Test/Pierce, Close Above, Bullish Structure)
- Multi-Timeframe Support Level Engine (9 derived levels)
- Support Confluence Clustering (<= 0.75% tolerance)
- Output Record Schema
"""

import unittest
from unittest import mock
import numpy as np
import pandas as pd
import monday_s1_bounce_scanner as ms1


class TestMondayS1Scanner(unittest.TestCase):

    def setUp(self):
        # 240 business days of daily data ending Friday 2026-11-20
        dates = pd.date_range("2026-01-01", periods=240, freq="B")
        np.random.seed(101)
        base = 2500.0 + np.cumsum(np.random.randn(len(dates)) * 8)
        self.df_d = pd.DataFrame({
            "Open": base + np.random.uniform(-4, 4, len(dates)),
            "High": base + np.random.uniform(5, 15, len(dates)),
            "Low": base - np.random.uniform(5, 15, len(dates)),
            "Close": base
        }, index=dates)

        self.target_monday = pd.Timestamp("2026-11-23 09:15:00", tz="Asia/Kolkata")
        self.levels = ms1.get_daily_and_weekly_support_levels(self.df_d, self.target_monday)
        self.w_s1 = self.levels["Weekly_S1"]

    def test_level_engine_output(self):
        """Verifies derivation of all 9 multi-timeframe support levels."""
        expected_keys = [
            "Weekly_S1", "PWL", "PDL", "Weekly_Cam_L3", "Weekly_Cam_L4",
            "Monthly_PP", "Monthly_S1", "EMA_100", "EMA_200"
        ]
        for k in expected_keys:
            self.assertIn(k, self.levels, f"Missing support level key: {k}")
            self.assertIsInstance(self.levels[k], float, f"Level {k} should be float")
            self.assertFalse(np.isnan(self.levels[k]), f"Level {k} is NaN")

    def test_valid_bounce_green_candle(self):
        """Low tests S1, candle closes green above S1 -> Valid bounce."""
        df_1h = pd.DataFrame({
            "Open": [self.w_s1 * 1.001],
            "High": [self.w_s1 * 1.015],
            "Low": [self.w_s1 * 0.998],  # Pierces S1
            "Close": [self.w_s1 * 1.010]  # Green: Close > Open, Close > S1
        }, index=[self.target_monday])

        res = ms1.scan_monday_s1_from_data("TEST_GREEN", self.df_d, df_1h, ms1.CONFIG)
        self.assertIsNotNone(res)
        self.assertEqual(res["symbol"], "TEST_GREEN")
        self.assertEqual(res["entry_trigger_above"], round(self.w_s1 * 1.015, 2))
        self.assertEqual(res["stop_loss_below"], round(self.w_s1 * 0.998, 2))

    def test_valid_bounce_pinbar_red(self):
        """Low tests S1, candle closes red above S1 but lower wick >= body -> Valid hammer/absorption."""
        # Open: 2505, Close: 2502 (body = 3)
        # Low: 2495 (lower wick = 2502 - 2495 = 7 >= 3)
        s1 = 2500.0
        df_1h = pd.DataFrame({
            "Open": [2505.0],
            "High": [2508.0],
            "Low": [2495.0],
            "Close": [2502.0]
        }, index=[self.target_monday])

        mock_levels = self.levels.copy()
        mock_levels["Weekly_S1"] = s1

        with mock.patch("monday_s1_bounce_scanner.get_daily_and_weekly_support_levels", return_value=mock_levels):
            res = ms1.scan_monday_s1_from_data("TEST_HAMMER", self.df_d, df_1h, ms1.CONFIG)
            self.assertIsNotNone(res)
            self.assertIn("Lower Rejection Wick", res["pattern_tag"])

    def test_fail_close_below_s1(self):
        """Candle closes below S1 -> Not a bullish bounce."""
        df_1h = pd.DataFrame({
            "Open": [self.w_s1 * 1.001],
            "High": [self.w_s1 * 1.005],
            "Low": [self.w_s1 * 0.990],
            "Close": [self.w_s1 * 0.995]  # Closes below S1
        }, index=[self.target_monday])

        res = ms1.scan_monday_s1_from_data("TEST_FAIL_CLOSE", self.df_d, df_1h, ms1.CONFIG)
        self.assertIsNone(res)

    def test_fail_touch_tolerance(self):
        """Low does not reach within 0.2% of S1 -> Fails touch test."""
        df_1h = pd.DataFrame({
            "Open": [self.w_s1 * 1.010],
            "High": [self.w_s1 * 1.020],
            "Low": [self.w_s1 * 1.005],  # 0.5% above S1 (exceeds 0.2% tolerance)
            "Close": [self.w_s1 * 1.015]
        }, index=[self.target_monday])

        res = ms1.scan_monday_s1_from_data("TEST_FAIL_TOUCH", self.df_d, df_1h, ms1.CONFIG)
        self.assertIsNone(res)

    def test_fail_red_small_wick(self):
        """Red candle where lower wick < real body -> Fails bounce structure."""
        # Open: 2515, Close: 2503 (body = 12), Low: 2501 (lower wick = 2)
        s1 = 2502.0
        df_1h = pd.DataFrame({
            "Open": [2515.0],
            "High": [2516.0],
            "Low": [2501.0],
            "Close": [2503.0]
        }, index=[self.target_monday])

        mock_levels = self.levels.copy()
        mock_levels["Weekly_S1"] = s1

        with mock.patch("monday_s1_bounce_scanner.get_daily_and_weekly_support_levels", return_value=mock_levels):
            res = ms1.scan_monday_s1_from_data("TEST_FAIL_STRUCTURE", self.df_d, df_1h, ms1.CONFIG)
            self.assertIsNone(res)

    def test_support_confluence_clustering(self):
        """Checks that levels within 0.75% are clustered and sorted closest first."""
        mock_levels = {
            "Weekly_S1": 1000.0,
            "PWL": 995.0,        # 0.5% -> Match
            "PDL": 997.0,        # 0.3% -> Match (closer than PWL)
            "Weekly_Cam_L4": 985.0,  # 1.5% -> Excluded (> 0.75%)
            "EMA_100": 1002.0,   # 0.2% -> Match (closest)
            "EMA_200": 940.0     # 6.0% -> Excluded
        }
        confs = ms1.find_support_confluences(mock_levels, tol_pct=0.0075)
        self.assertEqual(len(confs), 3)
        # Should be ordered closest first: EMA_100 (0.2%), PDL (0.3%), PWL (0.5%)
        self.assertEqual(confs[0]["level_name"], "EMA_100")
        self.assertEqual(confs[1]["level_name"], "PDL")
        self.assertEqual(confs[2]["level_name"], "PWL")

    def test_schema_compliance(self):
        """Verifies output schema compliance."""
        df_1h = pd.DataFrame({
            "Open": [self.w_s1 * 1.001],
            "High": [self.w_s1 * 1.015],
            "Low": [self.w_s1 * 0.998],
            "Close": [self.w_s1 * 1.010]
        }, index=[self.target_monday])

        res = ms1.scan_monday_s1_from_data("SCHEMA_TEST", self.df_d, df_1h, ms1.CONFIG)
        required_fields = [
            "symbol", "monday_date", "weekly_s1", "1h_open", "1h_high", "1h_low", "1h_close",
            "entry_trigger_above", "stop_loss_below", "confluence_count", "confluences"
        ]
        for field in required_fields:
            self.assertIn(field, res, f"Output record missing required field: {field}")


if __name__ == "__main__":
    unittest.main()
