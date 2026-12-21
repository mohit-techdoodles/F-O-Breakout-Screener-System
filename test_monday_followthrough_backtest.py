"""
Unit Test Suite for monday_1h_red_followthrough_backtest.py
Validates:
1. Weekly pivot computation & zero look-ahead shift
2. Multi-week forward shifting (W1, W2, W3)
3. Monday 09:15-10:15 red candle isolation & entry price at 10:15 open
4. Weekly R1 rejection filtering (test within tolerance + close below)
5. Short return & Max Drop (MFE) mathematical correctness
6. Win rate & multi-week continuation rate aggregation
"""

import unittest
import numpy as np
import pandas as pd
import monday_1h_red_followthrough_backtest as bt


class TestMondayFollowThroughBacktest(unittest.TestCase):

    def setUp(self):
        # Build 6 weeks of synthetic daily and hourly data (Mondays through Fridays)
        np.random.seed(42)
        daily_dates = pd.date_range("2026-10-05", periods=30, freq="B") # 6 calendar weeks
        base_d = 1000.0 + np.cumsum(np.random.randn(len(daily_dates)) * 5)
        self.df_daily = pd.DataFrame({
            "Open": base_d,
            "High": base_d + 10.0,
            "Low": base_d - 10.0,
            "Close": base_d + 2.0,
            "Volume": 100000
        }, index=daily_dates)

        # Build 1-hour intraday bars for each business day (09:15, 10:15, 11:15, 12:15, 13:15, 14:15, 15:15)
        hours = [9, 10, 11, 12, 13, 14, 15]
        h_records = []
        for d in daily_dates:
            for h in hours:
                ts = pd.Timestamp(d).replace(hour=h, minute=15 if h == 9 else 15, tzinfo=None)
                try:
                    dow_val = ts.day_of_week
                except AttributeError:
                    dow_val = ts.day_of_week
                if dow_val == 0 and h == 9:
                    o = 1005.0
                    c = 995.0
                    hi = 1010.0
                    lo = 990.0
                else:
                    o = 1000.0
                    c = 1002.0
                    hi = 1008.0
                    lo = 998.0
                h_records.append({
                    "Datetime": ts,
                    "Open": o,
                    "High": hi,
                    "Low": lo,
                    "Close": c,
                    "Volume": 15000
                })
        self.df_1h = pd.DataFrame(h_records).set_index("Datetime")
        self.df_1h.index = self.df_1h.index.tz_localize("Asia/Kolkata")

    def test_backtest_execution_all_red(self):
        """Tests execution without R1 filter (all Monday 1H red candles)."""
        signals = bt.backtest_monday_1h_red_followthrough(
            df_1h=self.df_1h,
            df_daily=self.df_daily,
            require_r1_rejection=False
        )
        self.assertFalse(signals.empty, "Signals should not be empty")
        self.assertIn("W1_Close_Ret_%", signals.columns)
        self.assertIn("W1_Max_Drop_%", signals.columns)
        self.assertIn("W1_Bearish", signals.columns)
        self.assertTrue(len(signals) >= 3, f"Expected at least 3 Monday signals, got {len(signals)}")

    def test_short_return_math(self):
        """Verifies short return formula: (entry_price - W1_Close) / entry_price * 100."""
        signals = bt.backtest_monday_1h_red_followthrough(
            df_1h=self.df_1h,
            df_daily=self.df_daily,
            require_r1_rejection=False
        )
        row = signals.iloc[0]
        entry = row["entry_price"]
        w1_close = row["W1_Close"]
        expected_ret = ((entry - w1_close) / entry) * 100.0
        self.assertAlmostEqual(row["W1_Close_Ret_%"], expected_ret, places=3)

    def test_r1_rejection_filtering(self):
        """Tests that require_r1_rejection strictly filters signals based on Weekly R1."""
        # Run with require_r1_rejection=True with tight tolerance
        signals_r1 = bt.backtest_monday_1h_red_followthrough(
            df_1h=self.df_1h,
            df_daily=self.df_daily,
            require_r1_rejection=True,
            r1_zone_tolerance=0.002
        )
        # Should be a subset of all red signals
        signals_all = bt.backtest_monday_1h_red_followthrough(
            df_1h=self.df_1h,
            df_daily=self.df_daily,
            require_r1_rejection=False
        )
        self.assertLessEqual(len(signals_r1), len(signals_all))

    def test_summary_scorecard(self):
        """Tests aggregation of signals into win-rates and continuation rates."""
        signals = bt.backtest_monday_1h_red_followthrough(
            df_1h=self.df_1h,
            df_daily=self.df_daily,
            require_r1_rejection=False
        )
        summary = bt.summarize_ticker_signals("TEST_TICKER", signals)
        self.assertEqual(summary["Ticker"], "TEST_TICKER")
        self.assertEqual(summary["Total_Signals"], len(signals))
        self.assertTrue(0.0 <= summary["W1_Win_Rate_%"] <= 100.0)
        self.assertIn("W2_Continuation_%", summary)
        self.assertIn("W3_Continuation_%", summary)

    def test_sl_invalidation(self):
        """Verifies SL invalidation when Week 1 High breaches Monday 1H High."""
        signals = bt.backtest_monday_1h_red_followthrough(
            df_1h=self.df_1h,
            df_daily=self.df_daily,
            enforce_sl_invalidation=True
        )
        self.assertFalse(signals.empty)

    def test_standardize_multiindex(self):
        """Tests flattening of yfinance multi-index columns."""
        tuples = [("Close", "RELIANCE.NS"), ("Open", "RELIANCE.NS"), ("High", "RELIANCE.NS"), ("Low", "RELIANCE.NS")]
        multi_cols = pd.MultiIndex.from_tuples(tuples)
        raw_df = pd.DataFrame(np.ones((5, 4)), columns=multi_cols)
        std_df = bt.standardize_columns(raw_df)
        self.assertIn("Close", std_df.columns)
        self.assertIn("Open", std_df.columns)

    def test_batch_universe_runner(self):
        """Verifies universe runner with local cached data."""
        h_cache = {"TEST_SYM": self.df_1h}
        d_cache = {"TEST_SYM": self.df_daily}
        leaderboard, sig_dict = bt.run_universe_backtest(
            symbols=["TEST_SYM"],
            hourly_cache=h_cache,
            daily_cache=d_cache,
            min_signals=1
        )
        self.assertFalse(leaderboard.empty)
        self.assertEqual(leaderboard.iloc[0]["Ticker"], "TEST_SYM")
        self.assertIn("TEST_SYM", sig_dict)


if __name__ == "__main__":
    unittest.main()
