import unittest
import numpy as np
import pandas as pd

from fib_confluence_winrate import (
    _fast_fractal_pivots,
    compute_category3_winrate_for_symbol,
    compute_category5_winrate_for_symbol,
    compute_live_targets_option1,
    enrich_category_dataframe_with_winrate,
    BENCHMARK_STATS,
)


class TestFibConfluenceWinrate(unittest.TestCase):
    def setUp(self):
        # Generate 240 hourly bars (~34 days) of synthetic 1H data with clean multi-day swings
        np.random.seed(42)
        n = 240
        idx = pd.date_range(start="2026-01-01 09:15:00", periods=n, freq="1h")
        t = np.linspace(0, 10 * np.pi, n)
        base = 1000.0 + 90.0 * np.sin(t) + np.linspace(0, 60, n)

        self.df_1h = pd.DataFrame(
            {
                "Open": base,
                "High": base + 9.0,
                "Low": base - 9.0,
                "Close": base + np.random.uniform(-3, 3, n),
                "Volume": [50000] * n,
            },
            index=idx,
        )

    def test_fast_fractal_pivots(self):
        sh, sl, st_type = _fast_fractal_pivots(
            self.df_1h["High"].values[:25],
            self.df_1h["Low"].values[:25],
        )
        self.assertGreater(sh, sl)
        self.assertIn(st_type, ["Bullish", "Bearish", "Neutral"])

    def test_compute_category3_and_cat5_winrates(self):
        # Pass naive index so unit test uses synthetic date-agnostic branch cleanly
        df_naive = self.df_1h.reset_index(drop=True)
        res3 = compute_category3_winrate_for_symbol(df_naive)
        res5 = compute_category5_winrate_for_symbol(df_naive)
        for res in (res3, res5):
            self.assertIn("t1_win_rate_pct", res)
            self.assertIn("t2_win_rate_pct", res)
            self.assertIn("avg_rr_t1", res)
            self.assertIn("avg_rr_t2", res)
            self.assertIn("sample_size", res)
            self.assertGreater(res["avg_rr_t2"], res["avg_rr_t1"])

    def test_fallback_benchmark_stats(self):
        empty_df = pd.DataFrame()
        res3 = compute_category3_winrate_for_symbol(empty_df)
        self.assertEqual(res3["t1_win_rate_pct"], BENCHMARK_STATS["cat3"]["t1_win_rate_pct"])

        res5 = compute_category5_winrate_for_symbol(empty_df)
        self.assertEqual(res5["t1_win_rate_pct"], BENCHMARK_STATS["cat5"]["t1_win_rate_pct"])

    def test_live_option1_targets(self):
        bull_row = pd.Series({
            "Swing_High_1H": 1100.0,
            "Swing_Low_1H": 1000.0,
            "Swing_Type_1H": "Bullish",
            "Is_Golden_Pivot_Bullish": True,
            "Is_Golden_Pivot_Bearish": False,
        })
        t1_b, t2_b = compute_live_targets_option1(bull_row, category_num=5)
        self.assertAlmostEqual(t1_b, 1127.2, places=2)
        self.assertAlmostEqual(t2_b, 1161.8, places=2)

        bear_row = pd.Series({
            "Swing_High_1H": 1100.0,
            "Swing_Low_1H": 1000.0,
            "Swing_Type_1H": "Bearish",
            "Is_Golden_Pivot_Bullish": False,
            "Is_Golden_Pivot_Bearish": True,
        })
        t1_s, t2_s = compute_live_targets_option1(bear_row, category_num=5)
        self.assertAlmostEqual(t1_s, 972.8, places=2)
        self.assertAlmostEqual(t2_s, 938.2, places=2)

    def test_enrich_category_dataframe_columns(self):
        df_dummy = pd.DataFrame(
            {
                "Symbol": ["TEST_A", "TEST_B"],
                "LTP": [1050.0, 2100.0],
                "Swing_High_1H": [1100.0, 2200.0],
                "Swing_Low_1H": [1000.0, 2000.0],
                "Swing_Type_1H": ["Bullish", "Bearish"],
            }
        )
        df_naive = self.df_1h.reset_index(drop=True)
        hist_cache = {
            "TEST_A": (df_naive, None),
            "TEST_B": (df_naive, None),
        }
        enriched, agg = enrich_category_dataframe_with_winrate(
            df_dummy,
            category_num=3,
            hist_data_cache=hist_cache,
        )
        for col in [
            "Target 1 Hit Rate %",
            "Target 2 Hit Rate %",
            "Avg R:R (T1 & T2)",
            "Historical Setups",
            "Target 1 (₹)",
            "Target 2 (₹)",
        ]:
            self.assertIn(col, enriched.columns)
        self.assertAlmostEqual(enriched.loc[0, "Target 1 (₹)"], 1127.2, places=2)
        self.assertAlmostEqual(enriched.loc[0, "Target 2 (₹)"], 1161.8, places=2)
        self.assertIn("t1_win_rate_pct", agg)
        self.assertIn("t2_win_rate_pct", agg)


if __name__ == "__main__":
    unittest.main()
