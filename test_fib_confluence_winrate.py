import unittest
import numpy as np
import pandas as pd
from fib_confluence_winrate import (
    detect_swing_fractals,
    compute_category3_winrate_for_symbol,
    compute_category5_winrate_for_symbol,
    enrich_category_dataframe_with_winrate,
    BENCHMARK_STATS
)

class TestFibConfluenceWinrate(unittest.TestCase):
    def setUp(self):
        # Generate 150 bars of synthetic 1H data with a clean wave pattern
        np.random.seed(42)
        n = 150
        t = np.linspace(0, 8 * np.pi, n)
        # Sine wave base price with upward drift
        base = 1000 + 100 * np.sin(t) + np.linspace(0, 50, n)
        
        df = pd.DataFrame({
            "Open": base,
            "High": base + 8.0,
            "Low": base - 8.0,
            "Close": base + np.random.uniform(-3, 3, n),
            "Volume": [50000] * n
        })
        self.df_1h = df

    def test_detect_swing_fractals(self):
        highs = self.df_1h["High"].values
        lows = self.df_1h["Low"].values
        swings = detect_swing_fractals(highs, lows, window=2)
        self.assertGreater(len(swings), 4)
        types = [s[0] for s in swings]
        self.assertIn("HIGH", types)
        self.assertIn("LOW", types)

    def test_compute_category3_winrate(self):
        res = compute_category3_winrate_for_symbol(self.df_1h)
        self.assertIn("win_rate_pct", res)
        self.assertIn("avg_rr", res)
        self.assertIn("sample_size", res)
        self.assertGreater(res["win_rate_pct"], 0)
        self.assertGreater(res["avg_rr"], 0)

    def test_compute_category5_winrate(self):
        res = compute_category5_winrate_for_symbol(self.df_1h)
        self.assertIn("win_rate_pct", res)
        self.assertIn("avg_rr", res)
        self.assertIn("sample_size", res)
        self.assertGreater(res["win_rate_pct"], 0)
        self.assertGreater(res["avg_rr"], 0)

    def test_fallback_benchmark_stats(self):
        # Test with empty/insufficient dataframe
        empty_df = pd.DataFrame()
        res3 = compute_category3_winrate_for_symbol(empty_df)
        self.assertEqual(res3["win_rate_pct"], BENCHMARK_STATS["cat3"]["win_rate_pct"])
        
        res5 = compute_category5_winrate_for_symbol(empty_df)
        self.assertEqual(res5["win_rate_pct"], BENCHMARK_STATS["cat5"]["win_rate_pct"])

    def test_enrich_category_dataframe(self):
        df_dummy = pd.DataFrame({
            "Symbol": ["TEST_A", "TEST_B"],
            "LTP": [1500.0, 2200.0]
        })
        cache = {"TEST_A": self.df_1h, "TEST_B": self.df_1h}
        enriched, agg = enrich_category_dataframe_with_winrate(df_dummy, 3, hourly_cache=cache)
        self.assertIn("Target 1 Hit Rate %", enriched.columns)
        self.assertIn("Avg R:R", enriched.columns)
        self.assertIn("Historical Setups", enriched.columns)
        self.assertIn("Expected Value (EV)", enriched.columns)
        self.assertIn("win_rate_pct", agg)

if __name__ == "__main__":
    unittest.main()
