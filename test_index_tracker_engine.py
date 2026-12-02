import unittest
import numpy as np
import pandas as pd

from index_tracker_engine import (
    INDEX_UNIVERSE_CONFIG,
    compute_rsi,
    compute_atr,
    synthesize_equal_weight_ohlc,
    evaluate_single_index,
    build_index_command_center_snapshot,
)


class TestIndexTrackerEngine(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range(start="2025-06-01", periods=280, freq="B")
        np.random.seed(11)
        n = len(dates)
        base = 22000.0 * np.cumprod(1 + np.random.uniform(-0.004, 0.005, n))
        self.df_d = pd.DataFrame(
            {
                "Open": base * 0.998,
                "High": base * 1.006,
                "Low": base * 0.994,
                "Close": base,
            },
            index=dates,
        )

    def test_universe_config_has_broad_and_sectors(self):
        broad = [k for k, v in INDEX_UNIVERSE_CONFIG.items() if v["is_broad"]]
        sectors = [k for k, v in INDEX_UNIVERSE_CONFIG.items() if v["is_sector"]]
        self.assertGreaterEqual(len(broad), 9)
        self.assertGreaterEqual(len(sectors), 14)
        self.assertIn("INDIA_VIX", INDEX_UNIVERSE_CONFIG)
        self.assertIn("NIFTY_MEDIA", INDEX_UNIVERSE_CONFIG)

    def test_rsi_and_atr_calculations(self):
        # Strictly rising prices -> RSI > 70
        up_closes = pd.Series(np.linspace(100.0, 200.0, 40))
        rsi_up = compute_rsi(up_closes, 14)
        self.assertGreater(rsi_up, 70.0)

        atr = compute_atr(self.df_d, 14)
        self.assertGreater(atr, 0.0)

    def test_synthesize_equal_weight_ohlc(self):
        idx = pd.date_range("2026-01-01", periods=30, freq="B")
        s1 = pd.DataFrame({"Open": np.linspace(100, 120, 30), "High": np.linspace(102, 122, 30), "Low": np.linspace(98, 118, 30), "Close": np.linspace(100, 120, 30)}, index=idx)
        s2 = pd.DataFrame({"Open": np.linspace(200, 200, 30), "High": np.linspace(204, 204, 30), "Low": np.linspace(196, 196, 30), "Close": np.linspace(200, 200, 30)}, index=idx)
        synth = synthesize_equal_weight_ohlc({"A": s1, "B": s2}, base_value=1000.0)
        self.assertEqual(len(synth), 30)
        self.assertAlmostEqual(synth["Close"].iloc[0], 1000.0, places=2)
        self.assertAlmostEqual(synth["Close"].iloc[-1], 1100.0, places=2)

    def test_evaluate_single_index_metrics_and_pivots(self):
        rec = evaluate_single_index("NIFTY_50", self.df_d)
        self.assertIsNotNone(rec)
        for col in [
            "LTP", "1D%", "1W%", "1M%", "3M%", "1Y%", "Dist_52W_High%",
            "EMA_20", "EMA_50", "EMA_100", "EMA_200", "RSI_14", "ATR%",
            "D_PP", "D_R1", "D_S1", "W_PP", "W_R1", "W_S1", "M_PP", "M_R1", "M_S1",
            "Fib_0500", "Fib_0618", "Fib_Ext_1272", "Fib_Ext_1618",
        ]:
            self.assertIn(col, rec)
            self.assertTrue(pd.notna(rec[col]), f"Expected non-NaN {col}")

    def test_snapshot_builder(self):
        ohlc_map = {
            "NIFTY_50": self.df_d,
            "NIFTY_BANK": self.df_d * 2.1,
            "NIFTY_IT": self.df_d * 1.4,
        }
        snap, _ = build_index_command_center_snapshot(ohlc_map=ohlc_map)
        self.assertEqual(len(snap), 3)
        self.assertIn("Index_Name", snap.columns)
        self.assertIn("Trend_Bias", snap.columns)


if __name__ == "__main__":
    unittest.main()
