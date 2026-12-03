import unittest
import numpy as np
import pandas as pd

from index_fib_watchlist_engine import (
    INDEX_FIB_UNIVERSE,
    BROAD_INDEX_KEYS,
    SECTOR_INDEX_KEYS,
    get_index_fib_keys,
    synthesize_equal_weight_ohlcv,
    evaluate_index_universe_v2,
    enrich_index_category_dataframe,
)


def _make_synthetic_ohlcv(bars: int = 260, freq: str = "1D", start: str = "2025-01-01", base: float = 20000.0) -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=bars, freq=freq)
    t = np.arange(bars, dtype=float)
    closes = base + np.sin(t * 0.15) * 400.0 + t * 8.0
    opens = closes - 20.0
    highs = np.maximum(opens, closes) + 45.0
    lows = np.minimum(opens, closes) - 45.0
    vols = np.full(bars, 150000.0)
    return pd.DataFrame({
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": vols,
    }, index=idx)


class TestIndexFibWatchlistEngine(unittest.TestCase):
    def test_universe_excludes_vix_and_counts_match(self):
        self.assertNotIn("INDIA_VIX", INDEX_FIB_UNIVERSE)
        self.assertEqual(len(INDEX_FIB_UNIVERSE), 20)
        self.assertEqual(len(BROAD_INDEX_KEYS), 8)
        self.assertEqual(len(SECTOR_INDEX_KEYS), 14)

        self.assertEqual(len(get_index_fib_keys("All Indices (20)")), 20)
        self.assertEqual(len(get_index_fib_keys("Broad Market (8)")), 8)
        self.assertEqual(len(get_index_fib_keys("Sectoral Only (14)")), 14)

    def test_synthesize_equal_weight_ohlcv(self):
        p1 = _make_synthetic_ohlcv(bars=30, base=500.0)
        p2 = _make_synthetic_ohlcv(bars=30, base=1200.0)
        ew = synthesize_equal_weight_ohlcv({"SUNTV": p1, "PVRINOX": p2}, base_value=1000.0)
        self.assertFalse(ew.empty)
        self.assertEqual(list(ew.columns), ["Open", "High", "Low", "Close", "Volume"])
        self.assertAlmostEqual(float(ew["Close"].iloc[0]), 1000.0, places=4)
        self.assertTrue((ew["High"] >= np.maximum(ew["Open"], ew["Close"])).all())
        self.assertTrue((ew["Low"] <= np.minimum(ew["Open"], ew["Close"])).all())
        self.assertTrue((ew["Volume"] > 0).all())

    def test_evaluate_index_universe_and_enrichment(self):
        keys = ["NIFTY_50", "NIFTY_BANK"]
        intra_map = {
            "NIFTY_50": _make_synthetic_ohlcv(bars=150, freq="60min", start="2026-11-20", base=24000.0),
            "NIFTY_BANK": _make_synthetic_ohlcv(bars=150, freq="60min", start="2026-11-20", base=52000.0),
        }
        daily_map = {
            "NIFTY_50": _make_synthetic_ohlcv(bars=250, freq="1D", start="2025-06-01", base=23000.0),
            "NIFTY_BANK": _make_synthetic_ohlcv(bars=250, freq="1D", start="2025-06-01", base=50000.0),
        }
        bench_df = _make_synthetic_ohlcv(bars=250, freq="1D", start="2025-06-01", base=21000.0)

        df_eval, meta = evaluate_index_universe_v2(
            index_keys=keys,
            timeframe="1h",
            intra_map=intra_map,
            daily_map=daily_map,
            df_benchmark=bench_df,
        )
        self.assertEqual(len(df_eval), 2)
        self.assertEqual(meta["total_scanned"], 2)
        self.assertIn("Category_Group", df_eval.columns)
        self.assertIn("Index_Role", df_eval.columns)
        self.assertNotIn("Fut_Close", df_eval.columns)
        self.assertNotIn("PCR", df_eval.columns)

        hist_2y = {
            "NIFTY_50": (
                _make_synthetic_ohlcv(bars=500, freq="60min", start="2025-01-01", base=23000.0),
                _make_synthetic_ohlcv(bars=300, freq="1D", start="2024-06-01", base=22000.0),
            ),
            "NIFTY_BANK": (
                _make_synthetic_ohlcv(bars=500, freq="60min", start="2025-01-01", base=50000.0),
                _make_synthetic_ohlcv(bars=300, freq="1D", start="2024-06-01", base=48000.0),
            ),
        }

        enriched_c11, stats_c11 = enrich_index_category_dataframe(
            df_eval, category_num=11, hist_2y_cache=hist_2y, benchmark_daily=bench_df
        )
        self.assertIn("Target 1", enriched_c11.columns)
        self.assertIn("Target 2", enriched_c11.columns)
        self.assertNotIn("Target 1 (₹)", enriched_c11.columns)
        self.assertNotIn("Target 2 (₹)", enriched_c11.columns)
        self.assertIn("Daily RVOL Proxy", stats_c11["lookback_label"])
        self.assertEqual(list(enriched_c11["Symbol"]), ["Nifty 50", "Bank Nifty"])


if __name__ == "__main__":
    unittest.main()
