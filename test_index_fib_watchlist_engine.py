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
    compute_sector_top3_heavyweights,
    enrich_top3_heavyweights_with_fib_and_winrate,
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

    def test_sector_top3_ranking_and_fib_enrichment(self):
        cmap = {
            "NIFTY_BANK": ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK"],
            "NIFTY_IT": ["INFY", "TCS", "HCLTECH", "WIPRO"],
        }
        mcap_map = {
            "HDFCBANK": {"float_mcap": 500.0, "weight_basis": "Free-Float MCap"},
            "ICICIBANK": {"float_mcap": 300.0, "weight_basis": "Free-Float MCap"},
            "SBIN": {"float_mcap": 150.0, "weight_basis": "Free-Float MCap"},
            "AXISBANK": {"float_mcap": 50.0, "weight_basis": "Free-Float MCap"},
            "INFY": {"float_mcap": 400.0, "weight_basis": "Free-Float MCap"},
            "TCS": {"float_mcap": 350.0, "weight_basis": "Free-Float MCap"},
            "HCLTECH": {"float_mcap": 200.0, "weight_basis": "Free-Float MCap"},
            "WIPRO": {"float_mcap": 50.0, "weight_basis": "Free-Float MCap"},
        }
        top3 = compute_sector_top3_heavyweights(cmap, mcap_map, top_n=3)
        self.assertEqual(len(top3), 6)
        bank_rows = top3[top3["Sector_Key"] == "NIFTY_BANK"]
        self.assertEqual(list(bank_rows["Symbol"]), ["HDFCBANK", "ICICIBANK", "SBIN"])
        self.assertAlmostEqual(float(bank_rows.iloc[0]["Est_Weight%"]), 50.0, places=2)

        raw_v2_mock = pd.DataFrame([
            {
                "Symbol": "HDFCBANK", "LTP": 1750.0, "Chg%": 1.25,
                "Swing_High_1H": 1760.0, "Swing_Low_1H": 1690.0, "Swing_Type_1H": "Bullish",
                "Fib_0618_1H": 1716.7, "Vol_Fib_Confluence_Flag": True,
            },
            {
                "Symbol": "INFY", "LTP": 1820.0, "Chg%": -0.4,
                "Swing_High_1H": 1850.0, "Swing_Low_1H": 1780.0, "Swing_Type_1H": "Bullish",
                "Fib_0618_1H": 1806.7, "Is_RS_Outperforming": True,
            },
        ])
        hist_cache = {
            sym: (
                _make_synthetic_ohlcv(bars=120, freq="60min", start="2026-01-01", base=1700.0),
                _make_synthetic_ohlcv(bars=150, freq="1D", start="2025-06-01", base=1650.0),
            )
            for sym in top3["Symbol"].unique()
        }
        bench_df = _make_synthetic_ohlcv(bars=150, freq="1D", start="2025-06-01", base=21000.0)
        enriched = enrich_top3_heavyweights_with_fib_and_winrate(
            top3,
            df_benchmark=bench_df,
            raw_v2_df=raw_v2_mock,
            hist_2y_cache=hist_cache,
        )
        self.assertEqual(len(enriched), 6)
        for col in [
            "LTP", "Chg%", "Fib_Status", "Target 1 Hit Rate %",
            "Target 2 Hit Rate %", "Avg R:R (T1 & T2)", "Historical Setups",
            "Target 1 (₹)", "Target 2 (₹)"
        ]:
            self.assertIn(col, enriched.columns)
        hdfc = enriched[enriched["Symbol"] == "HDFCBANK"].iloc[0]
        self.assertIn("POC + Golden Pocket", hdfc["Fib_Status"])
        self.assertGreater(float(hdfc["Target 1 (₹)"]), 1750.0)


if __name__ == "__main__":
    unittest.main()
