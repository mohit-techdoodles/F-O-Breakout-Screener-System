import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fo_stocks import VERIFIED_FO_STOCKS
from sector_rotation_engine import (
    RotationConfig,
    STOCK_SECTOR_MAP,
    build_media_equal_weight_proxy,
    compute_sector_rotation,
    compute_sector_breadth,
    merge_rotation_and_breadth,
    annotate_stocks_with_sector_rotation,
    apply_sector_gatekeeper,
    save_rotation_parquet,
    load_rotation_parquet,
)


class TestSectorRotationEngine(unittest.TestCase):
    def setUp(self):
        np.random.seed(7)
        self.dates = pd.date_range(start="2026-01-01", periods=90, freq="B")
        n = len(self.dates)
        # Benchmark gently trending sideways/up
        self.bench = pd.Series(
            24000.0 * np.cumprod(1 + np.full(n, 0.0005)),
            index=self.dates,
            name="BENCH",
        )
        # Construct 4 sectors with clear relative trends/velocities
        self.sector_closes = pd.DataFrame(
            {
                "NIFTY_IT": 35000.0 * np.cumprod(1 + np.linspace(-0.001, 0.004, n)),      # Turning up strongly
                "NIFTY_BANK": 50000.0 * np.cumprod(1 + np.full(n, 0.0025)),               # Steadily leading
                "NIFTY_AUTO": 22000.0 * np.cumprod(1 + np.linspace(0.003, -0.002, n)),    # Slowing down
                "NIFTY_METAL": 9000.0 * np.cumprod(1 + np.full(n, -0.002)),               # Lagging
            },
            index=self.dates,
        )

    def test_all_fo_stocks_mapped(self):
        missing = [s for s in VERIFIED_FO_STOCKS if s not in STOCK_SECTOR_MAP]
        self.assertEqual(missing, [])
        self.assertEqual(STOCK_SECTOR_MAP["SUNTV"], "NIFTY_MEDIA")
        self.assertEqual(STOCK_SECTOR_MAP["PVRINOX"], "NIFTY_MEDIA")
        self.assertNotIn("BALRAMCHIN", VERIFIED_FO_STOCKS)
        self.assertNotIn("INOXWIND", VERIFIED_FO_STOCKS)
        for new_sym in ("CUPID", "GROWW", "HBLENGINE", "LENSKART", "LLOYDSME", "TDPOWERSYS", "WOCKPHARMA"):
            self.assertIn(new_sym, VERIFIED_FO_STOCKS)
            self.assertIn(new_sym, STOCK_SECTOR_MAP)
        from fo_stocks import parse_nse_fo_equities_csv
        sample_csv = (
            "UNDERLYING,SYMBOL,DEC-26\n"
            "NIFTY 50,NIFTY,65\n"
            "NIFTY FPI 150,NIFTYFPI,1100\n"
            "Derivatives on Individual Securities,Symbol,DEC-26\n"
            "RELIANCE INDUSTRIES LTD,RELIANCE,250\n"
            "TATA CONSULTANCY SERV LT,TCS,175\n"
        )
        self.assertEqual(parse_nse_fo_equities_csv(sample_csv), ["RELIANCE", "TCS"])

    def test_media_equal_weight_proxy(self):
        idx = pd.date_range("2026-01-01", periods=30, freq="B")
        s1 = pd.Series(np.linspace(100.0, 120.0, 30), index=idx)  # +20%
        s2 = pd.Series(np.linspace(200.0, 200.0, 30), index=idx)  # 0%
        proxy = build_media_equal_weight_proxy({"SUNTV": s1, "PVRINOX": s2})
        self.assertAlmostEqual(proxy.iloc[0], 100.0, places=4)
        # Equal weight average of 1.20 and 1.00 = 1.10 -> 110.0
        self.assertAlmostEqual(proxy.iloc[-1], 110.0, places=4)

    def test_compute_sector_rotation_outputs(self):
        summary_df, history_dict = compute_sector_rotation(
            self.sector_closes,
            self.bench,
            window=14,
            smooth=5,
            rank_lookback=10,
        )
        self.assertEqual(len(summary_df), 4)
        for col in [
            "Sector_Key", "RS_Ratio", "RS_Momentum",
            "Momentum_Rank", "Prior_Rank", "Rank_Delta", "Quadrant"
        ]:
            self.assertIn(col, summary_df.columns)
        self.assertGreaterEqual(len(history_dict["ratio"]), 5)
        self.assertGreaterEqual(len(history_dict["momentum"]), 5)
        self.assertIn(summary_df.iloc[0]["Quadrant"], ["Leading", "Improving", "Weakening", "Lagging"])

    def test_compute_sector_breadth(self):
        idx = pd.date_range("2026-01-01", periods=40, freq="B")
        # In NIFTY_MEDIA (SUNTV, PVRINOX): make SUNTV above EMA20 and PVRINOX below EMA20 -> 50%
        suntv = pd.Series(np.linspace(500.0, 650.0, 40), index=idx)
        pvrinox = pd.Series(np.linspace(1500.0, 1100.0, 40), index=idx)
        breadth_df = compute_sector_breadth(
            {"SUNTV": suntv, "PVRINOX": pvrinox},
            stock_sector_map={"SUNTV": "NIFTY_MEDIA", "PVRINOX": "NIFTY_MEDIA"},
            ema_period=20,
        )
        self.assertEqual(len(breadth_df), 1)
        self.assertEqual(breadth_df.iloc[0]["Above_EMA20"], 1)
        self.assertEqual(breadth_df.iloc[0]["Valid_Constituents"], 2)
        self.assertAlmostEqual(breadth_df.iloc[0]["Breadth_%"], 50.0, places=1)

    def test_gatekeeper_filtering(self):
        rot_df = pd.DataFrame([
            {"Sector_Key": "NIFTY_IT", "Sector_Name": "Nifty IT", "Quadrant": "Improving", "RS_Ratio": 98.0, "RS_Momentum": 103.0, "Rank_Delta": 4},
            {"Sector_Key": "NIFTY_METAL", "Sector_Name": "Nifty Metal", "Quadrant": "Lagging", "RS_Ratio": 94.0, "RS_Momentum": 96.0, "Rank_Delta": -4},
        ])
        breadth_df = pd.DataFrame([
            {"Sector_Key": "NIFTY_IT", "Above_EMA20": 10, "Valid_Constituents": 13, "Breadth_%": 76.9, "Bullish_Breadth_Confirmed": True, "Bearish_Breadth_Confirmed": False, "Breadth_Status": "Bull"},
            {"Sector_Key": "NIFTY_METAL", "Above_EMA20": 2, "Valid_Constituents": 9, "Breadth_%": 22.2, "Bullish_Breadth_Confirmed": False, "Bearish_Breadth_Confirmed": True, "Breadth_Status": "Bear"},
        ])
        merged = merge_rotation_and_breadth(rot_df, breadth_df)
        stocks = pd.DataFrame({"Symbol": ["INFY", "TATASTEEL"], "LTP": [1600.0, 140.0]})
        annotated = annotate_stocks_with_sector_rotation(stocks, merged)

        bull_filtered = apply_sector_gatekeeper(annotated, "Bullish Gatekeeper (Improving/Leading + Breadth > 60%)")
        self.assertEqual(bull_filtered["Symbol"].tolist(), ["INFY"])

        bear_filtered = apply_sector_gatekeeper(annotated, "Bearish Gatekeeper (Weakening/Lagging + Breadth < 40%)")
        self.assertEqual(bear_filtered["Symbol"].tolist(), ["TATASTEEL"])

    def test_parquet_roundtrip(self):
        cfg = RotationConfig()
        summary = pd.DataFrame([{
            "Sector_Key": "NIFTY_IT",
            "Sector_Name": "Nifty IT",
            "RS_Ratio": 101.2,
            "RS_Momentum": 103.4,
            "Quadrant": "Leading",
            "Breadth_%": 75.0,
        }])
        with tempfile.TemporaryDirectory() as tmpdir:
            p_path = Path(tmpdir) / "sector_rotation_daily.parquet"
            save_rotation_parquet(summary, cfg.benchmark_ticker, cfg, cache_path=p_path)
            loaded = load_rotation_parquet(cfg.benchmark_ticker, cfg, cache_path=p_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded.iloc[0]["Sector_Key"], "NIFTY_IT")


if __name__ == "__main__":
    unittest.main()
