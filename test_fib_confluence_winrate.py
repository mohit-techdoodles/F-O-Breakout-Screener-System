import unittest
import numpy as np
import pandas as pd

from fib_confluence_winrate import (
    _fast_fractal_pivots,
    compute_category_winrate_dispatch,
    compute_category3_winrate_for_symbol,
    compute_category5_winrate_for_symbol,
    compute_live_targets_option1,
    enrich_category_dataframe_with_winrate,
    precompute_prior_day_maps_for_cache,
    BENCHMARK_STATS,
)


class TestFibConfluenceWinrate(unittest.TestCase):
    def setUp(self):
        # Generate 240 hourly bars with date index (~34 calendar days -> ~22 trading days)
        np.random.seed(42)
        n_h = 280
        idx_h = pd.date_range(start="2026-01-01 09:15:00", periods=n_h, freq="1h")
        t_h = np.linspace(0, 12 * np.pi, n_h)
        base_h = 1000.0 + 90.0 * np.sin(t_h) + np.linspace(0, 60, n_h)
        self.df_1h = pd.DataFrame(
            {
                "Open": base_h,
                "High": base_h + 10.0,
                "Low": base_h - 10.0,
                "Close": base_h + np.random.uniform(-3, 3, n_h),
                "Volume": np.random.randint(30000, 120000, n_h),
            },
            index=idx_h,
        )

        # Generate 300 daily business bars (~1.2y synthetic wave for Cat 8-13 tests)
        n_d = 300
        idx_d = pd.date_range(start="2025-06-01", periods=n_d, freq="B")
        t_d = np.linspace(0, 10 * np.pi, n_d)
        base_d = 1000.0 + 120.0 * np.sin(t_d) + np.linspace(0, 100, n_d)
        self.df_d = pd.DataFrame(
            {
                "Open": base_d,
                "High": base_d + 15.0,
                "Low": base_d - 15.0,
                "Close": base_d + np.random.uniform(-5, 5, n_d),
                "Volume": np.random.randint(100000, 500000, n_d),
            },
            index=idx_d,
        )
        self.bench_d = pd.DataFrame(
            {"Close": np.full(n_d, 24000.0)},
            index=idx_d,
        )

    def test_fast_fractal_pivots(self):
        sh, sl, st_type = _fast_fractal_pivots(
            self.df_1h["High"].values[:25],
            self.df_1h["Low"].values[:25],
        )
        self.assertGreater(sh, sl)
        self.assertIn(st_type, ["Bullish", "Bearish", "Neutral"])

    def test_dispatch_all_13_categories(self):
        df_1h_naive = self.df_1h.reset_index(drop=True)
        for cat_num in range(1, 14):
            res = compute_category_winrate_dispatch(
                category_num=cat_num,
                df_1h=df_1h_naive,
                df_d=self.df_d,
                benchmark_daily=self.bench_d,
            )
            for key in (
                "t1_win_rate_pct",
                "t2_win_rate_pct",
                "avg_rr_t1",
                "avg_rr_t2",
                "sample_size",
                "lookback_label",
            ):
                self.assertIn(key, res, f"Missing {key} in category {cat_num}")
            self.assertGreaterEqual(res["avg_rr_t2"], res["avg_rr_t1"])

    def test_cat11_proxy_label(self):
        res11 = compute_category_winrate_dispatch(11, None, df_d=self.df_d)
        self.assertIn("Proxy", res11["lookback_label"])

    def test_fallback_benchmark_stats(self):
        empty_df = pd.DataFrame()
        res3 = compute_category3_winrate_for_symbol(empty_df)
        self.assertEqual(res3["t1_win_rate_pct"], BENCHMARK_STATS["cat3"]["t1_win_rate_pct"])

        res5 = compute_category5_winrate_for_symbol(empty_df)
        self.assertEqual(res5["t1_win_rate_pct"], BENCHMARK_STATS["cat5"]["t1_win_rate_pct"])

    def test_live_option1_targets_and_parity(self):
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

        # Cat 2 & Cat 9 reuse existing exact targets cleanly
        cat2_row = pd.Series({"Ext_Target_1": 1250.5, "Ext_Target_2": 1310.75})
        self.assertEqual(compute_live_targets_option1(cat2_row, category_num=2), (1250.5, 1310.75))

        cat9_row = pd.Series({"Weekly_Fib_Target_1": 980.25, "Weekly_Fib_Target_2": 945.10})
        self.assertEqual(compute_live_targets_option1(cat9_row, category_num=9), (980.25, 945.10))

        # Cat 1 (Option 1 Cluster Hold/Break Rule — Nifty Metal case):
        # Even when 1H swing is Bearish, LTP >= Cluster_Level_Price projects Bullish upside T1/T2
        cat1_above = pd.Series({
            "LTP": 11662.65,
            "Chg%": -0.68,
            "Swing_High_1H": 12038.75,
            "Swing_Low_1H": 11560.75,
            "Swing_Type_1H": "Bearish",
            "Cluster_Level_Price": 11657.66,
        })
        c1_t1, c1_t2 = compute_live_targets_option1(cat1_above, category_num=1)
        self.assertGreater(c1_t1, 11662.65)
        self.assertGreater(c1_t2, c1_t1)

        # LTP < Cluster_Level_Price -> Bearish downside T1/T2 even if Swing_Type_1H is Bullish
        cat1_below = pd.Series({
            "LTP": 11650.0,
            "Chg%": 0.50,
            "Swing_High_1H": 12038.75,
            "Swing_Low_1H": 11560.75,
            "Swing_Type_1H": "Bullish",
            "Cluster_Level_Price": 11657.66,
        })
        b1_t1, b1_t2 = compute_live_targets_option1(cat1_below, category_num=1)
        self.assertLess(b1_t1, 11650.0)
        self.assertLess(b1_t2, b1_t1)

    def test_precompute_and_enrich_all_categories(self):
        hist_cache = {
            "TEST_A": (self.df_1h, self.df_d),
            "TEST_B": (self.df_1h, self.df_d),
        }
        maps = precompute_prior_day_maps_for_cache(hist_cache)
        self.assertIn("TEST_A", maps)

        df_dummy = pd.DataFrame(
            {
                "Symbol": ["TEST_A", "TEST_B"],
                "LTP": [1050.0, 2100.0],
                "Chg%": [1.5, -1.2],
                "Swing_High_1H": [1100.0, 2200.0],
                "Swing_Low_1H": [1000.0, 2000.0],
                "Swing_Type_1H": ["Bullish", "Bearish"],
                "Cluster_Level_Price": [1040.0, 2120.0],
                "Ext_Target_1": [1127.2, 1945.6],
                "Ext_Target_2": [1161.8, 1876.4],
                "Weekly_Fib_Target_1": [1140.0, 1920.0],
                "Weekly_Fib_Target_2": [1180.0, 1860.0],
            }
        )

        for cat_num in range(1, 14):
            enriched, agg = enrich_category_dataframe_with_winrate(
                df_dummy,
                category_num=cat_num,
                hist_data_cache=hist_cache,
                benchmark_daily=self.bench_d,
                precomputed_maps=maps,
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
            self.assertIn("t1_win_rate_pct", agg)
            self.assertIn("t2_win_rate_pct", agg)

    def test_directional_and_forward_fib_target_guards(self):
        from fibonacci_screener_v2 import calculate_extension_breakouts, calculate_weekly_cpr_fib_expansion
        from fibonacci_engine import calculate_fibonacci_levels

        # 1. Bullish breakout above swing_high that already surpassed swing_low + 1.272 * r
        _, ext_t1, ext_t2, _, _ = calculate_extension_breakouts(
            swing_high=1050.0,
            swing_low=1000.0,
            ltp=1083.0,  # > 1000 + 1.272*50 = 1063.60
            curr_vol=2000.0,
            avg_vol=1000.0,
            swing_type="Bullish",
            chg_pct=2.1,
        )
        self.assertGreater(ext_t1, 1083.0)
        self.assertGreater(ext_t2, ext_t1)

        # 2. Inside range with Bearish pivot order but LTP >= midpoint & chg_pct > 0 -> Bullish forward target
        _, mid_t1, mid_t2, _, mid_tag = calculate_extension_breakouts(
            swing_high=1100.0,
            swing_low=1020.0,
            ltp=1083.0,
            curr_vol=1000.0,
            avg_vol=1500.0,
            swing_type="Bearish",
            chg_pct=1.4,
        )
        self.assertEqual(mid_tag, "Bullish Target")
        self.assertGreater(mid_t1, 1083.0)
        self.assertGreater(mid_t2, mid_t1)

        # 3. Cat 4 Bearish Wick Rejection must yield bearish target even if Swing_Type_1H is Bullish
        cat4_bear = pd.Series({
            "LTP": 1000.0,
            "Chg%": -1.2,
            "Swing_High_1H": 1040.0,
            "Swing_Low_1H": 980.0,
            "Swing_Type_1H": "Bullish",
            "Rejection_Tag": "Bearish Wick Rejection at 0.618",
        })
        c4_t1, c4_t2 = compute_live_targets_option1(cat4_bear, category_num=4)
        self.assertLess(c4_t1, 1000.0)
        self.assertLess(c4_t2, c4_t1)

        # 4. fibonacci_engine.calculate_fibonacci_levels keeps target_1 above LTP on upside breakout
        idx_15m = pd.date_range("2026-12-01 09:15", periods=80, freq="1h")
        closes = np.concatenate([
            np.linspace(1100, 1020, 40),
            np.linspace(1025, 1130, 40),
        ])
        df_1h = pd.DataFrame({
            "Open": closes - 2.0,
            "High": closes + 4.0,
            "Low": closes - 4.0,
            "Close": closes,
            "Volume": np.full(80, 10000),
        }, index=idx_15m)
        fib_res = calculate_fibonacci_levels(df_1h, ltp=1150.0, timeframe_mode="1-Hour (Macro)")
        self.assertGreater(fib_res["target_1"], 1150.0)
        self.assertGreater(fib_res["target_2"], fib_res["target_1"])

        # 5. Cat 12 (14-Day RS Leaders) & Cat 13 (Coiled Spring): Stage 2 Bullish BAJFINANCE with Chg%=-0.19%
        #    must still project upside Target 1 & Target 2 above LTP (never downside 1024/999)
        dates_d = pd.bdate_range("2026-11-01", periods=30)
        df_b = pd.DataFrame({
            "Open": np.linspace(1040.0, 1104.0, 30),
            "High": np.linspace(1050.0, 1112.0, 30),
            "Low": np.linspace(1030.0, 1095.0, 30),
            "Close": np.linspace(1042.0, 1102.0, 30),
            "Volume": np.full(30, 1000000),
        }, index=dates_d)
        baj_row_12 = pd.Series({
            "LTP": 1102.0,
            "Chg%": -0.19,
            "Aligned_Regime": "Stage 2",
            "RS_Alpha%": 4.2,
            "Swing_High_1H": 1112.0,
            "Swing_Low_1H": 1070.0,
            "Swing_Type_1H": "Bearish",
        })
        b12_t1, b12_t2 = compute_live_targets_option1(baj_row_12, category_num=12, df_d=df_b)
        self.assertGreater(b12_t1, 1102.0)
        self.assertGreater(b12_t2, b12_t1)

        b13_t1, b13_t2 = compute_live_targets_option1(baj_row_12, category_num=13, df_d=df_b)
        self.assertGreater(b13_t1, 1102.0)
        self.assertGreater(b13_t2, b13_t1)

        # 6. Cat 9 (Weekly CPR Squeeze): Stage 2 stock with compressed 0.2% Weekly_Fib_Target_1 or below-LTP T1
        #    upgrades to meaningful upside Target 1 >= 1.5% above LTP
        baj_row_9 = pd.Series({
            "LTP": 1102.0,
            "Chg%": -0.19,
            "Aligned_Regime": "Stage 2",
            "Weekly_Fib_Exp_Bull": True,
            "Weekly_Fib_Exp_Bear": False,
            "Weekly_Fib_Target_1": 1104.28,  # compressed +0.21% CPR squeeze
            "Weekly_Fib_Target_2": 1119.26,
        })
        b9_t1, b9_t2 = compute_live_targets_option1(baj_row_9, category_num=9, df_d=df_b)
        self.assertGreaterEqual(b9_t1, 1102.0 * 1.015 - 0.02)
        self.assertGreater(b9_t2, b9_t1)

        icici_row_9 = pd.Series({
            "LTP": 1627.40,
            "Chg%": 0.22,
            "Aligned_Regime": "Stage 2",
            "Weekly_Fib_Exp_Bull": False,
            "Weekly_Fib_Exp_Bear": False,
            "Weekly_Fib_Target_1": 1598.70,  # inverted below LTP on Stage 2 positive day
            "Weekly_Fib_Target_2": 1586.10,
        })
        i9_t1, i9_t2 = compute_live_targets_option1(icici_row_9, category_num=9, df_d=None)
        self.assertGreater(i9_t1, 1627.40)
        self.assertGreater(i9_t2, i9_t1)


if __name__ == "__main__":
    unittest.main()
