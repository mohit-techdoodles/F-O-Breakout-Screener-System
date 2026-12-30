"""Unit tests for Stage 0 Dual 30-Week SMA Primary Gatekeeper & anti-lookahead rules."""

import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import numpy as np
import pandas as pd

import dual_30w_sma_gatekeeper_engine as d30w
import screener_v2_engine as sv2
import stage3_52w_high_50ema_short_engine as s3


def _make_weekly_daily_frame(
    num_days: int = 260,
    start_px: float = 100.0,
    end_px: float = 160.0,
    spike_last: Optional[float] = None,
) -> pd.DataFrame:
    dates = pd.bdate_range("2025-11-01", periods=num_days)
    closes = np.linspace(start_px, end_px, num_days)
    if spike_last is not None:
        closes[-1] = spike_last
    return pd.DataFrame(
        {
            "Open": closes * 0.995,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(num_days, 2000.0),
        },
        index=dates,
    )


def _make_intraday_frame(ref_date: pd.Timestamp, ltp: float) -> pd.DataFrame:
    prev_day = ref_date - pd.tseries.offsets.BDay(1)
    rows = []
    for d, px in ((prev_day, ltp * 0.98), (ref_date, ltp)):
        for idx_bar in range(6):
            ts = d + pd.Timedelta(hours=9, minutes=15 + idx_bar * 15)
            rows.append({
                "Datetime": ts,
                "Open": px * 0.998,
                "High": px * 1.005,
                "Low": px * 0.995,
                "Close": px,
                "Volume": 10000.0,
            })
    return pd.DataFrame(rows).set_index("Datetime")


class Dual30WSmaGatekeeperTests(unittest.TestCase):
    def test_true_friday_resampling_and_slope_and_extended_flag(self):
        # 240 business days (~48 weeks) trending up strongly so latest close > +20% above 30W SMA
        df_bull = _make_weekly_daily_frame(num_days=240, start_px=100.0, end_px=250.0)
        res = d30w.evaluate_30w_ma_gatekeeper(df_bull, ma_weeks=30, require_slope=True, overextended_pct=20.0)
        self.assertEqual(res["regime"], "BULL")
        self.assertEqual(res["aligned_regime"], "Stage 2")
        self.assertEqual(res["slope"], "RISING")
        self.assertGreater(res["stock_30w_dist_pct"], 20.0)
        self.assertTrue(res["is_extended"])
        self.assertEqual(res["extended_flag"], "⚠️ EXTENDED")

        # Rising close above falling 30W SMA -> slope guard classifies NEUTRAL
        dates = pd.bdate_range("2025-11-01", periods=240)
        # Drop from 200 to 100 then bounce slightly above declining 30W average
        closes = np.concatenate([np.linspace(220.0, 110.0, 225), np.linspace(112.0, 145.0, 15)])
        df_flat = pd.DataFrame({"Close": closes}, index=dates)
        res_no_slope = d30w.evaluate_30w_ma_gatekeeper(df_flat, require_slope=False)
        res_with_slope = d30w.evaluate_30w_ma_gatekeeper(df_flat, require_slope=True)
        self.assertEqual(res_no_slope["regime"], "BULL")
        self.assertEqual(res_with_slope["slope"], "FALLING")
        self.assertEqual(res_with_slope["regime"], "NEUTRAL")

    def test_zero_lookahead_backtest_weekly_shift(self):
        # Build Mon-Fri sequence across 35 weeks where final week's Friday surges so unshifted SMA jumps,
        # while Monday-Thursday of that week MUST only see the prior Friday's shifted SMA!
        dates = pd.bdate_range("2026-01-05", periods=185)  # starts on Monday
        closes = np.full(185, 100.0)
        closes[-1] = 300.0  # Huge spike on final bar
        df = pd.DataFrame({"Close": closes}, index=dates)

        aligned = d30w.compute_30w_regime_series_for_backtest(df, ma_weeks=30)
        # Last 5 bars before Friday must still see lagged SMA (~100.0), untouched by final Friday's 300 spike!
        self.assertAlmostEqual(float(aligned["sma_30w_lagged"].iloc[-2]), 100.0, places=2)
        self.assertAlmostEqual(float(aligned["sma_30w_lagged"].iloc[-1]), 100.0, places=2)

    def test_sector_gates_rotation_matrix_and_parquet_cache(self):
        dates = pd.bdate_range("2025-11-01", periods=240)
        sector_closes = pd.DataFrame(
            {
                "NIFTY_IT": np.linspace(1000.0, 1400.0, 240),     # BULL, RISING
                "NIFTY_METAL": np.linspace(1400.0, 900.0, 240),   # BEAR, FALLING
            },
            index=dates,
        )
        gates = d30w.evaluate_sector_30w_gates(sector_closes, ma_weeks=30, require_slope=True)
        self.assertEqual(gates["NIFTY_IT"]["regime"], "BULL")
        self.assertEqual(gates["NIFTY_IT"]["slope"], "RISING")
        self.assertTrue(gates["NIFTY_IT"]["status_label"].startswith("Above ("))
        self.assertEqual(gates["NIFTY_METAL"]["regime"], "BEAR")
        self.assertTrue(gates["NIFTY_METAL"]["status_label"].startswith("Below ("))

        # Matrix verdicts
        m1 = d30w.classify_sector_30w_rotation_matrix("BULL", "Leading")
        self.assertEqual(m1["macro_verdict"], "True Stage 2 Uptrend")
        m2 = d30w.classify_sector_30w_rotation_matrix("BULL", "Weakening", bypass_30w_early_dist=False)
        self.assertEqual(m2["macro_verdict"], "Pullback / Early Top")
        self.assertFalse(m2["early_dist_short_allowed"])
        m2_ov = d30w.classify_sector_30w_rotation_matrix("BULL", "Weakening", bypass_30w_early_dist=True)
        self.assertTrue(m2_ov["early_dist_short_allowed"])
        m3 = d30w.classify_sector_30w_rotation_matrix("BEAR", "Lagging")
        self.assertEqual(m3["macro_verdict"], "True Stage 4 Downtrend")
        m4 = d30w.classify_sector_30w_rotation_matrix("BEAR", "Improving")
        self.assertEqual(m4["macro_verdict"], "Bear-Market Rally")

        # Parquet roundtrip cache
        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = Path(tmpdir) / "sector_gates_daily.parquet"
            d30w.save_sector_gates_parquet(gates, benchmark_ticker="^CRSLDX", require_slope=True, cache_path=pq_path)
            loaded = d30w.load_sector_gates_parquet(benchmark_ticker="^CRSLDX", require_slope=True, cache_path=pq_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["NIFTY_IT"]["regime"], "BULL")
            self.assertEqual(loaded["NIFTY_METAL"]["regime"], "BEAR")
            # Mismatched slope param invalidates cache cleanly
            self.assertIsNone(d30w.load_sector_gates_parquet(benchmark_ticker="^CRSLDX", require_slope=False, cache_path=pq_path))

    def test_stage0_short_circuit_in_screener_v2_and_bypass_early_dist(self):
        # INFY (NIFTY_IT) in Stage 2 BULL; TCS (NIFTY_IT) counter-trend BEAR; TATASTEEL (NIFTY_METAL) in Stage 4 BEAR
        dates = pd.bdate_range("2025-11-01", periods=240)
        d_infy = _make_weekly_daily_frame(240, 100.0, 160.0)
        d_tcs = _make_weekly_daily_frame(240, 200.0, 110.0)
        d_tata = _make_weekly_daily_frame(240, 200.0, 110.0)
        df_1y = pd.concat(
            {"INFY.NS": d_infy, "TCS.NS": d_tcs, "TATASTEEL.NS": d_tata},
            axis=1,
        )

        ref_day = dates[-1]
        df_intra = pd.concat(
            {
                "INFY.NS": _make_intraday_frame(ref_day, 160.0),
                "TCS.NS": _make_intraday_frame(ref_day, 110.0),
                "TATASTEEL.NS": _make_intraday_frame(ref_day, 110.0),
            },
            axis=1,
        )

        sector_gates = {
            "NIFTY_IT": {"regime": "BULL", "sma_30w": 125.0, "dist_pct": 12.0, "slope": "RISING"},
            "NIFTY_METAL": {"regime": "BEAR", "sma_30w": 165.0, "dist_pct": -14.0, "slope": "FALLING"},
        }

        # Strict Both mode: INFY passes Stage 2 (BULL/BULL), TATASTEEL passes Stage 4 (BEAR/BEAR), TCS skipped in 0B!
        out_both, meta_both = sv2.fetch_universe_data_v2(
            ["INFY", "TCS", "TATASTEEL"],
            timeframe="15m",
            df_1y=df_1y,
            df_intraday=df_intra,
            df_benchmark=d_infy,
            stage0_primary_regime="Both",
            stage0_strict_align=True,
            stage0_sector_gates=sector_gates,
        )
        self.assertEqual(sorted(out_both["Symbol"].tolist()), ["INFY", "TATASTEEL"])
        self.assertEqual(meta_both["stage0_skipped_0b"], 1)
        self.assertEqual(
            out_both.set_index("Symbol").loc["INFY", "Aligned_Regime"],
            "Stage 2",
        )
        self.assertEqual(
            out_both.set_index("Symbol").loc["TATASTEEL", "Aligned_Regime"],
            "Stage 4",
        )

        # Bullish Only mode: TATASTEEL short-circuited in Stage 0A before even slicing intraday!
        out_bull, meta_bull = sv2.fetch_universe_data_v2(
            ["INFY", "TCS", "TATASTEEL"],
            timeframe="15m",
            df_1y=df_1y,
            df_intraday=df_intra,
            df_benchmark=d_infy,
            stage0_primary_regime="Bullish > 30W SMA",
            stage0_strict_align=True,
            stage0_sector_gates=sector_gates,
        )
        self.assertEqual(out_bull["Symbol"].tolist(), ["INFY"])
        self.assertEqual(meta_bull["stage0_skipped_0a"], 1)
        self.assertEqual(meta_bull["stage0_skipped_0b"], 1)

        # bypass_30w_early_dist=True allows Bearish setup in BULL sector (early distribution)
        gate_override = d30w.check_stage0_stock_gate(
            symbol="INFY",
            df_daily=d_infy,
            sector_gates=sector_gates,
            primary_regime="Bearish < 30W SMA",
            strict_sector_stock_align=True,
            bypass_30w_early_dist=True,
        )
        self.assertTrue(gate_override["passed"])
        self.assertTrue(gate_override["early_dist_override"])


class TestMultiIndexOhlcvNormalization(unittest.TestCase):
    def test_price_ticker_multiindex_normalization(self):
        import ema_fib_confluence_scanner as efc
        import stage3_52w_high_50ema_short_engine as s3
        import screener_v2_engine as sv2

        idx = pd.date_range("2026-01-01", periods=120, freq="B")
        cols = pd.MultiIndex.from_tuples(
            [
                ("Close", "TITAN.NS"),
                ("High", "TITAN.NS"),
                ("Low", "TITAN.NS"),
                ("Open", "TITAN.NS"),
                ("Volume", "TITAN.NS"),
            ],
            names=["Price", "Ticker"],
        )
        data = np.tile([100.0, 102.0, 99.0, 100.5, 500000.0], (len(idx), 1))
        mi_df = pd.DataFrame(data, index=idx, columns=cols)

        efc_std = efc.standardize_columns(mi_df)
        for col in ("open", "high", "low", "close", "volume"):
            self.assertIn(col, efc_std.columns)
        self.assertFalse(efc_std.columns.duplicated().any())

        s3_std = s3._ensure_ohlcv(mi_df)
        self.assertEqual(list(s3_std.columns), ["Close", "High", "Low", "Open", "Volume"])

        sliced = sv2._slice_ticker_frame(mi_df, "TITAN.NS", single_ticker_universe=True)
        self.assertNotIsInstance(sliced.columns, pd.MultiIndex)
        self.assertEqual(set(sliced.columns), {"Open", "High", "Low", "Close", "Volume"})


class TestNearPriceAndPage7Index30W(unittest.TestCase):
    def test_attach_30w_columns_near_price_and_merge_ref(self):
        ref_df = pd.DataFrame({
            "Symbol": ["INFY", "TCS"],
            "LTP": [1500.0, 3800.0],
            "Chg%": [1.5, -0.8],
            "Aligned_Regime": ["Stage 2", "Stage 4"],
            "Stock_30W_SMA": [1400.0, 4000.0],
            "Stock_30W_Dist%": [7.14, -5.0],
        })
        sec_df = pd.DataFrame({
            "Symbol": ["INFY", "TCS"],
            "LTP": [1500.0, 3800.0],
            "Chg%": [1.5, -0.8],
            "Trigger": ["R1 Reject", "S1 Bounce"],
        })
        merged = d30w.merge_stage0_columns_from_ref(sec_df, ref_df)
        fmt = {"LTP": "₹{:.2f}", "Chg%": "{:+.2f}%"}
        placed = d30w.attach_30w_columns_near_price(merged, currency="₹", fmt_dict=fmt)
        self.assertEqual(
            list(placed.columns),
            ["Symbol", "LTP", "Chg%", "Aligned_Regime", "Stock_30W_SMA", "Stock_30W_Dist%", "Trigger"],
        )
        self.assertEqual(fmt["Stock_30W_SMA"], "₹{:.2f}")
        self.assertEqual(fmt["Stock_30W_Dist%"], "{:+.2f}%")

        disp_prefmt = pd.DataFrame({
            "Symbol": ["INFY"],
            "LTP (₹)": ["₹1,500.00"],
            "Chg %": ["+1.50%"],
            "Signal": ["MR2"],
        })
        pref = d30w.attach_30w_columns_near_price(
            disp_prefmt, source_df=ref_df.iloc[:1], currency="₹", preformatted=True,
        )
        self.assertEqual(
            list(pref.columns),
            ["Symbol", "LTP (₹)", "Chg %", "30W Regime", "30W SMA (₹)", "30W Dist %", "Signal"],
        )
        self.assertEqual(pref["30W SMA (₹)"].iloc[0], "₹1,400.00")

        # When Stock_30W_Slope% is present, 30W Slope % sits immediately after 30W Regime
        ref_slope_df = ref_df.copy()
        ref_slope_df["Stock_30W_Slope%"] = [1.45, -0.92]
        merged_slope = d30w.merge_stage0_columns_from_ref(sec_df, ref_slope_df)
        fmt_slope = {"LTP": "₹{:.2f}", "Chg%": "{:+.2f}%"}
        placed_slope = d30w.attach_30w_columns_near_price(merged_slope, currency="₹", fmt_dict=fmt_slope)
        self.assertEqual(
            list(placed_slope.columns),
            ["Symbol", "LTP", "Chg%", "Aligned_Regime", "Stock_30W_Slope%", "Stock_30W_SMA", "Stock_30W_Dist%", "Trigger"],
        )
        self.assertEqual(fmt_slope["Stock_30W_Slope%"], "{:+.2f}%")
        pref_slope = d30w.attach_30w_columns_near_price(
            disp_prefmt, source_df=ref_slope_df.iloc[:1], currency="₹", preformatted=True,
        )
        self.assertEqual(
            list(pref_slope.columns),
            ["Symbol", "LTP (₹)", "Chg %", "30W Regime", "30W Slope %", "30W SMA (₹)", "30W Dist %", "Signal"],
        )
        self.assertEqual(pref_slope["30W Slope %"].iloc[0], "+1.45%")

    def test_bullish_default_option2_and_bearish_still_selectable(self):
        self.assertEqual(d30w.PRIMARY_REGIME_OPTIONS[0], "Bullish > 30W SMA")
        self.assertIn("Bearish < 30W SMA", d30w.PRIMARY_REGIME_OPTIONS)
        self.assertIn("Both", d30w.PRIMARY_REGIME_OPTIONS)
        self.assertIn("Off (Show All Stocks)", d30w.PRIMARY_REGIME_OPTIONS)

        d_bull = _make_weekly_daily_frame(240, 100.0, 170.0)
        d_bear = _make_weekly_daily_frame(240, 200.0, 110.0)
        gates = {
            "NIFTY_IT": {"regime": "BULL", "sma_30w": 125.0, "dist_pct": 10.0, "slope": "RISING", "slope_pct": 1.45},
            "NIFTY_METAL": {"regime": "BEAR", "sma_30w": 165.0, "dist_pct": -12.0, "slope": "FALLING", "slope_pct": -1.10},
        }
        base = pd.DataFrame([
            {"Symbol": "INFY", "LTP": 170.0},
            {"Symbol": "TATASTEEL", "LTP": 110.0},
        ])
        d_cache = {"INFY": d_bull, "TATASTEEL": d_bear}

        # Default (Bullish > 30W SMA) hides 30W-down TATASTEEL and attaches Stock_30W_Slope%
        bull_default_df, st_def = d30w.filter_dataframe_by_stage0(base, d_cache, sector_gates=gates)
        self.assertEqual(bull_default_df["Symbol"].tolist(), ["INFY"])
        self.assertIn("Stock_30W_Slope%", bull_default_df.columns)
        self.assertGreater(float(bull_default_df["Stock_30W_Slope%"].iloc[0]), 0.0)
        self.assertEqual(st_def["skipped_0a"], 1)

        # Bearish < 30W SMA still selectable manually for short scans
        bear_df, _ = d30w.filter_dataframe_by_stage0(base, d_cache, sector_gates=gates, primary_regime="Bearish < 30W SMA")
        self.assertEqual(bear_df["Symbol"].tolist(), ["TATASTEEL"])
        self.assertLess(float(bear_df["Stock_30W_Slope%"].iloc[0]), 0.0)

    def test_directional_suppression_and_scanner_filtering_both_ways(self):
        import fno_derivatives_risk_layer as fno
        import master_confluence_dedup as mcd

        # Verify classify_setup_direction_text distinguishes compound/nuanced phrases cleanly
        self.assertEqual(d30w.classify_setup_direction_text("Short Covering"), "BULL")
        self.assertEqual(d30w.classify_setup_direction_text("Bullish Wick Rejection (0.618)"), "BULL")
        self.assertEqual(d30w.classify_setup_direction_text("🟢 Monthly S1 Support Bounce"), "BULL")
        self.assertEqual(d30w.classify_setup_direction_text("ABOVE_DAILY_R1"), "BULL")
        self.assertEqual(d30w.classify_setup_direction_text("Short Buildup"), "BEAR")
        self.assertEqual(d30w.classify_setup_direction_text("Bearish Wick Rejection (0.618)"), "BEAR")
        self.assertEqual(d30w.classify_setup_direction_text("🔴 Monthly R1 Rejection / Test"), "BEAR")
        self.assertEqual(d30w.classify_setup_direction_text("BELOW_DAILY_S1"), "BEAR")

        # H&S & 100-EMA style Direction filtering (BULL -> Bullish only; BEAR -> Bearish only; Both -> both)
        mixed_setups = pd.DataFrame([
            {"Symbol": "INFY", "Direction": "BULLISH"},
            {"Symbol": "TCS", "Direction": "BEARISH"},
        ])
        bull_only = d30w.filter_df_by_regime_direction(
            mixed_setups, "Bullish > 30W SMA", direction_cols=["Direction"], allow_neutral=False
        )
        self.assertEqual(bull_only["Symbol"].tolist(), ["INFY"])

        bear_only = d30w.filter_df_by_regime_direction(
            mixed_setups, "Bearish < 30W SMA", direction_cols=["Direction"], allow_neutral=False
        )
        self.assertEqual(bear_only["Symbol"].tolist(), ["TCS"])

        both_kept = d30w.filter_df_by_regime_direction(
            mixed_setups, "Both", direction_cols=["Direction"], allow_neutral=False
        )
        self.assertEqual(both_kept["Symbol"].tolist(), ["INFY", "TCS"])

        # suppress_opposite_direction_columns + Risk + Master Confluence clamping
        sample = pd.DataFrame([
            {
                "Symbol": "INFY", "LTP": 1500.0, "Chg%": -0.3,
                "MTF_Bullish": False, "MTF_Bearish": True, "MTF_Signal": "🔴 Bearish Breakdown",
                "Bearish_Breakdown": True, "Bullish_Breakout": False,
                "Opt_A_Bull": False, "Opt_A_Bear": True,
                "Is_Golden_Pivot_Bullish": False, "Is_Golden_Pivot_Bearish": True,
                "Is_Camarilla_Trap_Bull": False, "Is_Camarilla_Trap_Bear": True,
                "Is_Macro_Anchor_Bull": False, "Is_Macro_Anchor_Bear": True,
                "Is_Inside_Week_GP_Bull": False, "Is_Inside_Week_GP_Bear": True,
                "Cluster_Bias": "🔴 Bearish (< Cluster)", "Is_Cluster_Active": True,
                "Rejection_Tag": "Bearish Wick Rejection (0.618)", "Is_Fib_Rejection": True,
                "Darvas_State_D": "BREAKDOWN", "Darvas_Any_Breakdown": True, "Darvas_Any_Breakout": False,
                "BB_KC_Alert_D": "BEAR_SQUEEZE_FIRE", "BB_KC_Fire_Any": True,
                "Stage3_Active": True, "Stage3_Mode": "MODE_A_IMMEDIATE",
                "OI_Buildup": "Short Buildup", "Swing_High_1H": 1520.0, "Swing_Low_1H": 1480.0,
            }
        ])
        sup_bull = d30w.suppress_opposite_direction_columns(sample, "Bullish > 30W SMA", bypass_stage3_early_dist=False)
        self.assertFalse(bool(sup_bull["MTF_Bearish"].iloc[0]))
        self.assertFalse(bool(sup_bull["Bearish_Breakdown"].iloc[0]))
        self.assertFalse(bool(sup_bull["Is_Golden_Pivot_Bearish"].iloc[0]))
        self.assertFalse(bool(sup_bull["Is_Cluster_Active"].iloc[0]))
        self.assertFalse(bool(sup_bull["Is_Fib_Rejection"].iloc[0]))
        self.assertFalse(bool(sup_bull["Stage3_Active"].iloc[0]))
        self.assertFalse(bool(sup_bull["BB_KC_Fire_Any"].iloc[0]))
        self.assertEqual(sup_bull["MTF_Signal"].iloc[0], "Neutral / Mixed")

        risk_bull = fno.enrich_screener_v2_with_risk_layer(
            sup_bull, daily_cache={}, ban_list=set(), lot_sizes={"INFY": 100},
            trading_days_to_expiry=15, stage0_primary_regime="Bullish > 30W SMA", bypass_stage3_early_dist=False,
        )
        self.assertEqual(risk_bull["Risk_Direction"].iloc[0], "BULLISH")

        mc_bull = mcd.enrich_master_confluence_df(
            risk_bull, stage0_primary_regime="Bullish > 30W SMA", bypass_stage3_early_dist=False,
        )
        self.assertNotEqual(mc_bull["Master_Direction"].iloc[0], "SHORT")

        # Symmetric opposite check: BEAR suppresses Bullish signals and keeps Stage 3 / Short signals
        bull_sample = pd.DataFrame([
            {
                "Symbol": "TCS", "LTP": 3800.0, "Chg%": 0.4,
                "MTF_Bullish": True, "MTF_Bearish": False, "MTF_Signal": "🟢 Bullish Breakout",
                "Bullish_Breakout": True, "Bearish_Breakdown": False,
                "Is_Golden_Pivot_Bullish": True, "Is_Golden_Pivot_Bearish": False,
                "Is_Macro_Anchor_Bull": True, "Is_Macro_Anchor_Bear": False,
                "Cluster_Bias": "🟢 Bullish (>= Cluster)", "Is_Cluster_Active": True,
                "Rejection_Tag": "Bullish Wick Rejection (0.618)", "Is_Fib_Rejection": True,
                "Darvas_State_D": "BREAKOUT", "Darvas_Any_Breakout": True, "Darvas_Any_Breakdown": False,
                "BB_KC_Alert_D": "BULL_SQUEEZE_FIRE", "BB_KC_Fire_Any": True,
                "Swing_High_1H": 3850.0, "Swing_Low_1H": 3760.0,
            }
        ])
        sup_bear = d30w.suppress_opposite_direction_columns(bull_sample, "Bearish < 30W SMA")
        self.assertFalse(bool(sup_bear["MTF_Bullish"].iloc[0]))
        self.assertFalse(bool(sup_bear["Bullish_Breakout"].iloc[0]))
        self.assertFalse(bool(sup_bear["Is_Golden_Pivot_Bullish"].iloc[0]))
        self.assertFalse(bool(sup_bear["Is_Cluster_Active"].iloc[0]))
        self.assertFalse(bool(sup_bear["Is_Fib_Rejection"].iloc[0]))
        self.assertFalse(bool(sup_bear["Darvas_Any_Breakout"].iloc[0]))
        self.assertFalse(bool(sup_bear["BB_KC_Fire_Any"].iloc[0]))
        risk_bear = fno.enrich_screener_v2_with_risk_layer(
            sup_bear, daily_cache={}, ban_list=set(), lot_sizes={"TCS": 100},
            trading_days_to_expiry=15, stage0_primary_regime="Bearish < 30W SMA",
        )
        self.assertEqual(risk_bear["Risk_Direction"].iloc[0], "BEARISH")
        mc_bear = mcd.enrich_master_confluence_df(risk_bear, stage0_primary_regime="Bearish < 30W SMA")
        self.assertNotEqual(mc_bear["Master_Direction"].iloc[0], "LONG")

    def test_index_fib_and_index_tracker_30w_evaluation(self):
        import index_fib_watchlist_engine as ifw
        import index_tracker_engine as itk

        dates_d = pd.date_range("2025-10-01", periods=250, freq="B")
        d_bull = pd.DataFrame({
            "Open": np.linspace(20000, 24000, 250),
            "High": np.linspace(20100, 24100, 250),
            "Low": np.linspace(19900, 23900, 250),
            "Close": np.linspace(20000, 24000, 250),
            "Volume": np.full(250, 1_000_000.0),
        }, index=dates_d)
        d_bear = pd.DataFrame({
            "Open": np.linspace(24000, 20000, 250),
            "High": np.linspace(24100, 20100, 250),
            "Low": np.linspace(23900, 19900, 250),
            "Close": np.linspace(24000, 20000, 250),
            "Volume": np.full(250, 1_000_000.0),
        }, index=dates_d)

        intra_idx = pd.date_range("2026-09-14 09:15", periods=40, freq="15min")
        intra_idx = intra_idx.append(pd.date_range("2026-09-15 09:15", periods=20, freq="15min"))
        i_bull = pd.DataFrame({
            "Open": np.full(len(intra_idx), 23950.0),
            "High": np.full(len(intra_idx), 24050.0),
            "Low": np.full(len(intra_idx), 23900.0),
            "Close": np.linspace(23950.0, 24020.0, len(intra_idx)),
            "Volume": np.full(len(intra_idx), 10000.0),
        }, index=intra_idx)
        i_bear = pd.DataFrame({
            "Open": np.full(len(intra_idx), 20050.0),
            "High": np.full(len(intra_idx), 20100.0),
            "Low": np.full(len(intra_idx), 19950.0),
            "Close": np.linspace(20050.0, 19980.0, len(intra_idx)),
            "Volume": np.full(len(intra_idx), 10000.0),
        }, index=intra_idx)

        res_bull, meta_bull = ifw.evaluate_index_universe_v2(
            ["NIFTY_50", "NIFTY_BANK"],
            timeframe="15m",
            intra_map={"NIFTY_50": i_bull, "NIFTY_BANK": i_bear},
            daily_map={"NIFTY_50": d_bull, "NIFTY_BANK": d_bear},
            df_benchmark=d_bull,
            stage0_primary_regime="Bullish > 30W SMA",
        )
        self.assertEqual(len(res_bull), 1)
        self.assertEqual(res_bull["Index_Key"].iloc[0], "NIFTY_50")
        self.assertEqual(res_bull["Aligned_Regime"].iloc[0], "Stage 2")
        self.assertGreater(res_bull["Index_30W_SMA"].iloc[0], 0)
        self.assertEqual(meta_bull["stage0_skipped"], 1)

        row_t = itk.evaluate_single_index("NIFTY_50", d_bull)
        self.assertEqual(row_t["Aligned_Regime"], "Stage 2")
        self.assertGreater(row_t["Index_30W_SMA"], 0)
        self.assertIn("Index_30W_Slope%", row_t)
        self.assertGreater(row_t["Index_30W_Slope%"], 0)


class TestUpdatedSpecSections2Through8(unittest.TestCase):
    def test_4w_slope_and_flat_deadzone(self):
        # Nearly flat SMA with close slightly above -> FLAT dead-zone rejected when require_slope=True
        dates = pd.bdate_range("2025-11-01", periods=220)
        closes = np.full(220, 100.0)
        closes[-3:] = 103.0
        df_flat = pd.DataFrame({"Close": closes}, index=dates)
        gate_strict = d30w.evaluate_30w_ma_gatekeeper(df_flat, require_slope=True, slope_threshold_pct=0.25)
        self.assertEqual(gate_strict["slope"], "FLAT")
        self.assertEqual(gate_strict["regime"], "NEUTRAL")
        self.assertTrue(d30w.DEFAULT_REQUIRE_SLOPE)

        # Sector status label includes 4W Slope percentage
        sec_df = pd.DataFrame({"NIFTY_IT": np.linspace(1000.0, 1400.0, 220)}, index=dates)
        sec_gates = d30w.evaluate_sector_30w_gates(sec_df, require_slope=True, slope_threshold_pct=0.25)
        self.assertIn("Slope +", sec_gates["NIFTY_IT"]["status_label"])
        self.assertGreater(sec_gates["NIFTY_IT"]["slope_pct"], 0.25)

    def test_smart_filters_and_market_breadth_throttle(self):
        # Fresh bull crossover: 40 weeks flat/below 100 then last 3 weeks rallying with up-volume bias
        dates = pd.bdate_range("2025-10-01", periods=230)
        closes = np.concatenate([np.full(210, 100.0), np.linspace(102.0, 125.0, 20)])
        vols = np.where(np.diff(np.insert(closes, 0, closes[0])) >= 0, 5000.0, 1000.0)
        df = pd.DataFrame({
            "Open": closes * 0.99,
            "High": closes * 1.015,
            "Low": closes * 0.985,
            "Close": closes,
            "Volume": vols,
        }, index=dates)
        smart = d30w.evaluate_smart_screening_filters(df, regime="BULL")
        self.assertEqual(smart["freshness_tag"], "FRESH")
        self.assertTrue(1 <= smart["weeks_since_30w_cross"] <= 12)
        self.assertTrue(smart["vol_accum_ok"])
        self.assertGreaterEqual(smart["ud_vol_ratio_50d"], 1.20)
        self.assertTrue(1.5 <= smart["atr_pct"] <= 4.5)
        self.assertTrue(smart["atr_sweet_spot"])

        # Market breadth < 35% triggers RISK_OFF_SHORTS_FOCUS requiring Long Score >= 80
        d_bear = _make_weekly_daily_frame(230, 200.0, 110.0)
        breadth = d30w.compute_market_breadth_throttle({
            "A": df, "B": d_bear, "C": d_bear, "D": d_bear, "E": d_bear,
        })
        self.assertAlmostEqual(breadth["fno_breadth_pct"], 20.0, places=1)
        self.assertEqual(breadth["breadth_regime"], "RISK_OFF_SHORTS_FOCUS")
        self.assertEqual(breadth["min_long_confluence_score"], 80.0)

    def test_midweek_unconfirmed_chop_and_risk_throttle(self):
        import fno_derivatives_risk_layer as fno

        # End on Wednesday (2026-09-16) crossing ABOVE 30W SMA while prior completed Friday closed BELOW!
        dates = pd.bdate_range("2025-11-03", "2026-09-16")  # ends on Wednesday
        closes = np.concatenate([np.full(len(dates) - 3, 100.0), np.array([103.0, 104.0, 105.0])])
        # Make prior weeks 120 -> 95 so 30W SMA sits above 95 (say ~110) and final 3 mid-week bars spike to 118
        closes = np.concatenate([np.full(len(dates) - 40, 120.0), np.full(37, 95.0), np.array([115.0, 116.0, 118.0])])
        df_mid = pd.DataFrame({
            "Open": closes * 0.995, "High": closes * 1.01, "Low": closes * 0.99,
            "Close": closes, "Volume": np.full(len(dates), 2000.0),
        }, index=dates)
        cc = d30w.evaluate_weekly_confirmation_and_chop(df_mid)
        self.assertEqual(cc["weekly_confirm_status"], "UNCONFIRMED_BULL")
        self.assertEqual(cc["score_penalty"], -10)
        self.assertEqual(cc["size_cap"], 0.5)
        self.assertIsNotNone(cc["warning_msg"])

        # Within ±1.5% of 30W SMA -> CHOP_ZONE
        closes_chop = np.full(220, 100.0)
        closes_chop[-1] = 100.8
        cc_chop = d30w.evaluate_weekly_confirmation_and_chop(
            pd.DataFrame({"Close": closes_chop}, index=pd.bdate_range("2025-11-01", periods=220))
        )
        self.assertTrue(cc_chop["is_chop_zone"])

        # Confluence score penalty (-10) and 50% pilot lot cap in fno_derivatives_risk_layer
        base_row = {
            "Symbol": "INFY", "LTP": 1000.0, "Chg%": 1.2,
            "MTF_Bullish": True, "Opt_A_Bull": True, "Is_RVOL_Valid": True,
            "Is_Long_Buildup_2D": True, "Is_Golden_Pivot_Bullish": True,
            "Vol_Fib_Confluence_Flag": True, "Is_RS_Outperforming": True,
            "Swing_High_1H": 1020.0, "Swing_Low_1H": 990.0, "IB_Low": 990.0,
            "Weekly_Confirm_Status": "CONFIRMED_BULL", "Stage0_Score_Penalty": 0, "Stage0_Size_Cap": 1.0,
        }
        unconf_row = {**base_row, "Weekly_Confirm_Status": "UNCONFIRMED_BULL", "Stage0_Score_Penalty": -10, "Stage0_Size_Cap": 0.5}
        df_risk = fno.enrich_screener_v2_with_risk_layer(
            pd.DataFrame([base_row, unconf_row]),
            daily_cache={},
            ban_list=set(),
            lot_sizes={"INFY": 100},
            trading_days_to_expiry=15,
            max_risk_inr=10000.0,
        )
        self.assertAlmostEqual(
            df_risk.iloc[0]["Confluence_Score"] - df_risk.iloc[1]["Confluence_Score"], 10.0, places=1
        )
        self.assertEqual(df_risk.iloc[0]["Recommended_Lots"], 10)
        self.assertEqual(df_risk.iloc[1]["Recommended_Lots"], 5)
        self.assertEqual(df_risk.iloc[1]["Sizing_Status"], "PILOT_50%_UNCONFIRMED")

        # Breadth throttle (<35%) blocks Longs below 80 score
        df_th = fno.enrich_screener_v2_with_risk_layer(
            pd.DataFrame([{**base_row, "MTF_Bullish": False, "Opt_A_Bull": False, "Is_Golden_Pivot_Bullish": False}]),
            daily_cache={},
            ban_list=set(),
            lot_sizes={"INFY": 100},
            trading_days_to_expiry=15,
            max_risk_inr=10000.0,
            market_breadth_info={"fno_breadth_pct": 25.0, "min_long_confluence_score": 80.0},
        )
        self.assertFalse(bool(df_th.iloc[0]["Actionable"]))
        self.assertEqual(df_th.iloc[0]["Sizing_Status"], "BREADTH_THROTTLED_REQ_80")

    def test_friday_weekly_lock_tracking_and_evaluation(self):
        import live_automation_workflow as law

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_cfg.json"
            mon_dt = pd.Timestamp("2026-09-14 10:16:00", tz="Asia/Kolkata").to_pydatetime()
            raw_mon = pd.DataFrame([
                {"Symbol": "INFY", "Weekly_Confirm_Status": "UNCONFIRMED_BULL", "Stock_30W_SMA": 105.0, "LTP": 115.0},
                {"Symbol": "TCS", "Weekly_Confirm_Status": "UNCONFIRMED_BULL", "Stock_30W_SMA": 105.0, "LTP": 115.0},
            ])
            added = law.record_midweek_unconfirmed_tickers(raw_mon, now_ist=mon_dt, config_path=cfg_path)
            self.assertEqual(added, 2)

            dates = pd.bdate_range("2025-11-01", "2026-09-18")  # Friday
            d_hold = pd.DataFrame({"Close": np.concatenate([np.full(len(dates) - 5, 100.0), np.full(5, 130.0)])}, index=dates)
            d_fail = pd.DataFrame({"Close": np.concatenate([np.full(len(dates) - 10, 130.0), np.full(10, 90.0)])}, index=dates)
            d_1y = pd.concat({"INFY.NS": d_hold, "TCS.NS": d_fail}, axis=1)

            with patch.object(law, "datetime") as mock_dt:
                import datetime as real_dt
                mock_dt.datetime.now.return_value = real_dt.datetime(2026, 9, 18, 15, 15, tzinfo=law.ZoneInfo("Asia/Kolkata"))
                mock_dt.date = real_dt.date
                res = law.run_friday_weekly_lock_scan(
                    universe_symbols=["INFY", "TCS"],
                    send_alert=False,
                    skip_holiday_check=True,
                    precomputed_bundle={"d_1y": d_1y, "raw_df": pd.DataFrame()},
                    config_path=cfg_path,
                )
            self.assertEqual(res["confirmed_count"], 1)
            self.assertEqual(res["failed_count"], 1)
            self.assertEqual(res["confirmed_holds"][0]["symbol"], "INFY")
            self.assertEqual(res["failed_traps"][0]["symbol"], "TCS")

    def test_build_unfiltered_30w_slope_table_shows_all_stocks_no_filters(self):
        import dual_30w_sma_gatekeeper_engine as d30w

        dates = pd.bdate_range("2025-11-01", "2026-09-18")
        n = len(dates)
        # Steadily rising, falling, and flat prices across > 35 weeks
        bull_close = np.linspace(100.0, 220.0, n)
        bear_close = np.linspace(220.0, 100.0, n)
        flat_close = np.full(n, 150.0)

        # Rising trend breaking below rising 30W SMA -> Stage 3 Topping
        stage3_close = np.concatenate([np.linspace(100.0, 220.0, n - 5), np.full(5, 130.0)])

        def _make_ohlcv(close_arr):
            return pd.DataFrame(
                {
                    "Open": close_arr,
                    "High": close_arr * 1.01,
                    "Low": close_arr * 0.99,
                    "Close": close_arr,
                    "Volume": np.full(n, 100000.0),
                },
                index=dates,
            )

        daily_map = {
            "RELIANCE": _make_ohlcv(bull_close),
            "TCS": _make_ohlcv(bear_close),
            "HDFCBANK": _make_ohlcv(flat_close),
            "INFY": _make_ohlcv(stage3_close),
        }

        out = d30w.build_unfiltered_30w_slope_table(
            symbols=["TCS", "HDFCBANK", "RELIANCE", "INFY"],
            daily_map=daily_map,
        )
        # Must include ALL 4 stocks (no Stage 0 / sector / strategy filtering)
        self.assertEqual(len(out), 4)
        self.assertEqual(set(out["Symbol"].tolist()), {"RELIANCE", "TCS", "HDFCBANK", "INFY"})
        by_sym = out.set_index("Symbol")
        self.assertEqual(by_sym.loc["RELIANCE", "Stock_30W_Slope"], "RISING")
        self.assertGreater(by_sym.loc["RELIANCE", "Stock_30W_Slope%"], 0.0)
        self.assertEqual(by_sym.loc["RELIANCE", "Weinstein_Stage"], "Stage 2")
        self.assertEqual(by_sym.loc["INFY", "Weinstein_Stage"], "Stage 3")
        self.assertEqual(by_sym.loc["HDFCBANK", "Stock_30W_Slope"], "FLAT")
        self.assertEqual(by_sym.loc["HDFCBANK", "Stock_30W_Slope%"], 0.0)
        self.assertEqual(by_sym.loc["HDFCBANK", "Weinstein_Stage"], "Stage 1")
        self.assertEqual(by_sym.loc["TCS", "Stock_30W_Slope"], "FALLING")
        self.assertLess(by_sym.loc["TCS", "Stock_30W_Slope%"], 0.0)
        self.assertEqual(by_sym.loc["TCS", "Weinstein_Stage"], "Stage 4")

    def test_multi_ticker_slice_never_leaks_unrelated_stock_price(self):
        import dual_30w_sma_gatekeeper_engine as d30w
        import screener_v2_engine as sv2

        dates = pd.bdate_range("2025-11-01", "2026-09-18")
        n = len(dates)
        df_a = pd.DataFrame(
            {"Open": np.full(n, 2206.0), "High": np.full(n, 2210.0), "Low": np.full(n, 2200.0), "Close": np.full(n, 2206.2), "Volume": np.full(n, 10000.0)},
            index=dates,
        )
        df_b = pd.DataFrame(
            {"Open": np.full(n, 22.0), "High": np.full(n, 22.5), "Low": np.full(n, 21.8), "Close": np.full(n, 22.05), "Volume": np.full(n, 1000000.0)},
            index=dates,
        )
        multi_df = pd.concat({"COFORGE.NS": df_a, "YESBANK.NS": df_b}, axis=1)

        # Searching a missing symbol against multi-ticker df must return empty, never COFORGE's 2206.20!
        sliced = sv2._slice_ticker_frame(multi_df, "YES BANK.NS", single_ticker_universe=True)
        self.assertTrue(sliced.empty)

        out_missing = d30w.build_unfiltered_30w_slope_table(symbols=["YES BANK"], df_1y=multi_df)
        self.assertTrue(out_missing.empty)

        out_ok = d30w.build_unfiltered_30w_slope_table(symbols=["YESBANK"], df_1y=multi_df)
        self.assertEqual(len(out_ok), 1)
        self.assertAlmostEqual(float(out_ok.iloc[0]["LTP"]), 22.05, places=2)

    def test_resolve_session_ltp_prefers_official_1d_close_post_market(self):
        import datetime as real_dt
        from zoneinfo import ZoneInfo
        import screener_v2_engine as sv2

        tz = ZoneInfo("Asia/Kolkata")
        sess_dt = real_dt.date(2026, 12, 30)
        d1_df = pd.DataFrame({"Close": [8400.0, 8362.50]}, index=pd.to_datetime(["2026-12-29", "2026-12-30"]))

        # During live market hours (14:00 IST), keep live intraday tick (8434.00)
        live_now = real_dt.datetime(2026, 12, 30, 14, 0, tzinfo=tz)
        self.assertAlmostEqual(sv2.resolve_session_ltp(8434.00, d1_df, sess_dt, now_ist=live_now), 8434.00)

        # After NSE market close (15:35+ IST), prefer official 1D Close (8362.50)
        post_now = real_dt.datetime(2026, 12, 30, 15, 45, tzinfo=tz)
        self.assertAlmostEqual(sv2.resolve_session_ltp(8434.00, d1_df, sess_dt, now_ist=post_now), 8362.50)


if __name__ == "__main__":
    unittest.main()
