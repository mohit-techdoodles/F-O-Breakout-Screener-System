import unittest
import warnings
import numpy as np
import pandas as pd

import bb_kc_squeeze_momentum_engine as bbkc
import screener_v2_engine as sv2


def _make_ohlcv(closes, highs=None, lows=None, opens=None, freq="1D", start="2026-01-01"):
    n = len(closes)
    idx = pd.date_range(start=start, periods=n, freq=freq)
    closes_arr = np.asarray(closes, dtype=float)
    opens_arr = np.asarray(opens, dtype=float) if opens is not None else np.roll(closes_arr, 1)
    if opens is None:
        opens_arr[0] = closes_arr[0]
    highs_arr = np.asarray(highs, dtype=float) if highs is not None else np.maximum(opens_arr, closes_arr) + 0.5
    lows_arr = np.asarray(lows, dtype=float) if lows is not None else np.minimum(opens_arr, closes_arr) - 0.5
    vols = np.full(n, 100000.0)
    return pd.DataFrame(
        {"Open": opens_arr, "High": highs_arr, "Low": lows_arr, "Close": closes_arr, "Volume": vols},
        index=idx,
    )


class TestBBKCSqueezeMomentumEngine(unittest.TestCase):
    def test_rolling_linreg_exact_endpoint_and_no_lookahead(self):
        # Pure linear ramp y = 100 + 2 * i -> endpoint at i=24 must match 148.0 exactly
        s = pd.Series([100.0 + 2.0 * i for i in range(30)])
        lr = bbkc._rolling_linreg(s, 20)
        self.assertTrue(pd.isna(lr.iloc[18]))
        self.assertAlmostEqual(float(lr.iloc[19]), 138.0, places=6)
        self.assertAlmostEqual(float(lr.iloc[24]), 148.0, places=6)

        # Mutating future bar 25 must NOT change bar 24 value (Zero look-ahead)
        s_mut = s.copy()
        s_mut.iloc[25:] = 9999.0
        lr_mut = bbkc._rolling_linreg(s_mut, 20)
        self.assertAlmostEqual(float(lr_mut.iloc[24]), 148.0, places=6)

    def test_squeeze_on_black_dots_and_long_fire_transition(self):
        # Phase 1 (bars 0..24): high initial volatility so ATR_20 (KC) stays wide
        # Phase 2 (bars 25..44): tight price consolidation around 100 so BB shrinks inside KC -> BLACK squeeze_on
        # Phase 3 (bars 45..49): strong upward breakout outside KC Upper
        closes = []
        highs = []
        lows = []
        for i in range(25):
            c = 100.0 + (6.0 if i % 2 == 0 else -6.0)
            closes.append(c)
            highs.append(c + 4.0)
            lows.append(c - 4.0)
        for i in range(20):
            # Tight gentle upward coil with wide True Range kept alive? Actually tight TR still lets BB(std~0.2) < 1.5*ATR
            c = 100.0 + 0.05 * i
            closes.append(c)
            highs.append(c + 1.5)
            lows.append(c - 1.5)
        for i in range(6):
            c = 102.0 + (4.5 * (i + 1))
            closes.append(c)
            highs.append(c + 0.5)
            lows.append(c - 0.5)

        df = _make_ohlcv(closes, highs=highs, lows=lows)
        res = bbkc.compute_bb_kc_squeeze(df, min_squeeze_bars=3, require_kc_close=True)

        # Must enter compression (BLACK dot & positive squeeze_bars) before breakout
        sq_section = res.iloc[30:45]
        self.assertTrue((sq_section["squeeze_on"]).any(), "Expected BLACK Squeeze ON during tight consolidation")
        self.assertGreaterEqual(int(sq_section["squeeze_bars"].max()), 3)
        self.assertIn("BLACK", sq_section["dot_color"].values)
        black_row = sq_section[sq_section["dot_color"] == "BLACK"].iloc[0]
        self.assertEqual(black_row["dot_hex"], "#000000")

        # Must trigger BULL_SQUEEZE_FIRE on release
        fire_rows = res[res["long_fire"] == True]
        self.assertGreaterEqual(len(fire_rows), 1, "Expected at least one long_fire on upside squeeze release")
        first_fire = fire_rows.iloc[0]
        self.assertEqual(first_fire["dot_color"], "GREY")
        self.assertEqual(first_fire["dot_hex"], "#9ca3af")
        self.assertEqual(first_fire["market_state"], "LONG_FIRE")
        self.assertEqual(first_fire["alert_trigger"], "BULL_SQUEEZE_FIRE")
        self.assertGreater(float(first_fire["Close"]), float(first_fire["KC_Upper"]))

    def test_bearish_squeeze_fire_and_short_state(self):
        closes, highs, lows = [], [], []
        for i in range(25):
            c = 200.0 + (8.0 if i % 2 == 0 else -8.0)
            closes.append(c)
            highs.append(c + 5.0)
            lows.append(c - 5.0)
        for i in range(20):
            c = 200.0 - 0.05 * i
            closes.append(c)
            highs.append(c + 2.0)
            lows.append(c - 2.0)
        for i in range(6):
            c = 198.0 - (6.0 * (i + 1))
            closes.append(c)
            highs.append(c + 0.5)
            lows.append(c - 0.5)

        df = _make_ohlcv(closes, highs=highs, lows=lows)
        res = bbkc.compute_bb_kc_squeeze(df, min_squeeze_bars=3, require_kc_close=True)
        fire_rows = res[res["short_fire"] == True]
        self.assertGreaterEqual(len(fire_rows), 1, "Expected short_fire on downside squeeze release")
        first_fire = fire_rows.iloc[0]
        self.assertEqual(first_fire["market_state"], "SHORT_FIRE")
        self.assertEqual(first_fire["alert_trigger"], "BEAR_SQUEEZE_FIRE")
        self.assertLess(float(first_fire["Close"]), float(first_fire["KC_Lower"]))

    def test_head_fake_protection_gates(self):
        # Build tight squeeze followed by gentle bar whose BB expands > KC due to Close drift,
        # OR verify min_squeeze_bars + flat momentum threshold rejection
        closes, highs, lows = [], [], []
        for i in range(25):
            c = 100.0 + (6.0 if i % 2 == 0 else -6.0)
            closes.append(c)
            highs.append(c + 4.0)
            lows.append(c - 4.0)
        for i in range(20):
            c = 100.0 + 0.02 * i
            closes.append(c)
            highs.append(c + 2.0)
            lows.append(c - 2.0)
        # Small push (high threshold rejection)
        for i in range(4):
            c = 100.5 + 0.4 * (i + 1)
            closes.append(c)
            highs.append(c + 0.5)
            lows.append(c - 0.5)

        df = _make_ohlcv(closes, highs=highs, lows=lows)
        # Enforce huge min_squeeze_bars so fire is blocked
        res_minbars = bbkc.compute_bb_kc_squeeze(df, min_squeeze_bars=99, require_kc_close=False)
        self.assertFalse(res_minbars["long_fire"].any())

        # Enforce very high flat momentum threshold so weak drift is blocked
        res_flat = bbkc.compute_bb_kc_squeeze(df, min_squeeze_bars=1, require_kc_close=False, min_mom_pct=0.25)
        self.assertFalse(res_flat["long_fire"].any())

    def test_4_color_momentum_and_2bar_exit_warning(self):
        # Need >= 39 warmup bars (20 for donchian/bb + 20 for linreg), then accelerate up -> decelerate -> reverse down
        closes = (
            [100.0] * 40
            + [100.0 + (i ** 1.35) * 0.5 for i in range(1, 14)]
            + [116.0, 114.5, 112.0, 109.0, 105.0, 101.0, 96.0]
        )
        df = _make_ohlcv(closes)
        res = bbkc.compute_bb_kc_squeeze(df)
        self.assertIn("BRIGHT_GREEN", res["mom_color"].values)
        self.assertIn("DARK_GREEN", res["mom_color"].values)
        self.assertTrue(res["long_exit_warn"].any(), "Expected 2-bar deceleration long_exit_warn")

    def test_multi_timeframe_and_screener_v2_confluence_boost(self):
        # Create Daily + Intraday 15m (spanning > 20 1H bars => ~4 trading days of 15m bars)
        daily_closes = [100.0 + (5.0 if i % 2 == 0 else -5.0) for i in range(25)] + [100.0] * 20
        df_daily = _make_ohlcv(
            daily_closes,
            highs=[c + 3.0 for c in daily_closes],
            lows=[c - 3.0 for c in daily_closes],
            freq="1D",
            start="2026-01-01",
        )
        # Ensure tight intraday 15m data (~150 bars -> ~37 1H bars)
        intra_closes = [100.0] * 120
        df_intra = _make_ohlcv(
            intra_closes,
            highs=[102.0] * 120,
            lows=[98.0] * 120,
            freq="15min",
            start="2026-03-01 09:15",
        )

        # LTP = 100.0 matches Fib 0.618 = 100.2 & Weekly CPR Top = 100.5 -> triggers Confluence Boost
        snap = bbkc.evaluate_bb_kc_multi_timeframe(
            df_intra=df_intra,
            df_daily=df_daily,
            ltp=100.0,
            fib_0618=100.2,
            weekly_cpr_top=100.5,
            weekly_cpr_bottom=99.8,
            pd_val=99.9,
            pd_vah=102.0,
            pd_poc=100.0,
        )
        self.assertTrue(snap["bb_kc_squeeze_on_any"])
        self.assertTrue(snap["bb_kc_confluence_boost"])
        self.assertIn("Fib 0.618", snap["bb_kc_confluence_anchors"])
        self.assertIn("Weekly CPR Top", snap["bb_kc_confluence_anchors"])
        self.assertIn("PD POC", snap["bb_kc_confluence_anchors"])

        # Verify Screener V2 meta_stats counts the BB/KC fields safely
        mock_row = pd.DataFrame([{
            "Symbol": "TEST", "LTP": 100.0, "52W_High": 102.0, "52W_Low": 80.0,
            "Dist_52W_High%": -1.96, "Dist_52W_Low%": 25.0,
            "PD_VAH": 99.0, "PD_VAL": 95.0,
            "MTF_Bullish": True, "MTF_Bearish": False,
            "Opt_A_Bull": True, "Opt_B_Bull": True, "Opt_C_Bull": True,
            "Opt_A_Bear": False, "Opt_B_Bear": False, "Opt_C_Bear": False,
            "Is_RVOL_Valid": True, "Is_High_Delivery": True,
            "OI_Buildup": "Long Buildup", "PCR": 1.2,
            "Has_Forward_Setup": False, "Setup_Narrow_CPR": False,
            "Setup_Vol_Squeeze": False, "Setup_Cam_Align": False,
            "BB_KC_Dot_D": "BLACK", "BB_KC_Fire_Any": True, "BB_KC_Confluence_Boost": True,
        }])
        _, _, _, meta = sv2.apply_screener_v2_filters(mock_row)
        self.assertEqual(meta["bb_kc_squeeze_on_count"], 1)
        self.assertEqual(meta["bb_kc_fire_count"], 1)
        self.assertEqual(meta["bb_kc_confluence_count"], 1)

    def test_zero_lookahead_backtest_fills_at_t_plus_1_open(self):
        # Construct clear squeeze then strong breakout so backtest triggers 1+ trade
        closes, highs, lows, opens = [], [], [], []
        for i in range(25):
            c = 100.0 + (6.0 if i % 2 == 0 else -6.0)
            closes.append(c); opens.append(c - 0.5); highs.append(c + 4.0); lows.append(c - 4.0)
        for i in range(20):
            c = 100.0 + 0.05 * i
            closes.append(c); opens.append(c); highs.append(c + 1.5); lows.append(c - 1.5)
        for i in range(12):
            o = 102.0 + (4.0 * i)
            c = o + 3.5
            opens.append(o); closes.append(c); highs.append(c + 0.5); lows.append(o - 0.2)

        df = _make_ohlcv(closes, highs=highs, lows=lows, opens=opens)
        bt = bbkc.backtest_bb_kc_squeeze_zero_lookahead(df, horizon_bars=8, min_squeeze_bars=3)
        self.assertIn("metrics", bt)
        self.assertIn("trades_df", bt)
        self.assertGreaterEqual(bt["metrics"]["total_trades"], 1)
        first_trade = bt["trades_df"].iloc[0]
        sig_pos = df.index.get_loc(pd.Timestamp(first_trade["Signal_Bar"]))
        entry_pos = df.index.get_loc(pd.Timestamp(first_trade["Entry_Bar"]))
        self.assertEqual(entry_pos, sig_pos + 1, "Backtest must enter strictly at bar t+1 Open")
        self.assertAlmostEqual(float(first_trade["Entry_Open"]), float(df.iloc[entry_pos]["Open"]), places=2)

    def test_no_bool_invert_deprecation_warning(self):
        closes = [100.0 + (i % 5) * 0.2 for i in range(60)]
        df = _make_ohlcv(closes)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            out = bbkc.compute_bb_kc_squeeze(df)
        self.assertEqual(out["squeeze_on"].dtype, bool)
        bitwise_warns = [w for w in caught if "Bitwise inversion" in str(w.message)]
        self.assertEqual(len(bitwise_warns), 0)


if __name__ == "__main__":
    unittest.main()
