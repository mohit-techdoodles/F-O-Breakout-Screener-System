import unittest

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import darvas_box_engine as dbe
import screener_v2_engine as sv2


def _make_box_sequence(confirm_bars=3):
    """
    Constructs synthetic bars explicitly exercising:
      - SEEK_TOP lock after `confirm_bars` non-breaching highs
      - SEEK_BOT lock after `confirm_bars` non-breaching lows
      - INSIDE_BOX / coiling near top
      - Volume-validated BREAKOUT (Close > Box_Top, Vol >= 1.5 * SMA20)
      - Low-volume BREAKDOWN (Close < Box_Bottom, Vol < 1.5 * SMA20) -> BREAKDOWN_LOW_VOL
    """
    rows = []
    # Bars 0..24 warm up Volume SMA(20) cleanly at ~1000
    for i in range(25):
        rows.append((100.0, 102.0, 99.0, 100.5, 1000.0))

    # Bar 25: new peak top_cand = 110.0
    rows.append((105.0, 110.0, 104.0, 108.0, 1000.0))
    # Bars 26, 27, 28 (3 consecutive bars <= 110.0 -> SEEK_TOP locks Box_Top = 110.0 at bar 28 -> SEEK_BOT starts with bot_cand = 105.0)
    rows.append((107.0, 109.5, 106.0, 107.5, 1000.0))
    rows.append((107.0, 109.0, 105.5, 107.0, 1000.0))
    rows.append((106.0, 108.5, 105.0, 106.5, 1000.0))
    # Bars 29, 30, 31: lows >= 105.0 (3 consecutive bars fail to breach 105.0 -> LOCKED at bar 31!)
    rows.append((106.5, 108.8, 105.2, 107.0, 1000.0))
    rows.append((107.0, 109.0, 105.5, 108.0, 1000.0))
    rows.append((108.0, 109.5, 105.8, 109.0, 1000.0))  # Bar 31: LOCKED! dist_to_top = (110-109)/109 = 0.92% <= 1.5% (COILING!)
    # Bar 32: INSIDE_BOX close 108.9 -> coiling
    rows.append((108.8, 109.6, 106.0, 108.9, 1000.0))
    # Bar 33: Volume breakout Close=112.0 > 110.0, Volume=2500 (>= 1.5 * ~1000) -> BREAKOUT
    rows.append((109.2, 112.5, 109.0, 112.0, 2500.0))

    idx = pd.date_range("2026-01-01", periods=len(rows), freq="B")
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=idx)


class TestDarvasBoxEngine(unittest.TestCase):
    def test_zero_lookahead_non_repainting_state_machine_and_metrics(self):
        df = _make_box_sequence(confirm_bars=3)
        out = dbe.compute_darvas_box(df, confirm_bars=3, vol_mult=1.5, max_box_height_pct=8.0)

        # Bar 25 broke out above the warm-up box [99, 102] and started forming a new box [105, 110].
        # While bars 26..30 are in SEEK_TOP / SEEK_BOT, darvas_top and darvas_bottom MUST remain NaN (zero look-ahead).
        self.assertTrue(out["darvas_top"].iloc[26:31].isna().all())
        self.assertTrue(out["darvas_bottom"].iloc[26:31].isna().all())
        self.assertTrue((out["darvas_state"].iloc[26:31] == "FORMING").all())

        # On bar 31 (lock bar) & bar 32 (inside box): box boundaries 110.0 / 105.0, tight <= 8%, coiling <= 1.5%
        self.assertEqual(out["darvas_top"].iloc[31], 110.0)
        self.assertEqual(out["darvas_bottom"].iloc[31], 105.0)
        self.assertEqual(out["darvas_state"].iloc[31], "INSIDE_BOX")
        self.assertAlmostEqual(out["darvas_height_pct"].iloc[31], round((110.0 - 105.0) / 105.0 * 100.0, 2), places=2)
        self.assertTrue(bool(out["darvas_tight_ok"].iloc[31]))
        self.assertTrue(bool(out["darvas_coiling"].iloc[31]))

        # Non-repainting proof: truncating future bars after bar 31 gives identical values on bar 31
        prefix = dbe.compute_darvas_box(df.iloc[:32], confirm_bars=3, vol_mult=1.5, max_box_height_pct=8.0)
        self.assertEqual(prefix["darvas_top"].iloc[31], out["darvas_top"].iloc[31])
        self.assertEqual(prefix["darvas_bottom"].iloc[31], out["darvas_bottom"].iloc[31])
        self.assertEqual(prefix["darvas_state"].iloc[31], out["darvas_state"].iloc[31])

        # Bar 33: high-volume BREAKOUT + Fibonacci 1.272 & 1.618 targets + SL=105.0
        self.assertEqual(out["darvas_state"].iloc[33], "BREAKOUT")
        self.assertEqual(out["darvas_sl"].iloc[33], 105.0)
        self.assertAlmostEqual(out["darvas_t1_1272"].iloc[33], round(105.0 + 1.272 * 5.0, 2), places=2)
        self.assertAlmostEqual(out["darvas_t2_1618"].iloc[33], round(105.0 + 1.618 * 5.0, 2), places=2)

    def test_low_volume_breakout_and_bearish_breakdown_variants(self):
        df = _make_box_sequence(confirm_bars=3)
        # Low-volume breakout on bar 33 -> BREAKOUT_LOW_VOL
        df_lv = df.copy()
        df_lv.iloc[33, df_lv.columns.get_loc("Volume")] = 800.0
        out_lv = dbe.compute_darvas_box(df_lv, confirm_bars=3, vol_mult=1.5)
        self.assertEqual(out_lv["darvas_state"].iloc[33], "BREAKOUT_LOW_VOL")

        # High-volume breakdown below 105.0 -> BREAKDOWN + SL=110.0
        df_bd = df.copy()
        df_bd.iloc[33, df_bd.columns.get_loc("Open")] = 105.5
        df_bd.iloc[33, df_bd.columns.get_loc("High")] = 106.0
        df_bd.iloc[33, df_bd.columns.get_loc("Low")] = 102.0
        df_bd.iloc[33, df_bd.columns.get_loc("Close")] = 103.0
        df_bd.iloc[33, df_bd.columns.get_loc("Volume")] = 2500.0
        out_bd = dbe.compute_darvas_box(df_bd, confirm_bars=3, vol_mult=1.5)
        self.assertEqual(out_bd["darvas_state"].iloc[33], "BREAKDOWN")
        self.assertEqual(out_bd["darvas_sl"].iloc[33], 110.0)

    def test_multi_timeframe_confluence_and_plotly_overlay(self):
        df_daily = _make_box_sequence(confirm_bars=3)
        idx_15m = pd.date_range("2026-12-15 09:15", periods=40, freq="15min")
        df_intra = pd.DataFrame({
            "Open": np.linspace(108.0, 111.0, 40),
            "High": np.linspace(109.0, 112.0, 40),
            "Low": np.linspace(107.0, 110.0, 40),
            "Close": np.linspace(108.5, 111.5, 40),
            "Volume": np.full(40, 5000.0),
        }, index=idx_15m)

        res = dbe.evaluate_darvas_multi_timeframe(
            df_intra=df_intra,
            df_daily=df_daily,
            ltp=112.0,
            h52=114.0,
            pd_vah=110.2,
            curr_w_vah=110.0,
            bb_kc_dot_d="GREY",
        )
        self.assertEqual(res["darvas_state_d"], "BREAKOUT")
        self.assertTrue(res["darvas_any_breakout"])
        self.assertTrue(res["darvas_conf_bbkc"])
        self.assertTrue(res["darvas_conf_52w"])
        self.assertTrue(res["darvas_conf_mz"])
        self.assertEqual(res["darvas_confluence_count"], 3)

        df_annot = pd.DataFrame([{
            "Symbol": "TEST",
            "Sector_Quadrant": "Leading",
            "Darvas_State_D": "BREAKOUT",
            "Darvas_Any_Breakout": True,
            "Darvas_Any_Breakdown": False,
        }])
        sec_df = dbe.annotate_darvas_sector_confluence(df_annot)
        self.assertTrue(bool(sec_df["Darvas_Sector_Aligned"].iloc[0]))

        # Plotly overlay attaches two line_shape="hv" scatter traces
        out_d = dbe.compute_darvas_box(df_daily)
        fig = go.Figure()
        dbe.add_darvas_overlay(fig, out_d, row=None, col=None)
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(fig.data[0].name, "Darvas Top")
        self.assertEqual(fig.data[1].name, "Darvas Bottom")
        self.assertEqual(fig.data[0].line.shape, "hv")
        self.assertEqual(fig.data[1].fill, "tonexty")

    def test_zero_lookahead_backtest_and_screener_v2_filter(self):
        df = _make_box_sequence(confirm_bars=3)
        # Append continuation bars after bar 33 breakout so bar 34 (t+1 Open) enters and hits target
        extra = pd.DataFrame([
            (112.2, 115.0, 111.5, 114.5, 1200.0),
            (114.5, 118.5, 114.0, 118.0, 1200.0),
        ], columns=["Open", "High", "Low", "Close", "Volume"], index=pd.date_range("2026-02-20", periods=2, freq="B"))
        bt_df = pd.concat([df, extra])
        bt_res = dbe.backtest_darvas_box_zero_lookahead(bt_df, confirm_bars=3, vol_mult=1.5, max_box_height_pct=8.0)
        self.assertGreaterEqual(bt_res["metrics"]["total_trades"], 1)
        first_trade = bt_res["trades_df"].iloc[0]
        self.assertEqual(first_trade["Direction"], "LONG")
        self.assertEqual(first_trade["Entry_Open"], 112.2)

        # Verify apply_screener_v2_filters supports darvas_filter
        sample_univ = pd.DataFrame([
            {
                "Symbol": "A", "LTP": 110.0, "52W_High": 112.0, "52W_Low": 80.0,
                "Dist_52W_High%": -1.79, "Dist_52W_Low%": 37.5,
                "PD_VAH": 105.0, "PD_VAL": 95.0, "MTF_Bullish": True, "MTF_Bearish": False,
                "Opt_A_Bull": True, "Opt_A_Bear": False, "Opt_B_Bull": False, "Opt_B_Bear": False,
                "Opt_C_Bull": False, "Opt_C_Bear": False, "Is_RVOL_Valid": True, "Is_High_Delivery": True,
                "OI_Buildup": "Long Buildup", "PCR": 1.0, "Has_Forward_Setup": False,
                "Setup_Narrow_CPR": False, "Setup_Vol_Squeeze": False, "Setup_Cam_Align": False,
                "Darvas_Any_Breakout": True, "Darvas_Any_Breakdown": False, "Darvas_Any_Coiling": False,
            },
            {
                "Symbol": "B", "LTP": 90.0, "52W_High": 120.0, "52W_Low": 88.0,
                "Dist_52W_High%": -25.0, "Dist_52W_Low%": 2.27,
                "PD_VAH": 105.0, "PD_VAL": 95.0, "MTF_Bullish": False, "MTF_Bearish": True,
                "Opt_A_Bull": False, "Opt_A_Bear": True, "Opt_B_Bull": False, "Opt_B_Bear": False,
                "Opt_C_Bull": False, "Opt_C_Bear": False, "Is_RVOL_Valid": True, "Is_High_Delivery": True,
                "OI_Buildup": "Short Buildup", "PCR": 1.0, "Has_Forward_Setup": False,
                "Setup_Narrow_CPR": False, "Setup_Vol_Squeeze": False, "Setup_Cam_Align": False,
                "Darvas_Any_Breakout": False, "Darvas_Any_Breakdown": False, "Darvas_Any_Coiling": True,
            },
        ])
        all_brk, _, _, meta = sv2.apply_screener_v2_filters(sample_univ, bypass_52w_proximity=True, darvas_filter="BREAKOUT")
        self.assertEqual(all_brk["Symbol"].tolist(), ["A"])
        self.assertEqual(meta["darvas_breakout_count"], 1)
        self.assertEqual(meta["darvas_coiling_count"], 1)


if __name__ == "__main__":
    unittest.main()
