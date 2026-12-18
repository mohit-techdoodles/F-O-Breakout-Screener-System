"""Unit tests for Stage 3: 52W High -> 50 EMA Breakdown Short & Backtest Engine."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import fno_derivatives_risk_layer as risk
import master_confluence_dedup as mcd
import screener_v2_engine as sv2
import stage3_52w_high_50ema_short_engine as s3


def _build_stage3_dataset(
    total_bars: int = 220,
    peak_offset_bars_from_break: int = 25,
    steep_slope: bool = False,
    big_drop: bool = False,
    add_retest: bool = True,
    retest_same_bar_sl_and_target: bool = False,
) -> pd.DataFrame:
    """Create deterministic Daily OHLCV data testing all Stage 3 & backtest rules."""
    dates = pd.date_range("2025-06-01", periods=total_bars, freq="B")
    opens = np.full(total_bars, 100.0)
    highs = np.full(total_bars, 101.0)
    lows = np.full(total_bars, 99.0)
    closes = np.full(total_bars, 100.0)
    vols = np.full(total_bars, 1000.0)

    break_idx = 185
    peak_idx = break_idx - peak_offset_bars_from_break

    # 1. Steady climb above EMA_50 up to peak_idx
    for i in range(0, peak_idx + 1):
        c = 80.0 + (40.0 * (i / max(1, peak_idx)))
        opens[i] = c - 0.5
        closes[i] = c
        highs[i] = c + 1.0
        lows[i] = c - 1.0

    # Peak candle hits clear 252-day High (or higher spike if testing recency)
    highs[peak_idx] = 140.0
    closes[peak_idx] = 135.0 if steep_slope else 128.0
    opens[peak_idx] = closes[peak_idx] - 1.0

    # 2. Consolidation above EMA_50 between peak_idx+1 and break_idx-1 (>=15 of 20 bars > EMA_50)
    for i in range(peak_idx + 1, break_idx):
        if steep_slope:
            # Rally strongly over last 12 bars before break so 10d EMA_50 slope > 2.5%
            c = 128.0 + max(0, i - (break_idx - 15)) * 2.0
        else:
            c = 122.0 - 0.1 * (i - peak_idx)
        opens[i] = c - 0.4
        closes[i] = c
        highs[i] = min(139.0, c + 1.0)
        lows[i] = c - 1.0

    # 3. Compute exact EMA_50 just prior to break_idx so break candle sets clean transition
    pre_series = pd.Series(closes[:break_idx]).ewm(span=50, adjust=False).mean()
    ema50_prev = float(pre_series.iloc[-1])

    # Ensure break_idx-1 closed >= EMA_50
    closes[break_idx - 1] = ema50_prev + 0.8
    opens[break_idx - 1] = ema50_prev + 0.2
    highs[break_idx - 1] = closes[break_idx - 1] + 0.5
    lows[break_idx - 1] = opens[break_idx - 1] - 0.5

    # Break candle at break_idx: Crosses strictly below EMA_50, bottom 30% close, >=1.5x vol
    if big_drop:
        # > 5% drop single session -> triggers guardrail skip for Mode A
        c_brk = closes[break_idx - 1] * 0.935
    else:
        c_brk = ema50_prev - 2.0
    opens[break_idx] = ema50_prev + 0.5
    highs[break_idx] = ema50_prev + 1.0
    lows[break_idx] = c_brk - 0.2
    closes[break_idx] = c_brk
    vols[break_idx] = 2600.0  # > 1.5 * 1000

    # Post-breakdown bars
    # Keep bar break_idx+1 open clean for Mode A entry at t+1 Open, and add Mode B retest at break_idx+2
    for i in range(break_idx + 1, total_bars):
        opens[i] = closes[break_idx] - 0.5
        closes[i] = closes[break_idx] - 2.0 - 0.3 * (i - break_idx)
        highs[i] = opens[i] + 0.4
        lows[i] = closes[i] - 0.4

    if add_retest:
        # Bar break_idx+2: Mode B Kiss-of-Death Retest (High >= EMA_50 * 0.995, Close < EMA_50, Close < Open)
        rb = break_idx + 2
        opens[rb] = ema50_prev - 1.0
        highs[rb] = ema50_prev * 0.998
        closes[rb] = ema50_prev - 2.2
        lows[rb] = closes[rb] - 0.3
        # Keep next bar Open lower than retest Close
        opens[rb + 1] = closes[rb] - 0.4

    if retest_same_bar_sl_and_target:
        # On break_idx+1 (Mode A entry bar), hit BOTH High >= SL AND Low <= Target -> must log SL!
        eb = break_idx + 1
        highs[eb] = 160.0
        lows[eb] = 50.0
        closes[eb] = 90.0

    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )


class Stage3ShortEngineTests(unittest.TestCase):
    def test_scan_filters_recency_bear_trap_guardrails_and_option1_retest(self):
        # 1. Valid Mode A immediate breakdown + Mode B retest
        df_ok = _build_stage3_dataset(peak_offset_bars_from_break=25, add_retest=True)
        res_ok = s3.scan_52w_high_50ema_short(df_ok)
        self.assertTrue(bool(res_ok["fresh_50ema_breakdown"].iloc[185]))
        self.assertTrue(bool(res_ok["retest_50ema_short"].iloc[187]))

        # 2. Recency out of [15, 45] (e.g. peak 5 bars ago -> shakeout skip)
        df_too_recent = _build_stage3_dataset(peak_offset_bars_from_break=5, add_retest=False)
        res_recent = s3.scan_52w_high_50ema_short(df_too_recent)
        self.assertFalse(bool(res_recent["fresh_50ema_breakdown"].iloc[185]))
        self.assertFalse(bool(res_recent["raw_50ema_breakdown"].iloc[185]))

        # 3. Overextended >5% single-session drop skips Mode A, but Option 1 Mode B still catches retest!
        df_big_drop = _build_stage3_dataset(peak_offset_bars_from_break=25, big_drop=True, add_retest=True)
        res_drop = s3.scan_52w_high_50ema_short(df_big_drop)
        self.assertFalse(bool(res_drop["fresh_50ema_breakdown"].iloc[185]))
        self.assertTrue(bool(res_drop["mode_a_wait_retest"].iloc[185]))
        self.assertTrue(bool(res_drop["retest_50ema_short"].iloc[187]))

        # Option 2 flag (retest_after_fresh_only=True) ignores Mode B when Mode A skipped
        res_drop_strict = s3.scan_52w_high_50ema_short(df_big_drop, retest_after_fresh_only=True)
        self.assertFalse(bool(res_drop_strict["retest_50ema_short"].iloc[187]))

        # 4. Steeply rising 50 EMA (>2.5% slope) skips Mode A immediate entry
        df_steep = _build_stage3_dataset(peak_offset_bars_from_break=25, steep_slope=True, add_retest=True)
        res_steep = s3.scan_52w_high_50ema_short(df_steep)
        self.assertFalse(bool(res_steep["fresh_50ema_breakdown"].iloc[185]))

    def test_backtest_slippage_conservative_intrabar_order_and_schema(self):
        # 1. Conservative intrabar check: SL hit evaluated BEFORE Target hit on same daily bar
        df_same = _build_stage3_dataset(retest_same_bar_sl_and_target=True)
        bt_same = s3.backtest_50ema_short_modes(df_same, symbol_name="TEST_SL")
        mode_a_same = bt_same["mode_a_trades"]
        self.assertFalse(mode_a_same.empty)
        self.assertEqual(mode_a_same.iloc[0]["Exit_Reason"], "SL")

        # 2. Winning trade fills strictly at t+1 Open * (1 - 0.001) and populates Section 5 comparison schema
        df_win = _build_stage3_dataset(retest_same_bar_sl_and_target=False, add_retest=True)
        bt_win = s3.backtest_50ema_short_modes({"TESTWIN": df_win}, max_hold_days=20)
        comp = bt_win["comparison_df"]
        self.assertEqual(len(comp), 7)
        self.assertIn("Total Trades", comp["Performance Metric"].tolist())
        self.assertIn("Exit Split (Target / SL / Time)", comp["Performance Metric"].tolist())
        self.assertGreaterEqual(bt_win["mode_a_metrics"]["total_trades"], 1)
        first_entry = float(bt_win["mode_a_trades"].iloc[0]["Entry_Price"])
        expected_entry = round(float(df_win["Open"].iloc[186]) * 0.999, 2)
        self.assertAlmostEqual(first_entry, expected_entry, places=2)

    def test_parquet_roundtrip_and_section6_risk_confluence_integration(self):
        df_ok = _build_stage3_dataset(add_retest=True)
        snap = s3.evaluate_stage3_snapshot(df_ok.iloc[:186])
        self.assertTrue(snap["stage3_active"])
        self.assertEqual(snap["stage3_mode"], "MODE_A_IMMEDIATE")
        self.assertGreater(snap["stage3_sl"], snap["stage3_entry"])
        self.assertLess(snap["stage3_t1"], snap["stage3_entry"])

        # Parquet cache roundtrip in data/1d/{SYM}.parquet (must load without calling yfinance when >= 400 recent bars)
        with tempfile.TemporaryDirectory() as tmpdir:
            pq_dir = Path(tmpdir)
            recent_dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=450)
            df_pq = pd.DataFrame(
                {
                    "Open": np.full(450, 100.0),
                    "High": np.full(450, 102.0),
                    "Low": np.full(450, 99.0),
                    "Close": np.full(450, 101.0),
                    "Volume": np.full(450, 1500.0),
                },
                index=recent_dates,
            )
            df_pq.to_parquet(pq_dir / "INFY.parquet")
            with patch("stage3_52w_high_50ema_short_engine.yf.download") as mock_yf:
                loaded = s3.fetch_or_load_5y_daily_parquet(["INFY"], parquet_dir=pq_dir, save_parquet=False)
                mock_yf.assert_not_called()
            self.assertIn("INFY", loaded)
            self.assertEqual(len(loaded["INFY"]), 450)

        # Section 6: Sector Rotation (<40% breadth) + Darvas Breakdown + BBKC Bear Fire + 8-day rollover F&O Risk
        univ_df = pd.DataFrame([{
            "Symbol": "INFY",
            "LTP": snap["stage3_entry"],
            "Chg%": -2.4,
            "Sector_Quadrant": "Lagging",
            "Sector_Breadth%": 32.0,
            "Darvas_Any_Breakdown": True,
            "Darvas_State_D": "BREAKDOWN",
            "BB_KC_Alert_D": "BEAR_SQUEEZE_FIRE",
            "BB_KC_Dot_D": "GREY",
            "BB_KC_Mom_Color_D": "BRIGHT_RED",
            "OI_Buildup": "Short Buildup",
            "Stage3_Active": True,
            "Stage3_Mode_A": True,
            "Stage3_Mode_B": False,
            "Stage3_Wait_Retest": False,
            "Stage3_Mode": "MODE_A_IMMEDIATE",
            "Stage3_Entry": snap["stage3_entry"],
            "Stage3_SL": snap["stage3_sl"],
            "Stage3_T1": snap["stage3_t1"],
            "Stage3_T2": snap["stage3_t2"],
            "Sizing_Status": "OK",
        }])
        annot = s3.annotate_stage3_confluence_and_risk(
            univ_df,
            ban_list=set(),
            lot_sizes={"INFY": 250},
            trading_days_to_expiry=6,  # <= 8 days triggers NEXT_MONTH rollover guard!
            max_risk_inr=50000.0,
            rollover_days=8,
        )
        self.assertTrue(bool(annot["Stage3_Sector_Aligned"].iloc[0]))
        self.assertTrue(bool(annot["Stage3_Conf_Darvas"].iloc[0]))
        self.assertTrue(bool(annot["Stage3_Conf_BBKC"].iloc[0]))
        self.assertEqual(float(annot["Stage3_Confluence_Bonus"].iloc[0]), 35.0)
        self.assertEqual(str(annot["Stage3_Contract_Series"].iloc[0]), "NEXT_MONTH")
        self.assertGreaterEqual(int(annot["Stage3_Recommended_Lots"].iloc[0]), 1)

        # Verify Screener V2 filter + Master Confluence enrichment integration
        enriched = risk.enrich_screener_v2_with_risk_layer(
            annot,
            daily_cache={"INFY": df_ok},
            ban_list=set(),
            lot_sizes={"INFY": 250},
            trading_days_to_expiry=6,
        )
        master_df = mcd.enrich_master_confluence_df(enriched)
        self.assertEqual(master_df["Master_Direction"].iloc[0], "SHORT")
        self.assertEqual(int(master_df["Master_Confluence_Score"].iloc[0]), 65)

        # Verify apply_screener_v2_filters stage3_filter
        sv2_row = pd.DataFrame([{
            "Symbol": "INFY", "LTP": 115.0, "52W_High": 140.0, "52W_Low": 80.0,
            "Dist_52W_High%": -17.8, "Dist_52W_Low%": 43.7, "PD_VAH": 120.0, "PD_VAL": 116.0,
            "MTF_Bullish": False, "MTF_Bearish": True, "Opt_A_Bull": False, "Opt_A_Bear": True,
            "Opt_B_Bull": False, "Opt_B_Bear": False, "Opt_C_Bull": False, "Opt_C_Bear": False,
            "Is_RVOL_Valid": True, "Is_High_Delivery": True, "OI_Buildup": "Short Buildup",
            "PCR": 0.9, "Has_Forward_Setup": False, "Setup_Narrow_CPR": False,
            "Setup_Vol_Squeeze": False, "Setup_Cam_Align": False,
            "Stage3_Active": True, "Stage3_Mode_A": True, "Stage3_Mode_B": False, "Stage3_Wait_Retest": False,
        }])
        filt_s3, _, _, meta_s3 = sv2.apply_screener_v2_filters(sv2_row, bypass_52w_proximity=True, stage3_filter="MODE_A")
        self.assertEqual(filt_s3["Symbol"].tolist(), ["INFY"])
        self.assertEqual(meta_s3["stage3_active_count"], 1)
        self.assertEqual(meta_s3["stage3_mode_a_count"], 1)


if __name__ == "__main__":
    unittest.main()
