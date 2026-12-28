import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import darvas_box_engine as dbe
import dual_30w_sma_gatekeeper_engine as d30w
import fno_derivatives_risk_layer as fnorisk
import parquet_store_engine as pse
import screener_snapshot_worker as ssw


def _make_daily(days: int = 260, start: float = 100.0, step: float = 0.25) -> pd.DataFrame:
    dates = pd.bdate_range("2025-11-01", periods=days)
    close = start + np.arange(days, dtype=float) * step + np.sin(np.arange(days) * 0.25) * 1.5
    open_p = close - 0.3
    high = np.maximum(open_p, close) + 1.1
    low = np.minimum(open_p, close) - 1.1
    vol = np.full(days, 1_000_000.0)
    return pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def _make_intraday(last_price: float = 165.0) -> pd.DataFrame:
    idx1 = pd.date_range("2026-10-28 09:15", periods=75, freq="5min", tz="Asia/Kolkata")
    idx2 = pd.date_range("2026-10-29 09:15", periods=75, freq="5min", tz="Asia/Kolkata")
    idx = idx1.append(idx2)
    c = np.linspace(last_price - 1.5, last_price, len(idx))
    return pd.DataFrame(
        {
            "Open": c - 0.15,
            "High": c + 0.35,
            "Low": c - 0.35,
            "Close": c,
            "Volume": np.full(len(idx), 50_000.0),
        },
        index=idx,
    )


class TestScreenerV2UiUxPerfBlueprint(unittest.TestCase):
    def test_numba_darvas_state_machine_and_speed(self):
        h = np.linspace(100.0, 150.0, 1260) + np.sin(np.arange(1260)) * 2.0
        l = h - 2.0
        c = h - 0.8
        # Warmup JIT
        top, bot, st_codes = dbe.compute_darvas_state_numba(h, l, c, 3)
        self.assertEqual(len(st_codes), 1260)
        self.assertTrue(set(np.unique(st_codes)).issubset({-2, 0, 1, 2}))
        self.assertTrue(np.any(st_codes == 1))

        t0 = time.perf_counter()
        for _ in range(180):
            dbe.compute_darvas_state_numba(h, l, c, 3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if dbe.HAS_NUMBA:
            self.assertLess(elapsed_ms, 100.0)

        df_box = dbe.compute_darvas_box(_make_daily(days=120), confirm_bars=3)
        self.assertIn("darvas_state", df_box.columns)
        self.assertTrue(df_box["darvas_state"].isin({"FORMING", "INSIDE_BOX", "BREAKOUT", "BREAKOUT_LOW_VOL", "BREAKDOWN", "BREAKDOWN_LOW_VOL"}).all())

    def test_sorted_multi_ticker_parquet_upsert_and_lazy_polars_duckdb_scans(self):
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "ohlcv_daily.parquet"
            df_infy = _make_daily(days=40, start=1400.0)
            df_tcs = _make_daily(days=40, start=3800.0)

            pse.upsert_ohlcv_parquet({"INFY": df_infy.iloc[:30], "TCS": df_tcs.iloc[:30]}, parquet_path=pq_path)
            self.assertTrue(pq_path.exists())

            # Incremental overlapping append + deduplication
            pse.upsert_ohlcv_parquet({"INFY": df_infy.iloc[25:], "TCS": df_tcs.iloc[25:]}, parquet_path=pq_path)
            last_dates = pse.get_last_cached_dates(["INFY", "TCS"], parquet_path=pq_path)
            self.assertEqual(last_dates["INFY"], pd.Timestamp(df_infy.index[-1]))
            self.assertEqual(last_dates["TCS"], pd.Timestamp(df_tcs.index[-1]))

            polars_infy = pse.load_ticker_history_lazy("INFY", parquet_path=pq_path, engine="polars", allow_1d_fallback=False)
            self.assertEqual(len(polars_infy), 40)
            duck_tcs = pse.load_ticker_history_lazy("TCS", parquet_path=pq_path, engine="duckdb", allow_1d_fallback=False)
            self.assertEqual(len(duck_tcs), 40)

            ind = pse.compute_vectorized_indicators_polars(polars_infy)
            for col in ("ema_20", "ema_50", "atr_14", "atr_pct_14", "vol_sma_20"):
                self.assertIn(col, ind.columns)

    def test_snapshot_worker_builds_atomic_snapshot_and_funnel_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp)
            snap_pq = t_dir / "screener_snapshot.parquet"
            meta_js = t_dir / "screener_funnel_meta.json"
            d_multi = t_dir / "ohlcv_daily.parquet"
            i_multi = t_dir / "ohlcv_intraday.parquet"

            d_bull = _make_daily(days=240, start=100.0, step=0.3)
            d_bear = _make_daily(days=240, start=200.0, step=-0.3)
            i_bull = _make_intraday(float(d_bull["Close"].iloc[-1]) + 1.0)
            i_bear = _make_intraday(float(d_bear["Close"].iloc[-1]) - 1.0)

            df_1y = pd.concat({"INFY.NS": d_bull, "SBIN.NS": d_bear, "TATASTEEL.NS": d_bull}, axis=1)
            df_intra = pd.concat({"INFY.NS": i_bull, "SBIN.NS": i_bear, "TATASTEEL.NS": i_bull}, axis=1)
            sec_gates = {
                "NIFTY_IT": {"regime": "BULL", "sma_30w": 120.0, "dist_pct": 8.0, "atr_mult": 1.6, "slope": "RISING", "slope_pct": 0.65, "status_label": "Above (+8.0% | Slope +0.65%)"},
                "NIFTY_PSUBANK": {"regime": "BEAR", "sma_30w": 160.0, "dist_pct": -7.5, "atr_mult": -1.4, "slope": "FALLING", "slope_pct": -0.55, "status_label": "Below (-7.5% | Slope -0.55%)"},
                "NIFTY_METAL": {"regime": "NEUTRAL", "sma_30w": 140.0, "dist_pct": 1.0, "atr_mult": 0.2, "slope": "FLAT", "slope_pct": 0.05, "status_label": "Above (+1.0% | Slope +0.05%)"},
            }
            rot_df = pd.DataFrame([
                {
                    "Sector_Key": "NIFTY_IT", "Sector_Name": "Nifty IT", "Momentum_Rank": 1, "Quadrant": "Leading",
                    "RS_Ratio": 103.5, "RS_Momentum": 102.0, "Rank_Delta": 2, "Breadth_%": 72.0,
                    "Gatekeeper_Status": "OPEN", "Swing_Action": "Prime Longs", "Sector_30W_Regime": "BULL",
                    "Sector_30W_SMA": 120.0, "30W_SMA_Status": "Above (+8.0% | Slope +0.65%)", "Stage0_Matrix_Verdict": "True Stage 2 Uptrend",
                },
                {
                    "Sector_Key": "NIFTY_PSUBANK", "Sector_Name": "Nifty PSU Bank", "Momentum_Rank": 11, "Quadrant": "Lagging",
                    "RS_Ratio": 96.0, "RS_Momentum": 97.5, "Rank_Delta": -2, "Breadth_%": 20.0,
                    "Gatekeeper_Status": "BEAR", "Swing_Action": "Prime Shorts", "Sector_30W_Regime": "BEAR",
                    "Sector_30W_SMA": 160.0, "30W_SMA_Status": "Below (-7.5% | Slope -0.55%)", "Stage0_Matrix_Verdict": "True Stage 4 Downtrend",
                },
            ])

            res = ssw.build_screener_snapshot_once(
                universe_symbols=["INFY", "SBIN", "TATASTEEL"],
                timeframe="5m",
                stage0_primary_regime="Both",
                df_1y_override=df_1y,
                df_intra_override=df_intra,
                df_bench_override=d_bull,
                sector_gates_override=sec_gates,
                rot_summary_override=rot_df,
                snapshot_path=snap_pq,
                meta_path=meta_js,
                daily_multi_path=d_multi,
                intra_multi_path=i_multi,
                persist_ohlcv=True,
            )
            self.assertEqual(res["status"], "OK")
            self.assertEqual(res["rows"], 2)
            self.assertTrue(snap_pq.exists())
            self.assertTrue(meta_js.exists())
            self.assertTrue(d_multi.exists())

            loaded_df, loaded_meta = pse.load_screener_snapshot(parquet_path=snap_pq, meta_path=meta_js)
            self.assertEqual(len(loaded_df), 2)
            self.assertIn("Stock_30W_ATR_Mult", loaded_df.columns)
            self.assertIn("Sector_30W_ATR_Mult", loaded_df.columns)
            self.assertEqual(loaded_meta["funnel_counts"]["total_fno"], 3)
            self.assertEqual(loaded_meta["funnel_counts"]["cleared_sectors"], 2)
            self.assertEqual(loaded_meta["funnel_counts"]["aligned_30w"], 2)
            self.assertEqual(len(loaded_meta["stage0a_excluded"]), 1)
            self.assertEqual(loaded_meta["stage0a_excluded"][0]["Symbol"], "TATASTEEL")
            self.assertEqual(loaded_meta["snapshot_params"]["universe_symbols_count"], 3)
            self.assertEqual(loaded_meta["snapshot_params"]["universe_choice"], "Custom Subset")

    def test_rubber_band_gauge_and_slope_colored_30w_ribbon(self):
        d_full = _make_daily(days=280, start=100.0, step=0.25)
        gate = d30w.check_stage0_stock_gate(
            "INFY",
            d_full,
            sector_gates={"NIFTY_IT": {"regime": "BULL", "sma_30w": 130.0, "dist_pct": 10.0, "atr_mult": 1.8, "slope": "RISING", "slope_pct": 0.7}},
            primary_regime="Both",
            strict_sector_stock_align=True,
        )
        self.assertTrue(np.isfinite(gate["stock_30w_atr_mult"]))
        self.assertEqual(gate["sector_30w_atr_mult"], 1.8)

        fig_rb = d30w.build_rubber_band_gauge_figure(
            stock_atr_mult=gate["stock_30w_atr_mult"],
            sector_atr_mult=gate["sector_30w_atr_mult"],
            stock_label="INFY",
            sector_label="IT",
            stock_dist_pct=gate["stock_30w_dist_pct"],
            sector_dist_pct=gate["sector_30w_dist_pct"],
        )
        self.assertGreaterEqual(len(fig_rb.data), 3)
        self.assertEqual(list(fig_rb.layout.xaxis.range), [-4.55, 4.55])

        fig_chart = go.Figure()
        d_win = d_full.tail(120)
        d30w.add_slope_colored_30w_sma_ribbon(fig_chart, d_full, d_win.index, slope_lookback_weeks=4, slope_threshold_pct=0.25)
        trace_names = [t.name for t in fig_chart.data]
        self.assertTrue(any("Chop Band" in (n or "") for n in trace_names))
        self.assertTrue(any("30W SMA" in (n or "") for n in trace_names))

    def test_breadth_throttle_override_unlocks_longs(self):
        row_df = pd.DataFrame([{
            "Symbol": "INFY",
            "LTP": 1500.0,
            "Stage0_Score_Penalty": 0,
            "Stage0_Size_Cap": 1.0,
            "Weekly_Confirm_Status": "CONFIRMED_BULL",
            "Freshness_Tag": "MID_STAGE",
            "BB_KC_Fire_Any": True,
            "BB_KC_Alert_D": "LONG_FIRE",
            "BB_KC_SL_D": 1460.0,
            "Darvas_Any_Breakout": False,
            "Darvas_State_D": "INSIDE_BOX",
            "Darvas_SL_D": 1470.0,
            "Darvas_T1_D": 1560.0,
            "Darvas_T2_D": 1600.0,
            "Ext_Target_1": 1550.0,
            "Ext_Target_2": 1590.0,
        }])
        breadth_low = {"fno_breadth_pct": 28.0, "min_long_confluence_score": 80.0}
        throttled = fnorisk.enrich_screener_v2_with_risk_layer(
            row_df, daily_cache={}, ban_list=set(), lot_sizes={"INFY": 400},
            trading_days_to_expiry=12, market_breadth_info=breadth_low, override_breadth_throttle=False,
        )
        self.assertFalse(bool(throttled["Actionable"].iloc[0]))
        self.assertEqual(throttled["Sizing_Status"].iloc[0], "BREADTH_THROTTLED_REQ_80")

        overridden = fnorisk.enrich_screener_v2_with_risk_layer(
            row_df, daily_cache={}, ban_list=set(), lot_sizes={"INFY": 400},
            trading_days_to_expiry=12, market_breadth_info=breadth_low, override_breadth_throttle=True,
        )
        self.assertTrue(bool(overridden["Actionable"].iloc[0]))
        self.assertNotEqual(overridden["Sizing_Status"].iloc[0], "BREADTH_THROTTLED_REQ_80")


if __name__ == "__main__":
    unittest.main()
