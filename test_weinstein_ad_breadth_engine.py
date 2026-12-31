import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import dual_30w_sma_gatekeeper_engine
import fo_stocks
import weinstein_ad_breadth_engine


def _make_synthetic_ad_dataset(n_days: int = 120, diverge_tail: bool = False):
    dates = pd.bdate_range("2026-01-01", periods=n_days)
    # 10 synthetic tickers so advances/declines sum deterministically
    tickers = [f"STK{i}" for i in range(10)]
    rows = []
    # Phase 1: first 60 days bearish (3 adv, 7 dec => net_ad = -4)
    # Phase 2: next 40 days bullish (8 adv, 2 dec => net_ad = +6) so mom_idx crosses zero -> BULL_CROSS
    # Phase 3: last 20 days either healthy or bearish divergence (2 adv, 8 dec while Nifty keeps climbing)
    for t_idx, sym in enumerate(tickers):
        price = 100.0 + t_idx
        for d_idx, dt in enumerate(dates):
            if d_idx > 0:
                if d_idx < 60:
                    up = t_idx < 3
                elif d_idx < 100:
                    up = t_idx < 8
                else:
                    up = (t_idx < 2) if diverge_tail else (t_idx < 8)
                price = round(price * (1.01 if up else 0.99), 4)
            rows.append({"date": dt, "ticker": sym, "close": price})

    stocks_df = pd.DataFrame(rows)

    nifty_closes = []
    n_px = 24000.0
    for d_idx in range(n_days):
        if d_idx < 60:
            n_px *= 0.999
        else:
            n_px *= 1.003
        nifty_closes.append(round(n_px, 2))
    nifty_df = pd.DataFrame(
        {
            "date": dates,
            "open": [c * 0.998 for c in nifty_closes],
            "high": [c * 1.004 for c in nifty_closes],
            "low": [c * 0.995 for c in nifty_closes],
            "close": nifty_closes,
        }
    )
    return stocks_df, nifty_df


class TestWeinsteinADBreadthEngine(unittest.TestCase):
    def test_metrics_zero_cross_and_bearish_divergence(self):
        stocks_healthy, nifty_healthy = _make_synthetic_ad_dataset(n_days=120, diverge_tail=False)
        res_h = weinstein_ad_breadth_engine.compute_weinstein_ad_metrics(stocks_healthy, nifty_healthy)
        self.assertFalse(res_h.empty)
        self.assertEqual(len(res_h), 119)  # bootstrap day dropped when obs_count == 0
        # min_periods=50 -> first 49 rows have NaN weinstein_mom_idx, row index 49 onwards populated
        self.assertTrue(res_h["weinstein_mom_idx"].iloc[:49].isna().all())
        self.assertTrue(res_h["weinstein_mom_idx"].iloc[49:].notna().all())
        self.assertIn("BULL_CROSS", res_h["mom_zero_cross"].tolist())
        self.assertFalse(bool(res_h["bearish_ad_divergence"].iloc[-1]))

        sum_h = weinstein_ad_breadth_engine.extract_ad_breadth_summary(res_h)
        self.assertTrue(sum_h["ad_available"])
        self.assertGreater(sum_h["weinstein_mom_idx"], 0.0)
        self.assertEqual(sum_h["ad_regime"], "Healthy Bull")
        self.assertFalse(sum_h["auto_enable_s3_override"])
        self.assertFalse(sum_h["raise_long_min_80"])

        # Divergence case: Nifty hits 20D high while F&O AD line sells off below 98% of 20D high
        stocks_div, nifty_div = _make_synthetic_ad_dataset(n_days=120, diverge_tail=True)
        res_d = weinstein_ad_breadth_engine.compute_weinstein_ad_metrics(stocks_div, nifty_div)
        self.assertTrue(bool(res_d["bearish_ad_divergence"].iloc[-1]))
        sum_d = weinstein_ad_breadth_engine.extract_ad_breadth_summary(res_d)
        self.assertTrue(sum_d["auto_enable_s3_override"])
        self.assertIn("Divergence", sum_d["ad_regime"])

    def test_atomic_parquet_and_strict_fo_universe_filter(self):
        fno_syms = sorted(fo_stocks.get_fo_universe())[:4]
        dates = pd.bdate_range("2026-04-01", periods=70)
        daily_cache = {}
        for idx, sym in enumerate(fno_syms):
            closes = [100.0 + i * (1.0 if idx < 3 else -0.5) for i in range(len(dates))]
            daily_cache[sym] = pd.DataFrame(
                {
                    "Open": closes,
                    "High": [c + 1.0 for c in closes],
                    "Low": [c - 1.0 for c in closes],
                    "Close": closes,
                    "Volume": [100000] * len(dates),
                },
                index=dates,
            )
        # Non-F&O symbol must be filtered out strictly
        daily_cache["NOT_AN_FNO_STOCK"] = pd.DataFrame(
            {
                "Open": [50.0] * len(dates),
                "High": [51.0] * len(dates),
                "Low": [49.0] * len(dates),
                "Close": [50.0 - i * 0.5 for i in range(len(dates))],
                "Volume": [100000] * len(dates),
            },
            index=dates,
        )
        nifty_df = pd.DataFrame(
            {
                "date": dates,
                "open": [24000.0 + i * 10 for i in range(len(dates))],
                "high": [24020.0 + i * 10 for i in range(len(dates))],
                "low": [23980.0 + i * 10 for i in range(len(dates))],
                "close": [24010.0 + i * 10 for i in range(len(dates))],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_pq = Path(tmpdir) / "market_breadth_ad.parquet"
            empty_daily_pq = Path(tmpdir) / "empty_daily.parquet"
            ad_df, ad_sum = weinstein_ad_breadth_engine.build_and_save_market_breadth_ad(
                universe_symbols=None,  # defaults strictly to get_fo_universe()
                daily_cache=daily_cache,
                nifty_df=nifty_df,
                daily_parquet_path=empty_daily_pq,
                output_path=out_pq,
            )
            self.assertTrue(out_pq.exists())
            self.assertEqual(ad_sum["advances"], 3)
            self.assertEqual(ad_sum["declines"], 1)  # NOT_AN_FNO_STOCK excluded!
            loaded = weinstein_ad_breadth_engine.load_market_breadth_ad(out_pq)
            self.assertEqual(len(loaded), len(ad_df))

    def test_merge_stage0_throttle_rules(self):
        base_mb = {"fno_breadth_pct": 58.0, "regime": "NEUTRAL_SELECTIVE", "min_long_confluence_score": 70}
        bear_sum = {
            "ad_available": True,
            "weinstein_mom_idx": -14.2,
            "ad_osc_10_30": -6.5,
            "mom_zero_cross": "BEAR_CROSS",
            "bearish_ad_divergence": True,
            "ad_regime": "Bearish Regime + Divergence",
            "auto_enable_s3_override": True,
            "raise_long_min_80": True,
            "prioritize_shorts": True,
        }
        merged = weinstein_ad_breadth_engine.merge_ad_breadth_into_market_breadth(base_mb, bear_sum)
        self.assertEqual(merged["min_long_confluence_score"], 80)
        self.assertTrue(merged["bearish_ad_divergence"])
        self.assertTrue(merged["auto_enable_s3_override"])
        self.assertAlmostEqual(merged["weinstein_mom_idx"], -14.2, places=2)

    def test_3row_market_pulse_figure_structure(self):
        stocks_div, nifty_div = _make_synthetic_ad_dataset(n_days=90, diverge_tail=True)
        ad_df = weinstein_ad_breadth_engine.compute_weinstein_ad_metrics(stocks_div, nifty_div)
        fig = weinstein_ad_breadth_engine.build_market_pulse_3row_figure(ad_df, nifty_ohlc=nifty_div, lookback_days=250)
        trace_types = [type(tr).__name__ for tr in fig.data]
        self.assertIn("Candlestick", trace_types)
        self.assertIn("Scatter", trace_types)
        self.assertIn("Bar", trace_types)
        # Bearish divergence shading (vrect) and 0.0 hline both add layout shapes
        self.assertTrue(len(getattr(fig.layout, "shapes", []) or []) >= 2)

    def test_apptest_header_pill_and_confluence_throttle_ui(self):
        def _pill_app():
            import dual_30w_sma_gatekeeper_engine as gk

            gk.render_live_breadth_throttle_pill(
                {
                    "fno_breadth_pct": 54.0,
                    "above_30w": 121,
                    "total_evaluated": 224,
                    "regime": "NEUTRAL_SELECTIVE",
                    "regime_label": "Selective longs / standard sizing",
                    "ad_available": True,
                    "weinstein_mom_idx": -11.4,
                    "ad_osc_10_30": -4.2,
                    "bearish_ad_divergence": True,
                    "ad_regime": "Bearish Regime + Divergence",
                },
                override_key="test_override_key",
            )

        at_pill = AppTest.from_function(_pill_app)
        at_pill.run()
        self.assertFalse(at_pill.exception, f"Header pill raised: {at_pill.exception}")
        md_blob = "\n".join(m.value for m in at_pill.markdown)
        self.assertIn("A/D Mom (200D):", md_blob)
        self.assertIn("A/D Divergence", md_blob)
        self.assertNotIn("\n            </div>", md_blob)

        def _pill_no_ad_app():
            import dual_30w_sma_gatekeeper_engine as gk

            gk.render_live_breadth_throttle_pill(
                {
                    "fno_breadth_pct": 70.0,
                    "above_30w_count": 21,
                    "valid_count": 30,
                    "breadth_regime": "RISK_ON_FULL_SIZE",
                },
                override_key="test_override_no_ad",
            )

        at_no_ad = AppTest.from_function(_pill_no_ad_app)
        at_no_ad.run()
        self.assertFalse(at_no_ad.exception, f"No-AD pill raised: {at_no_ad.exception}")
        no_ad_md = "\n".join(m.value for m in at_no_ad.markdown)
        self.assertIn("70.0% (Risk-On)", no_ad_md)
        self.assertNotIn("\n                </div>", no_ad_md)

        def _confluence_bear_app():
            import pandas as pd
            import tabs.confluence_screener as cs

            snap = pd.DataFrame(
                [
                    {
                        "Symbol": "TESTBEAR",
                        "Company": "Test Bear",
                        "Sector": "NIFTY_IT",
                        "Close / LTP": 500.0,
                        "Playbook_Tag": "S3_CLIMAX_50EMA_BREAK",
                        "Setup_Direction": "SHORT",
                        "Confluence_Score": 84.0,
                        "Primary_Trigger": "50 EMA Breakdown",
                        "Entry_Price": 499.0,
                        "Stop_Loss": 520.0,
                        "Target_1": 460.0,
                        "Risk_Reward": 1.86,
                    }
                ]
            )
            cs.render_confluence_screener_tab(
                snapshot_df=snap,
                market_breadth_pct=42.0,
                load_ohlcv_fn=lambda sym: None,
                ad_breadth_summary={
                    "ad_available": True,
                    "weinstein_mom_idx": -12.5,
                    "ad_osc_10_30": -5.0,
                    "bearish_ad_divergence": True,
                    "ad_regime": "Bearish Regime + Divergence",
                    "auto_enable_s3_override": True,
                    "raise_long_min_80": True,
                    "prioritize_shorts": True,
                },
            )

        at_conf = AppTest.from_function(_confluence_bear_app)
        at_conf.run()
        self.assertFalse(at_conf.exception, f"Confluence tab raised: {at_conf.exception}")
        self.assertEqual(at_conf.session_state["conf_min_score"], 80)
        self.assertTrue(at_conf.session_state["conf_allow_s3_override"])


if __name__ == "__main__":
    unittest.main()
