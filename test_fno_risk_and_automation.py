import datetime
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd

from fno_derivatives_risk_layer import (
    compute_confluence_score_and_plan,
    compute_hvp_252,
    compute_trading_days_to_expiry,
    enrich_fno_risk_layer,
    enrich_screener_v2_with_risk_layer,
    is_nse_trading_day,
    parse_nse_ban_csv,
    parse_nse_lot_sizes_csv,
)
from trade_journal_engine import (
    compute_journal_expectancy_stats,
    init_journal_db,
    list_trade_journal,
    log_trade_setup,
    update_trade_status,
)
from live_automation_workflow import (
    run_combined_scan,
    run_eod_swing_scan,
    run_intraday_ih_scan,
    send_telegram_alert,
)


class TestFnoRiskLayerAndAutomation(unittest.TestCase):
    def test_enrich_fno_risk_layer_spec_rules(self):
        # 1. Ban exclusion
        res_ban = enrich_fno_risk_layer(
            symbol="AMBUJACEM",
            entry_price=500.0,
            stop_loss=490.0,
            lot_size=900,
            trading_days_to_expiry=12,
            ivp=25.0,
            ban_list={"AMBUJACEM", "KAYNES"},
        )
        self.assertTrue(res_ban["is_in_ban"])
        self.assertFalse(res_ban["actionable"])

        # 2. Rollover guard < 8 -> NEXT_MONTH + OPTION_BUY_FRIENDLY + valid lot sizing
        res_ok = enrich_fno_risk_layer(
            symbol="RELIANCE",
            entry_price=1300.0,
            stop_loss=1290.0,
            lot_size=500,
            trading_days_to_expiry=6,
            ivp=28.4,
            ban_list={"AMBUJACEM"},
            max_risk_inr=10000.0,
            rollover_days=8,
        )
        self.assertFalse(res_ok["is_in_ban"])
        self.assertTrue(res_ok["actionable"])
        self.assertEqual(res_ok["contract_series"], "NEXT_MONTH")
        self.assertEqual(res_ok["ivp_tag"], "OPTION_BUY_FRIENDLY")
        self.assertEqual(res_ok["risk_per_lot_inr"], 5000.0)
        self.assertEqual(res_ok["recommended_lots"], 2)
        self.assertEqual(res_ok["sizing_status"], "OK")

        # 3. Elevated IVP (> 70) + CURRENT_MONTH (>= 8) + RISK_EXCEEDS_CAP
        res_high = enrich_fno_risk_layer(
            symbol="MARUTI",
            entry_price=12000.0,
            stop_loss=11700.0,
            lot_size=50,
            trading_days_to_expiry=10,
            ivp=82.0,
            ban_list=set(),
            max_risk_inr=10000.0,
        )
        self.assertEqual(res_high["contract_series"], "CURRENT_MONTH")
        self.assertEqual(res_high["ivp_tag"], "USE_SPREAD_OR_FUTURES")
        self.assertEqual(res_high["risk_per_lot_inr"], 15000.0)
        self.assertEqual(res_high["recommended_lots"], 0)
        self.assertEqual(res_high["sizing_status"], "RISK_EXCEEDS_CAP")
        self.assertFalse(res_high["actionable"])

    def test_nse_holiday_and_trading_days_to_expiry(self):
        hols = {datetime.date(2026, 12, 25)}
        # 2026-12-31 is last Thursday of Dec 2026
        # From Wed Dec 23 to Thu Dec 31: Dec 24 (1), Dec 25 holiday skipped, Dec 28,29,30,31 (4) -> 5 trading days
        tdays = compute_trading_days_to_expiry(datetime.date(2026, 12, 23), holidays=hols)
        self.assertEqual(tdays, 5)
        self.assertFalse(is_nse_trading_day(datetime.date(2026, 12, 25), holidays=hols))
        self.assertFalse(is_nse_trading_day(datetime.date(2026, 12, 26), holidays=hols))  # Saturday
        self.assertTrue(is_nse_trading_day(datetime.date(2026, 12, 24), holidays=hols))

    def test_parse_nse_csv_formats(self):
        ban_csv = "Securities in Ban For Trade Date 07-DEC-2026:\n1,AMBUJACEM\n2,APLAPOLLO\n"
        self.assertEqual(parse_nse_ban_csv(ban_csv), {"AMBUJACEM", "APLAPOLLO"})

        lots_csv = "UNDERLYING  ,SYMBOL    ,DEC-26     ,JAN-27     \nABB LTD     ,ABB       ,125        ,125        \nINFOSYS LTD ,INFY      ,400        ,400        \n"
        parsed = parse_nse_lot_sizes_csv(lots_csv)
        self.assertEqual(parsed, {"ABB": 125, "INFY": 400})

    def test_hvp_252_and_dataframe_enrichment(self):
        dates = pd.date_range("2025-01-01", periods=280, freq="B")
        np.random.seed(42)
        rets = np.random.normal(0.0005, 0.012, size=len(dates))
        closes = 1000.0 * np.exp(np.cumsum(rets))
        df_daily = pd.DataFrame({"Close": closes}, index=dates)
        hvp = compute_hvp_252(df_daily)
        self.assertTrue(0.0 <= hvp <= 100.0)

        df_v2 = pd.DataFrame([
            {
                "Symbol": "INFY", "LTP": 1800.0, "Chg%": 1.4,
                "Swing_High_1H": 1810.0, "Swing_Low_1H": 1785.0, "IB_Low": 1790.0, "IB_High": 1805.0,
                "MTF_Bullish": True, "Opt_B_Bull": True, "Is_RVOL_Valid": True,
                "Is_Golden_Pivot_Bullish": True, "Is_RS_Outperforming": True, "Sector_Bull_Pass": True,
            },
            {
                "Symbol": "KAYNES", "LTP": 5000.0, "Chg%": -1.2,
                "Swing_High_1H": 5050.0, "Swing_Low_1H": 4950.0, "MTF_Bearish": True,
            },
        ])
        enriched = enrich_screener_v2_with_risk_layer(
            df_v2,
            daily_cache={"INFY": df_daily, "KAYNES": df_daily},
            ban_list={"KAYNES"},
            lot_sizes={"INFY": 400, "KAYNES": 100},
            trading_days_to_expiry=5,
            max_risk_inr=10000.0,
            rollover_days=8,
        )
        infy_row = enriched[enriched["Symbol"] == "INFY"].iloc[0]
        kaynes_row = enriched[enriched["Symbol"] == "KAYNES"].iloc[0]
        self.assertGreater(infy_row["Confluence_Score"], 50.0)
        self.assertEqual(infy_row["Contract_Series"], "NEXT_MONTH")
        self.assertTrue(bool(infy_row["Actionable"]))
        self.assertTrue(bool(kaynes_row["Is_In_Ban"]))
        self.assertFalse(bool(kaynes_row["Actionable"]))

    def test_trade_journal_sqlite_roundtrip_and_expectancy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_journal.db"
            init_journal_db(db_path)

            res1 = log_trade_setup(
                {
                    "symbol": "INFY", "direction": "BULLISH", "setup_type": "GOLDEN_PIVOT",
                    "score": 82.0, "entry": 1800.0, "sl": 1790.0, "t1": 1815.0, "t2": 1830.0,
                    "contract_series": "CURRENT_MONTH", "ivp_tag": "OPTION_BUY_FRIENDLY", "lots": 2,
                },
                db_path=db_path,
                sync_google_sheets=False,
            )
            res2 = log_trade_setup(
                {
                    "symbol": "TCS", "direction": "BEARISH", "setup_type": "MON_1H_R1_REJ",
                    "score": 76.0, "entry": 4000.0, "sl": 4020.0, "t1": 3970.0, "t2": 3940.0,
                    "contract_series": "NEXT_MONTH", "ivp_tag": "NEUTRAL_STANDARD", "lots": 1,
                },
                db_path=db_path,
                sync_google_sheets=False,
            )

            self.assertEqual(res1["trade_id"], 1)
            self.assertEqual(res2["trade_id"], 2)

            update_trade_status(1, "T1_HIT", 12000.0, db_path=db_path)
            update_trade_status(2, "SL_HIT", -3500.0, db_path=db_path)

            df_j = list_trade_journal(db_path=db_path)
            self.assertEqual(len(df_j), 2)
            stats = compute_journal_expectancy_stats(df_j)
            self.assertEqual(stats["closed_trades"], 2)
            self.assertEqual(stats["win_rate_pct"], 50.0)
            self.assertEqual(stats["total_realized_pnl"], 8500.0)

    def test_telegram_dispatcher_and_holiday_guard(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok123", "TELEGRAM_CHAT_ID": "999"}):
            with patch("live_automation_workflow.requests.post") as mock_post:
                mock_resp = MagicMock()
                mock_resp.ok = True
                mock_resp.raise_for_status.return_value = None
                mock_post.return_value = mock_resp

                self.assertFalse(send_telegram_alert([], "Empty Header"))
                mock_post.assert_not_called()

                ok = send_telegram_alert(
                    [{
                        "symbol": "M&M", "direction": "BULLISH", "score": 85.0,
                        "entry": 1300.0, "sl": 1290.0, "t1": 1320.0, "t2": 1335.0,
                        "contract_series": "CURRENT_MONTH", "ivp": 25.0,
                        "ivp_tag": "OPTION_BUY_FRIENDLY", "recommended_lots": 2, "risk_per_lot_inr": 5000.0,
                    }],
                    header="10:16 AM IST Alerts",
                )
                self.assertTrue(ok)
                mock_post.assert_called_once()
                sent_json = mock_post.call_args.kwargs["json"]
                self.assertEqual(sent_json["chat_id"], "999")
                self.assertEqual(sent_json["parse_mode"], "HTML")
                self.assertIn("M&amp;M", sent_json["text"])
                self.assertIn("CURRENT_MONTH", sent_json["text"])

        with patch("live_automation_workflow.is_nse_trading_day", return_value=False):
            self.assertEqual(run_intraday_ih_scan()["status"], "skipped_holiday")
            self.assertEqual(run_eod_swing_scan()["status"], "skipped_holiday")

    def test_vol_deriv_empty_fallback_has_full_schema(self):
        import screener_v2_engine as sv2
        empty_res = sv2.calculate_volume_and_derivatives_v2(pd.DataFrame(), curr_day_vol=0.0, ltp=100.0, prev_close=100.0)
        for req_key in ("oi_change_pct", "oi_2d_pct", "oi_3d_pct", "oi_5d_pct", "oi_t1_pct", "oi_t2_pct", "oi_t3_pct", "oi_t4_pct"):
            self.assertIn(req_key, empty_res)

    def test_combined_scan_single_pass_fetch_and_resilience(self):
        sample_raw = pd.DataFrame([{"Symbol": "RELIANCE", "LTP": 1300.70, "Chg%": 1.2}])
        mock_bundle = {
            "d_1y": pd.DataFrame(),
            "d_intra": pd.DataFrame(),
            "d_bench": pd.DataFrame(),
            "raw_df": sample_raw,
        }
        with patch("live_automation_workflow.is_nse_trading_day", return_value=False):
            hol = run_combined_scan("intraday_ih_and_email")
            self.assertEqual(hol["status"], "skipped_holiday")

        with patch("live_automation_workflow.is_nse_trading_day", return_value=True), \
             patch("live_automation_workflow._fetch_universe_bundle", return_value=mock_bundle) as m_fetch, \
             patch("live_automation_workflow.run_intraday_ih_scan", return_value={"status": "ok", "setups": [], "dispatched": False}) as m_ih, \
             patch("live_automation_workflow.spot_fut_email_alerts.run_spot_fut_70_75_email_scan", return_value={"status": "ok", "matched_count": 1, "dispatched": True}) as m_em:
            res = run_combined_scan("intraday_ih_and_email", universe_symbols=["RELIANCE"], send_alert=True)
            self.assertEqual(res["status"], "ok")
            m_fetch.assert_called_once_with(["RELIANCE"])
            m_ih.assert_called_once()
            self.assertIs(m_ih.call_args.kwargs["precomputed_bundle"], mock_bundle)
            m_em.assert_called_once()
            self.assertIs(m_em.call_args.kwargs["precomputed_df"], sample_raw)
            self.assertEqual(m_em.call_args.kwargs["session_label"], "Intraday Check")

        with patch("live_automation_workflow.is_nse_trading_day", return_value=True), \
             patch("live_automation_workflow._fetch_universe_bundle", return_value=mock_bundle) as m_fetch2, \
             patch("live_automation_workflow.run_eod_swing_scan", return_value={"status": "ok", "setups": [{"symbol": "RELIANCE"}], "dispatched": True}) as m_eod, \
             patch("live_automation_workflow.spot_fut_email_alerts.run_spot_fut_70_75_email_scan", side_effect=RuntimeError("SMTP missing")):
            res2 = run_combined_scan("eod_swing_and_email", universe_symbols=["RELIANCE"], send_alert=True)
            self.assertEqual(res2["status"], "ok")
            self.assertTrue(res2["telegram"]["dispatched"])
            self.assertEqual(res2["email"]["status"], "email_error")
            self.assertIn("SMTP missing", res2["email"]["error"])
            m_fetch2.assert_called_once_with(["RELIANCE"])
            m_eod.assert_called_once()


if __name__ == "__main__":
    unittest.main()
