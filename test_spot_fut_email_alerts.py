import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

import spot_fut_email_alerts as sfea


class TestSpotFutEmailAlerts(unittest.TestCase):
    def test_config_default_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "email_alert_config.json"
            default_cfg = sfea.load_email_alert_config(cfg_path)
            self.assertEqual(default_cfg["recipient_emails"], ["krrunalraval@gmail.com"])
            self.assertTrue(len(default_cfg["watchlist_symbols"]) >= 10)
            self.assertTrue(default_cfg["only_when_triggered"])

            saved = sfea.save_email_alert_config(
                watchlist_symbols=[" reliance ", "TCS", "RELIANCE"],
                recipient_emails="krrunalraval@gmail.com, desk@example.com; krrunalraval@gmail.com",
                only_when_triggered=True,
                config_path=cfg_path,
            )
            self.assertEqual(saved["watchlist_symbols"], ["RELIANCE", "TCS"])
            self.assertEqual(saved["recipient_emails"], ["krrunalraval@gmail.com", "desk@example.com"])

            reloaded = sfea.load_email_alert_config(cfg_path)
            self.assertEqual(reloaded["watchlist_symbols"], ["RELIANCE", "TCS"])
            self.assertEqual(reloaded["recipient_emails"], ["krrunalraval@gmail.com", "desk@example.com"])

    def test_extract_exact_70_75_matches_respects_watchlist_and_all_6_fields(self):
        df = pd.DataFrame([
            # Watchlist match on Spot_Close (.70) & Fut_High (.75) -> Intraday & Closing
            {
                "Symbol": "RELIANCE", "LTP": 1300.70, "Chg%": 1.25,
                "Spot_Close": 1300.70, "Spot_High": 1305.00, "Spot_Low": 1290.10,
                "Fut_Close": 1306.10, "Fut_High": 1310.75, "Fut_Low": 1295.00,
                "One_Hour_Break_Status": "🚀 Bullish 1H Breakout (> 1H High)",
                "Days_To_Expiry": 12,
            },
            # Watchlist match on Fut_Low (.70) only -> Intraday (High/Low)
            {
                "Symbol": "TCS", "LTP": 4000.20, "Chg%": -0.45,
                "Spot_Close": 4000.20, "Spot_High": 4025.00, "Spot_Low": 3985.15,
                "Fut_Close": 4018.40, "Fut_High": 4042.10, "Fut_Low": 4000.70,
                "One_Hour_Break_Status": "📦 Inside 1H Range",
                "Days_To_Expiry": 12,
            },
            # Watchlist NON-match (none end in .70 or .75)
            {
                "Symbol": "INFY", "LTP": 1800.55, "Chg%": 0.30,
                "Spot_Close": 1800.55, "Spot_High": 1810.20, "Spot_Low": 1790.80,
                "Fut_Close": 1805.60, "Fut_High": 1815.35, "Fut_Low": 1796.90,
                "One_Hour_Break_Status": "📦 Inside 1H Range",
                "Days_To_Expiry": 12,
            },
            # Matches .75 on Spot_Close, but NOT in selected watchlist -> excluded!
            {
                "Symbol": "SBIN", "LTP": 812.75, "Chg%": 2.10,
                "Spot_Close": 812.75, "Spot_High": 815.00, "Spot_Low": 800.00,
                "Fut_Close": 815.20, "Fut_High": 818.00, "Fut_Low": 802.00,
                "One_Hour_Break_Status": "🚀 Bullish 1H Breakout (> 1H High)",
                "Days_To_Expiry": 12,
            },
        ])

        matches = sfea.extract_exact_70_75_matches(df, watchlist_symbols=["RELIANCE", "TCS", "INFY"])
        self.assertEqual(matches["Symbol"].tolist(), ["RELIANCE", "TCS"])

        rel = matches[matches["Symbol"] == "RELIANCE"].iloc[0]
        self.assertIn("Spot Close (.70)", rel["Matched_Fields"])
        self.assertIn("Fut High (.75)", rel["Matched_Fields"])
        self.assertEqual(rel["Match_Session"], "Intraday & Closing")

        tcs = matches[matches["Symbol"] == "TCS"].iloc[0]
        self.assertEqual(tcs["Matched_Fields"], "Fut Low (.70)")
        self.assertEqual(tcs["Match_Session"], "Intraday (High/Low)")

    def test_only_when_triggered_and_smtp_dispatch(self):
        no_match_df = pd.DataFrame([{
            "Symbol": "INFY", "LTP": 1800.55, "Chg%": 0.30,
            "Spot_Close": 1800.55, "Spot_High": 1810.20, "Spot_Low": 1790.80,
            "Fut_Close": 1805.60, "Fut_High": 1815.35, "Fut_Low": 1796.90,
        }])

        with patch("spot_fut_email_alerts.smtplib.SMTP_SSL") as mock_smtp:
            res_skip = sfea.run_spot_fut_70_75_email_scan(
                watchlist_symbols=["INFY"],
                recipients="krrunalraval@gmail.com",
                precomputed_df=no_match_df,
                only_when_triggered=True,
                send_email=True,
                skip_holiday_check=True,
                smtp_email="sender@gmail.com",
                smtp_app_password="app_password_1234",
            )
            self.assertEqual(res_skip["status"], "no_matches_skipped")
            self.assertEqual(res_skip["matched_count"], 0)
            self.assertFalse(res_skip["dispatched"])
            mock_smtp.assert_not_called()

        match_df = pd.DataFrame([{
            "Symbol": "HDFCBANK", "LTP": 1750.75, "Chg%": 0.90,
            "Spot_Close": 1750.75, "Spot_High": 1755.00, "Spot_Low": 1735.10,
            "Fut_Close": 1756.20, "Fut_High": 1760.70, "Fut_Low": 1740.00,
        }])

        with patch("spot_fut_email_alerts.smtplib.SMTP_SSL") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server

            res_ok = sfea.run_spot_fut_70_75_email_scan(
                watchlist_symbols=["HDFCBANK"],
                recipients="krrunalraval@gmail.com",
                session_label="Closing Summary",
                precomputed_df=match_df,
                only_when_triggered=True,
                send_email=True,
                skip_holiday_check=True,
                smtp_email="sender@gmail.com",
                smtp_app_password="app_password_1234",
            )
            self.assertEqual(res_ok["status"], "ok")
            self.assertEqual(res_ok["matched_count"], 1)
            self.assertTrue(res_ok["dispatched"])
            mock_smtp.assert_called_once_with("smtp.gmail.com", 465, timeout=20)
            mock_server.login.assert_called_once_with("sender@gmail.com", "app_password_1234")
            mock_server.send_message.assert_called_once()
            sent_msg = mock_server.send_message.call_args.args[0]
            self.assertEqual(sent_msg["To"], "krrunalraval@gmail.com")
            self.assertIn("HDFCBANK", sent_msg.get_body(preferencelist=("html",)).get_content())

        with patch("spot_fut_email_alerts.is_nse_trading_day", return_value=False):
            hol_res = sfea.run_spot_fut_70_75_email_scan(
                watchlist_symbols=["HDFCBANK"], precomputed_df=match_df, skip_holiday_check=False
            )
            self.assertEqual(hol_res["status"], "skipped_holiday")
            self.assertFalse(hol_res["dispatched"])


if __name__ == "__main__":
    unittest.main()
