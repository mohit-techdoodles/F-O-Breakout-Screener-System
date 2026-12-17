import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

import telegram_bot_watchlist as tbw
import live_automation_workflow as law


class TestTelegramBotWatchlist(unittest.TestCase):
    def test_config_add_remove_toggle_and_parse(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            empty_cfg = tbw.load_telegram_watchlist_config(cfg_path)
            self.assertEqual(empty_cfg["watchlist_symbols"], [])

            valid, invalid = tbw.parse_stock_symbols_input("reliance, TCS.NS infy INVALID123")
            self.assertEqual(valid, ["RELIANCE", "TCS", "INFY"])
            self.assertEqual(invalid, ["INVALID123"])

            add_res = tbw.add_watchlist_symbols(["RELIANCE", "TCS"], chat_id="101", config_path=cfg_path)
            self.assertEqual(add_res["added"], ["RELIANCE", "TCS"])
            self.assertEqual(tbw.get_watchlist_for_chat("101", cfg_path), ["RELIANCE", "TCS"])

            is_in, wl_after_tog = tbw.toggle_watchlist_symbol("TCS", chat_id="101", config_path=cfg_path)
            self.assertFalse(is_in)
            self.assertEqual(wl_after_tog, ["RELIANCE"])

            is_in2, wl_after_tog2 = tbw.toggle_watchlist_symbol("SBIN", chat_id="101", config_path=cfg_path)
            self.assertTrue(is_in2)
            self.assertEqual(wl_after_tog2, ["RELIANCE", "SBIN"])

            rem_res = tbw.remove_watchlist_symbols(["RELIANCE"], chat_id="101", config_path=cfg_path)
            self.assertEqual(rem_res["removed"], ["RELIANCE"])
            self.assertEqual(rem_res["watchlist"], ["SBIN"])

    def test_two_scenarios_extraction_and_html_chunking(self):
        df = pd.DataFrame([
            # Watchlist stock: only Spot_Close matches .70 (Closing hit -> Scenario 1 only, NOT Scenario 2 H/L)
            {
                "Symbol": "RELIANCE",
                "LTP": 1300.70,
                "Spot_Close": 1300.70,
                "Spot_High": 1305.20,
                "Spot_Low": 1295.10,
                "Fut_Close": 1304.25,
                "Fut_High": 1308.60,
                "Fut_Low": 1299.40,
                "Chg%": 1.1,
                "Opt_A_Bull": False,
                "One_Hour_Break_Status": "Inside 1H",
            },
            # Non-watchlist intraday stock: Fut_High matches .75 + 1H breakout -> Scenario 2 ONLY
            {
                "Symbol": "TRENT",
                "LTP": 3180.10,
                "Spot_Close": 3180.10,
                "Spot_High": 3190.20,
                "Spot_Low": 3170.30,
                "Fut_Close": 3188.45,
                "Fut_High": 3198.75,
                "Fut_Low": 3178.15,
                "Chg%": 2.4,
                "Opt_A_Bull": True,
                "One_Hour_Break_Status": "1H Bull Break",
            },
            # Watchlist + Intraday H/L stock: Spot_Low matches .70 -> appears in BOTH Scenario 1 & Scenario 2
            {
                "Symbol": "SBIN",
                "LTP": 815.40,
                "Spot_Close": 815.40,
                "Spot_High": 820.15,
                "Spot_Low": 810.70,
                "Fut_Close": 817.60,
                "Fut_High": 822.40,
                "Fut_Low": 812.90,
                "Chg%": 0.8,
                "Opt_A_Bull": False,
                "One_Hour_Break_Status": "Inside 1H",
            },
        ])

        res = tbw.extract_telegram_two_scenarios(df, watchlist_symbols=["RELIANCE", "SBIN"])
        s1_syms = set(res["scenario1_watchlist_df"]["Symbol"].tolist())
        s2_syms = res["scenario2_intraday_df"]["Symbol"].tolist()

        self.assertEqual(s1_syms, {"RELIANCE", "SBIN"})
        self.assertEqual(set(s2_syms), {"TRENT", "SBIN"})
        # TRENT has active 1H breakout, so it must rank first in Scenario 2
        self.assertEqual(s2_syms[0], "TRENT")

        msgs = tbw.format_telegram_two_scenario_messages(res, scan_time_ist="15 Dec 2026, 02:00 PM IST")
        self.assertGreaterEqual(len(msgs), 2)
        self.assertTrue(all(len(m) <= 4096 for m in msgs))
        self.assertIn("SCENARIO 1: Watchlist .70 / .75", msgs[0])
        self.assertIn("SCENARIO 2: Intraday F&amp;O .70 / .75", msgs[1])

    def test_telegram_interactive_commands_and_callbacks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            with patch("telegram_bot_watchlist.requests.post") as mock_post:
                resp = MagicMock()
                resp.ok = True
                resp.raise_for_status.return_value = None
                resp.json.return_value = {"ok": True, "result": True}
                mock_post.return_value = resp

                # 1. User sends "hi" -> receives welcome menu + buttons
                r1 = tbw.handle_telegram_update(
                    {"update_id": 1, "message": {"chat": {"id": 555}, "text": "hi"}},
                    bot_token="tok",
                    config_path=cfg_path,
                )
                self.assertEqual(r1["action"], "start")

                # 2. User sends "/add RELIANCE, SBIN"
                r2 = tbw.handle_telegram_update(
                    {"update_id": 2, "message": {"chat": {"id": 555}, "text": "/add RELIANCE, SBIN"}},
                    bot_token="tok",
                    config_path=cfg_path,
                )
                self.assertEqual(r2["added"], ["RELIANCE", "SBIN"])
                self.assertEqual(tbw.get_watchlist_for_chat("555", cfg_path), ["RELIANCE", "SBIN"])

                # 3. User toggles INFY via inline keyboard callback
                r3 = tbw.handle_telegram_update(
                    {
                        "update_id": 3,
                        "callback_query": {
                            "id": "cb1",
                            "data": "tog:top30:0:INFY",
                            "message": {"message_id": 42, "chat": {"id": 555}},
                        },
                    },
                    bot_token="tok",
                    config_path=cfg_path,
                )
                self.assertTrue(r3["added"])
                self.assertEqual(tbw.get_watchlist_for_chat("555", cfg_path), ["RELIANCE", "SBIN", "INFY"])

                # 4. User sends /scan -> invokes scan_runner cleanly
                mock_runner = MagicMock(return_value={"status": "ok", "dispatched": True})
                r4 = tbw.handle_telegram_update(
                    {"update_id": 4, "message": {"chat": {"id": 555}, "text": "/scan"}},
                    bot_token="tok",
                    config_path=cfg_path,
                    scan_runner=mock_runner,
                )
                self.assertEqual(r4["action"], "cmd:/scan")
                mock_runner.assert_called_once()
                self.assertTrue(mock_runner.call_args.kwargs["include_scenario1"])
                self.assertTrue(mock_runner.call_args.kwargs["include_scenario2"])

    def test_live_workflow_two_scenario_job_flushes_updates_and_scans(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "888"}):
            with patch("live_automation_workflow.telegram_bot_watchlist.process_pending_telegram_updates", return_value=2) as m_proc, \
                 patch("live_automation_workflow.telegram_bot_watchlist.run_telegram_two_scenario_scan", return_value={"status": "ok", "scenario1_count": 1, "scenario2_count": 3, "dispatched": True}) as m_run:
                out = law.run_telegram_two_scenario_job(universe_symbols=["RELIANCE"], send_alert=True)
                self.assertEqual(out["status"], "ok")
                m_proc.assert_called_once_with(timeout=0)
                m_run.assert_called_once()

    def test_option_a_once_per_match_deduplication_and_exact_windows(self):
        import datetime
        from zoneinfo import ZoneInfo

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            tbw.add_watchlist_symbols(["RELIANCE"], chat_id="999", config_path=cfg_path)

            tick1_df = pd.DataFrame([{
                "Symbol": "RELIANCE",
                "LTP": 1300.10, "Spot_Close": 1300.10,
                "Spot_High": 1305.70, "Spot_Low": 1295.10,
                "Fut_Close": 1304.20, "Fut_High": 1309.25, "Fut_Low": 1299.10,
                "Chg%": 1.0, "Opt_A_Bull": True, "One_Hour_Break_Status": "1H Bull Break",
            }])

            # Tick 1: Spot High (.70) fires ONCE for S1 and S2
            with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "999"}), \
                 patch("telegram_bot_watchlist.send_telegram_raw_messages", return_value=True) as m_send:
                r1 = tbw.run_continuous_two_scenario_tick(
                    precomputed_df=tick1_df, send_alert=True, skip_holiday_check=True, config_path=cfg_path
                )
                self.assertTrue(r1["dispatched"])
                self.assertEqual(r1["new_s1_count"], 1)
                self.assertEqual(r1["new_s2_count"], 1)
                m_send.assert_called_once()

                # Tick 2: Unchanged Spot High (.70) must NOT fire again
                m_send.reset_mock()
                r2 = tbw.run_continuous_two_scenario_tick(
                    precomputed_df=tick1_df, send_alert=True, skip_holiday_check=True, config_path=cfg_path
                )
                self.assertFalse(r2["dispatched"])
                self.assertEqual(r2["new_s1_count"], 0)
                self.assertEqual(r2["new_s2_count"], 0)
                m_send.assert_not_called()

                # Tick 3: Same stock hits a NEW field (Fut Low .75) -> fires ONLY Fut Low (.75)
                tick3_df = tick1_df.copy()
                tick3_df.loc[0, "Fut_Low"] = 1298.75
                m_send.reset_mock()
                r3 = tbw.run_continuous_two_scenario_tick(
                    precomputed_df=tick3_df, send_alert=True, skip_holiday_check=True, config_path=cfg_path
                )
                self.assertTrue(r3["dispatched"])
                self.assertEqual(r3["new_s1_count"], 1)
                self.assertEqual(r3["new_s2_count"], 1)
                sent_msgs = m_send.call_args.args[0]
                self.assertIn("Fut Low (.75)", sent_msgs[0])
                self.assertNotIn("Spot High (.70)", sent_msgs[0])

        tz = ZoneInfo("Asia/Kolkata")
        self.assertTrue(tbw._is_nse_market_hours_ist(datetime.datetime(2026, 12, 16, 10, 16, tzinfo=tz)))
        self.assertFalse(tbw._is_nse_market_hours_ist(datetime.datetime(2026, 12, 16, 16, 0, tzinfo=tz)))
        self.assertTrue(tbw._match_exact_slot_window(datetime.datetime(2026, 12, 16, 10, 16, tzinfo=tz), "10:16"))
        self.assertTrue(tbw._match_exact_slot_window(datetime.datetime(2026, 12, 16, 15, 35, tzinfo=tz), "15:35"))
        self.assertFalse(tbw._match_exact_slot_window(datetime.datetime(2026, 12, 16, 15, 40, tzinfo=tz), "15:35"))

    def test_ignores_bot_own_id_and_handles_id_command(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "9141778907:fake", "TELEGRAM_CHAT_ID": "9141778907"}):
            targets = tbw._resolve_target_chat_ids({"authorized_chat_ids": ["9141778907", "777666"]})
            self.assertEqual(targets, ["777666"])

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            with patch("telegram_bot_watchlist.requests.post") as mock_post:
                resp = MagicMock()
                resp.ok = True
                resp.json.return_value = {"ok": True, "result": True}
                mock_post.return_value = resp
                r = tbw.handle_telegram_update(
                    {"update_id": 10, "message": {"chat": {"id": 777666}, "text": "/id"}},
                    bot_token="9141778907:fake",
                    config_path=cfg_path,
                )
                self.assertEqual(r["action"], "id")
                self.assertEqual(r["chat_id"], "777666")
                sent_text = mock_post.call_args.kwargs["json"]["text"]
                self.assertIn("777666", sent_text)

    def test_open_eq_high_and_open_eq_low_extraction_formatting_and_dedupe(self):
        df = pd.DataFrame([
            {
                "Symbol": "INFY", "Chg%": -1.8, "Day_Open": 1155.50, "OHOL_High": 1155.50,
                "OHOL_Low": 1125.10, "LTP": 1130.00, "Spot_Close": 1130.00,
                "Spot_High": 1155.10, "Spot_Low": 1125.10, "Fut_Close": 1133.20,
                "Fut_High": 1158.10, "Fut_Low": 1128.10, "Opt_A_Bear": True,
                "One_Hour_Break_Status": "1H Bear Break",
            },
            {
                "Symbol": "LT", "Chg%": 2.2, "Day_Open": 4265.00, "OHOL_High": 4357.90,
                "OHOL_Low": 4265.00, "LTP": 4320.00, "Spot_Close": 4320.00,
                "Spot_High": 4357.90, "Spot_Low": 4265.10, "Fut_Close": 4332.10,
                "Fut_High": 4370.10, "Fut_Low": 4277.10, "Opt_A_Bull": True,
                "One_Hour_Break_Status": "1H Bull Break",
            },
            # Flat Doji (High == Low) should be ignored cleanly
            {
                "Symbol": "TCS", "Chg%": 0.0, "Day_Open": 3500.00, "OHOL_High": 3500.00,
                "OHOL_Low": 3500.00, "LTP": 3500.00, "Spot_Close": 3500.00,
                "Spot_High": 3500.00, "Spot_Low": 3500.00, "Fut_Close": 3510.00,
                "Fut_High": 3510.00, "Fut_Low": 3510.00, "One_Hour_Break_Status": "Inside 1H",
            },
        ])

        ohol = tbw.extract_open_high_low_matches(df, watchlist_symbols=["LT"])
        self.assertEqual(ohol["open_eq_low_df"]["Symbol"].tolist(), ["LT"])
        self.assertEqual(ohol["open_eq_high_df"]["Symbol"].tolist(), ["INFY"])
        self.assertTrue(bool(ohol["open_eq_low_df"].iloc[0]["In_Watchlist"]))

        msgs = tbw.format_open_high_low_messages(ohol, scan_time_ist="16 Dec 2026, 11:45 AM IST")
        self.assertEqual(len(msgs), 2)
        self.assertIn("OPEN = LOW (Bullish Buyers)", msgs[0])
        self.assertIn("LT", msgs[0])
        self.assertIn("OPEN = HIGH (Bearish Sellers)", msgs[1])
        self.assertIn("INFY", msgs[1])

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            tbw.add_watchlist_symbols(["LT"], chat_id="444", config_path=cfg_path)
            with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "444"}), \
                 patch("telegram_bot_watchlist.send_telegram_raw_messages", return_value=True) as m_send:
                r1 = tbw.run_continuous_two_scenario_tick(
                    precomputed_df=df, send_alert=True, skip_holiday_check=True, include_open_hl=True, config_path=cfg_path
                )
                self.assertTrue(r1["dispatched"])
                self.assertEqual(r1["new_ohol_count"], 2)
                m_send.assert_called_once()

                # Second tick with unchanged OHOL must not re-fire
                m_send.reset_mock()
                r2 = tbw.run_continuous_two_scenario_tick(
                    precomputed_df=df, send_alert=True, skip_holiday_check=True, include_open_hl=True, config_path=cfg_path
                )
                self.assertFalse(r2["dispatched"])
                self.assertEqual(r2["new_ohol_count"], 0)
                m_send.assert_not_called()

            # Verify /ohol command triggers include_open_hl=True, include_scenario1=False, include_scenario2=False
            with patch("telegram_bot_watchlist.send_telegram_raw_messages", return_value=True):
                mock_runner = MagicMock(return_value={"status": "ok", "dispatched": True})
                cmd_res = tbw.handle_telegram_update(
                    {"update_id": 20, "message": {"chat": {"id": 444}, "text": "/ohol"}},
                    bot_token="tok",
                    config_path=cfg_path,
                    scan_runner=mock_runner,
                )
                self.assertEqual(cmd_res["action"], "cmd:/ohol")
                mock_runner.assert_called_once()
                self.assertTrue(mock_runner.call_args.kwargs["include_open_hl"])
                self.assertFalse(mock_runner.call_args.kwargs["include_scenario1"])
                self.assertFalse(mock_runner.call_args.kwargs["include_scenario2"])

    def test_render_health_server_and_github_gist_persistence(self):
        import json
        import urllib.request

        tbw._LAST_GIST_STATE_SIG = None
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            gist_payload = {
                "watchlist_symbols": ["RELIANCE", "INFY"],
                "chat_watchlists": {"777": ["RELIANCE", "INFY"]},
                "authorized_chat_ids": ["777"],
                "sent_matches_by_date": {},
                "fired_exact_slots": [],
                "last_update_id": 99,
            }

            with patch.dict(os.environ, {"TG_STATE_GIST_ID": "gist123", "GH_GIST_TOKEN": "ghp_fake"}):
                with patch("telegram_bot_watchlist.requests.get") as m_get:
                    get_resp = MagicMock()
                    get_resp.ok = True
                    get_resp.json.return_value = {
                        "files": {
                            "telegram_watchlist_config.json": {"content": json.dumps(gist_payload)}
                        }
                    }
                    m_get.return_value = get_resp

                    self.assertTrue(tbw.pull_config_from_gist(config_path=cfg_path))
                    loaded = tbw.load_telegram_watchlist_config(config_path=cfg_path)
                    self.assertEqual(loaded["watchlist_symbols"], ["RELIANCE", "INFY"])
                    self.assertEqual(loaded["last_update_id"], 99)

                with patch("telegram_bot_watchlist.requests.patch") as m_patch:
                    patch_resp = MagicMock()
                    patch_resp.ok = True
                    m_patch.return_value = patch_resp

                    # Unchanged state skips redundant PATCH
                    tbw.save_telegram_watchlist_config(loaded, config_path=cfg_path, sync_gist=True)
                    m_patch.assert_not_called()

                    # Adding a new symbol pushes immediately to Gist
                    loaded["watchlist_symbols"].append("TCS")
                    tbw.save_telegram_watchlist_config(loaded, config_path=cfg_path, sync_gist=True)
                    m_patch.assert_called_once()

            srv = tbw.start_render_health_server(port=0, config_path=cfg_path)
            try:
                bound_port = srv.server_address[1]
                with urllib.request.urlopen(f"http://127.0.0.1:{bound_port}/health", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    body = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(body["status"], "ok")
                    self.assertEqual(body["service"], "nse-fo-telegram-bot")
                    self.assertEqual(body["watchlist_count"], 3)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_view_watchlist_callback_survives_expired_ack_and_edit_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            tbw.add_watchlist_symbols(["RELIANCE", "SBIN"], chat_id="321", config_path=cfg_path)

            calls = []

            def fake_post(url, json=None, timeout=None):
                calls.append((url.rsplit("/", 1)[-1], json))
                resp = MagicMock()
                if url.endswith("/answerCallbackQuery"):
                    resp.ok = False
                    resp.status_code = 400
                    resp.text = '{"ok":false,"description":"Bad Request: query is too old"}'
                elif url.endswith("/editMessageText"):
                    resp.ok = False
                    resp.status_code = 400
                    resp.text = '{"ok":false,"description":"Bad Request: message can\'t be edited"}'
                else:
                    resp.ok = True
                    resp.status_code = 200
                    resp.json.return_value = {"ok": True, "result": True}
                return resp

            with patch("telegram_bot_watchlist.requests.post", side_effect=fake_post):
                out = tbw.handle_telegram_update(
                    {
                        "update_id": 77,
                        "callback_query": {
                            "id": "expired_cb",
                            "data": "menu:watchlist",
                            "message": {"message_id": 12, "chat": {"id": 321}},
                        },
                    },
                    bot_token="tok",
                    config_path=cfg_path,
                )
                self.assertEqual(out["action"], "menu:watchlist")
                methods = [m for m, _ in calls]
                self.assertEqual(methods, ["answerCallbackQuery", "editMessageText", "sendMessage"])
                sent_payload = calls[-1][1]
                self.assertIn("RELIANCE, SBIN", sent_payload["text"])

    def test_cdsl_in_universe_dynamic_nse_and_ih_eod_broadcast(self):
        from fo_stocks import get_fo_universe
        from sector_rotation_engine import STOCK_SECTOR_MAP

        self.assertIn("CDSL", get_fo_universe())
        self.assertEqual(STOCK_SECTOR_MAP.get("CDSL"), "NIFTY_FIN_SERVICE")

        with patch("telegram_bot_watchlist._verify_live_nse_symbol", side_effect=lambda s: s == "SWIGGY"):
            v, inv = tbw.parse_stock_symbols_input("CDSL SWIGGY NOTREAL99", allow_dynamic_nse=True)
            self.assertEqual(v, ["CDSL", "SWIGGY"])
            self.assertEqual(inv, ["NOTREAL99"])

        setup = [{
            "symbol": "CDSL", "direction": "BULLISH", "score": 88.0,
            "entry": 1500.0, "sl": 1480.0, "t1": 1525.0, "t2": 1550.0,
            "contract_series": "CURRENT_MONTH", "ivp": 35.0,
            "ivp_tag": "NEUTRAL_STANDARD", "recommended_lots": 1, "risk_per_lot_inr": 6000.0,
        }]
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok123", "TELEGRAM_CHAT_ID": "111"}), \
             patch("live_automation_workflow.telegram_bot_watchlist.load_telegram_watchlist_config", return_value={"authorized_chat_ids": ["111", "222"]}), \
             patch("live_automation_workflow.requests.post") as mock_post:
            mock_resp = MagicMock()
            mock_resp.ok = True
            mock_post.return_value = mock_resp

            ok = law.send_telegram_alert(setup, header="10:16 AM IST — Test", broadcast_authorized=True)
            self.assertTrue(ok)
            self.assertEqual(mock_post.call_count, 2)
            sent_cids = [c.kwargs["json"]["chat_id"] for c in mock_post.call_args_list]
            self.assertEqual(sent_cids, ["111", "222"])

    def test_continuous_tick_without_precomputed_df_resolves_custom_watchlist(self):
        tick_df = pd.DataFrame([{
            "Symbol": "CDSL", "LTP": 1385.70, "Spot_Close": 1385.70,
            "Spot_High": 1390.10, "Spot_Low": 1380.10, "Fut_Close": 1389.20,
            "Fut_High": 1393.60, "Fut_Low": 1383.60, "Chg%": 1.2,
            "Opt_A_Bull": True, "One_Hour_Break_Status": "1H Bull Break",
        }])
        swiggy_df = tick_df.copy()
        swiggy_df.loc[0, "Symbol"] = "SWIGGY"
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "tg_wl.json"
            tbw.add_watchlist_symbols(["CDSL", "SWIGGY"], chat_id="321", config_path=cfg_path)
            with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "321"}), \
                 patch("telegram_bot_watchlist.fetch_universe_df_for_telegram", side_effect=[tick_df, swiggy_df]) as m_fetch, \
                 patch("telegram_bot_watchlist.send_telegram_raw_messages", return_value=True) as m_send:
                out = tbw.run_continuous_two_scenario_tick(
                    universe_symbols=None,
                    precomputed_df=None,
                    send_alert=True,
                    skip_holiday_check=True,
                    include_open_hl=False,
                    config_path=cfg_path,
                )
                self.assertEqual(out["status"], "ok")
                self.assertTrue(out["dispatched"])
                self.assertEqual(out["new_s1_count"], 2)
                self.assertIn("SWIGGY", m_fetch.call_args_list[0].kwargs["universe_symbols"])
                m_send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
