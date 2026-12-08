import unittest
import pandas as pd

from monthly_pivot_engine import _compute_floor_pivot_dict
from mr2_ms2_weekly_pivot_engine import (
    evaluate_stock_mr2_ms2_weekly_pivot,
    scan_universe_mr2_ms2_weekly_pivot,
)


def _build_three_month_daily_bars(
    oct_range=(100.0, 110.0, 95.0, 102.0),   # O, H, L, C
    nov_range=(102.0, 125.0, 101.0, 122.0),
    dec_bars=None,
) -> pd.DataFrame:
    """Builds clean business-day daily OHLC bars across Oct, Nov, and early Dec 2026."""
    oct_dates = pd.date_range("2026-10-01", "2026-10-30", freq="B")
    nov_dates = pd.date_range("2026-11-02", "2026-11-30", freq="B")

    rows = []
    # October bars matching oct_range extrema + final close
    for i, dt in enumerate(oct_dates):
        o = oct_range[0]
        h = oct_range[1] if i == len(oct_dates) // 2 else max(oct_range[0], oct_range[3]) + 0.5
        l = oct_range[2] if i == len(oct_dates) // 3 else min(oct_range[0], oct_range[3]) - 0.5
        c = oct_range[3] if i == len(oct_dates) - 1 else (oct_range[0] + oct_range[3]) / 2.0
        rows.append((dt, o, h, l, c, 100000))

    # November bars matching nov_range extrema + final close
    for i, dt in enumerate(nov_dates):
        o = nov_range[0]
        h = nov_range[1] if i == len(nov_dates) // 2 else max(nov_range[0], nov_range[3]) + 0.5
        l = nov_range[2] if i == len(nov_dates) // 3 else min(nov_range[0], nov_range[3]) - 0.5
        c = nov_range[3] if i == len(nov_dates) - 1 else (nov_range[0] + nov_range[3]) / 2.0
        rows.append((dt, o, h, l, c, 100000))

    if dec_bars:
        for dt_str, o, h, l, c in dec_bars:
            rows.append((pd.Timestamp(dt_str), o, h, l, c, 100000))

    df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]).set_index("Date")
    return df


class TestMr2Ms2WeeklyPivotEngine(unittest.TestCase):
    def test_setup1_mr2_close_and_curr_week_daily_close_on_or_above_wpp(self):
        # Oct: H=110, L=95, C=102 -> PP=102.33, R2 = 102.33 + 15 = 117.33
        # Nov close = 122.0 >= 117.33 (Passes Last-M MR2 Close)
        # Week ending Nov 27 has H=122.5, L=101.5, C=112.0 -> Dec W1 Weekly PP = 112.0
        dec_bars = [
            ("2026-12-01", 111.0, 120.0, 110.5, 111.6),  # "On" Weekly PP within 0.5% tol (111.6 >= 112*0.995 = 111.44)
            ("2026-12-02", 112.0, 115.0, 110.0, 110.5),  # Below W-PP
        ]
        df_d = _build_three_month_daily_bars(
            oct_range=(100.0, 110.0, 95.0, 102.0),
            nov_range=(102.0, 125.0, 101.0, 122.0),
            dec_bars=dec_bars,
        )
        oct_piv = _compute_floor_pivot_dict(110.0, 95.0, 102.0)
        res = evaluate_stock_mr2_ms2_weekly_pivot(
            "TESTMR2", df_d, tol_pct=0.005, target_date=pd.Timestamp("2026-12-02")
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["Last_M_MR2"], oct_piv["R2"])
        self.assertTrue(res["Is_Last_M_MR2_Close"])
        self.assertTrue(res["Is_Curr_W_WPP_Daily_Match"])
        self.assertTrue(res["Is_Setup1_Match"])
        self.assertEqual(res["Setup1_Touch_Date"], "2026-12-01")
        self.assertEqual(res["Setup1_Close_Source"], "Daily Close (2026-12-01)")
        self.assertEqual(res["Setup1_Daily_Close"], 111.6)
        self.assertFalse(res["Is_Setup2_Strict"])

    def test_fails_when_daily_close_below_wpp_and_ignores_prior_week(self):
        # Week 1 (Nov 30-Dec 4) has Low ~101.5 (Nov 30), High 127.0, Close 123.0 -> W2_PP ~117.17
        # Week 2 (current week 2026-12-08) intraday highs touch 124 (> W2_PP), while Daily Close < W2_PP*(1-tol)
        dec_bars = [
            ("2026-12-01", 121.0, 124.0, 120.0, 123.0),
            ("2026-12-02", 123.0, 125.0, 122.0, 124.0),
            ("2026-12-03", 124.0, 126.0, 122.0, 125.0),
            ("2026-12-04", 125.0, 127.0, 121.0, 123.0),
            ("2026-12-07", 120.0, 125.0, 114.0, 115.0),  # Intraday > W2_PP, but Daily Close 115 < 117.17
            ("2026-12-08", 115.5, 124.0, 113.0, 114.5),  # Daily Close 114.5 < 117.17 -> Must FAIL current week!
        ]
        df_d = _build_three_month_daily_bars(
            oct_range=(100.0, 110.0, 95.0, 102.0),
            nov_range=(102.0, 125.0, 101.0, 122.0),
            dec_bars=dec_bars,
        )
        res = evaluate_stock_mr2_ms2_weekly_pivot(
            "NOMATCH", df_d, tol_pct=0.005, target_date=pd.Timestamp("2026-12-08")
        )
        self.assertTrue(res["Is_Last_M_MR2_Close"])
        self.assertFalse(res["Is_Curr_W_WPP_Daily_Match"])
        self.assertFalse(res["Is_Setup1_Match"])

    def test_setup2_ms2_close_and_live_price_reclaim_weekly_pivot(self):
        # Oct: H=110, L=95, C=102 -> PP=102.33, S2 = 102.33 - 15 = 87.33
        # Nov close = 84.0 <= 87.33 (Passes Last-M MS2 Close)
        dec_bars = [
            ("2026-12-01", 84.0, 86.0, 83.5, 85.0),
            ("2026-12-04", 85.0, 92.0, 84.5, 86.0),  # Daily close below W_PP (~87.7), live LTP=93.0 above W_PP!
        ]
        df_d = _build_three_month_daily_bars(
            oct_range=(100.0, 110.0, 95.0, 102.0),
            nov_range=(98.0, 100.0, 82.0, 84.0),
            dec_bars=dec_bars,
        )
        res = evaluate_stock_mr2_ms2_weekly_pivot(
            "TESTMS2", df_d, ltp=93.0, tol_pct=0.005, target_date=pd.Timestamp("2026-12-04")
        )
        self.assertIsNotNone(res)
        self.assertTrue(res["Is_Last_M_MS2_Close"])
        self.assertTrue(res["Is_Curr_W_WPP_Daily_Match"])
        self.assertTrue(res["Is_Setup2_Strict"])
        self.assertTrue(res["Is_Setup2_Broad"])
        self.assertEqual(res["Setup2_Week_Close"], 93.0)
        self.assertEqual(res["Setup2_Close_Source"], "Live LTP (2026-12-04)")
        self.assertEqual(res["Setup2_Match_Date"], "2026-12-04")

    def test_scan_universe_with_dict_cache(self):
        dec1 = [("2026-12-01", 121.0, 122.0, 111.5, 119.0), ("2026-12-04", 119.0, 124.0, 118.0, 123.0)]
        dec2 = [("2026-12-01", 84.0, 86.0, 83.5, 85.0), ("2026-12-04", 85.0, 92.0, 84.5, 91.5)]
        cache = {
            "SYM_A": _build_three_month_daily_bars(oct_range=(100.0, 110.0, 95.0, 102.0), nov_range=(102.0, 125.0, 101.0, 122.0), dec_bars=dec1),
            "SYM_B": _build_three_month_daily_bars(oct_range=(100.0, 110.0, 95.0, 102.0), nov_range=(98.0, 100.0, 82.0, 84.0), dec_bars=dec2),
        }
        df_scan = scan_universe_mr2_ms2_weekly_pivot(
            ["SYM_A", "SYM_B"],
            daily_cache=cache,
            tol_pct=0.005,
            target_date=pd.Timestamp("2026-12-04"),
        )
        self.assertEqual(len(df_scan), 2)
        a_row = df_scan[df_scan["Symbol"] == "SYM_A"].iloc[0]
        b_row = df_scan[df_scan["Symbol"] == "SYM_B"].iloc[0]
        self.assertTrue(bool(a_row["Is_Setup1_Match"]))
        self.assertTrue(bool(b_row["Is_Setup2_Strict"]))


if __name__ == "__main__":
    unittest.main()
