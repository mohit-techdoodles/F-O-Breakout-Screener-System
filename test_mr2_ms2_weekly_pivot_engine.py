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
    def test_setup1_mr2_close_and_curr_month_weekly_pivot_touch(self):
        # Oct: H=110, L=95, C=102 -> PP=102.33, R2 = 102.33 + 15 = 117.33
        # Nov close = 122.0 >= 117.33 (Passes Last-M MR2 Close)
        # In _build_three_month_daily_bars, week ending Nov 27 has H=122.5, L=101.5, C=112.0 -> Dec W1 Weekly PP = 112.0
        dec_bars = [
            ("2026-12-01", 121.0, 122.0, 111.5, 119.0),  # Low 111.5 <= Weekly PP (112.0) <= High 122.0 -> touched!
            ("2026-12-02", 119.0, 123.0, 118.5, 122.5),
            ("2026-12-03", 122.5, 124.0, 121.5, 123.5),
            ("2026-12-04", 123.5, 125.0, 122.5, 124.0),
        ]
        df_d = _build_three_month_daily_bars(
            oct_range=(100.0, 110.0, 95.0, 102.0),
            nov_range=(102.0, 125.0, 101.0, 122.0),
            dec_bars=dec_bars,
        )
        oct_piv = _compute_floor_pivot_dict(110.0, 95.0, 102.0)
        res = evaluate_stock_mr2_ms2_weekly_pivot(
            "TESTMR2", df_d, tol_pct=0.005, target_date=pd.Timestamp("2026-12-04")
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["Last_M_MR2"], oct_piv["R2"])
        self.assertTrue(res["Is_Last_M_MR2_Close"])
        self.assertTrue(res["Is_Curr_M_WPP_Touched"])
        self.assertTrue(res["Is_Setup1_Match"])
        self.assertEqual(res["Setup1_Touch_Date"], "2026-12-01")
        self.assertFalse(res["Is_Setup2_Strict"])

    def test_setup1_fails_when_only_nov_touched_wpp_not_dec(self):
        # Nov closed above MR2, but in Dec price gapped up and NEVER touched Weekly PP
        dec_bars = [
            ("2026-12-01", 125.0, 127.0, 124.0, 126.0),
            ("2026-12-02", 126.0, 128.0, 125.5, 127.5),
        ]
        df_d = _build_three_month_daily_bars(
            oct_range=(100.0, 110.0, 95.0, 102.0),
            nov_range=(102.0, 125.0, 101.0, 122.0),
            dec_bars=dec_bars,
        )
        res = evaluate_stock_mr2_ms2_weekly_pivot(
            "NOMATCH", df_d, tol_pct=0.005, target_date=pd.Timestamp("2026-12-04")
        )
        self.assertTrue(res["Is_Last_M_MR2_Close"])
        self.assertFalse(res["Is_Curr_M_WPP_Touched"])
        self.assertFalse(res["Is_Setup1_Match"])

    def test_setup2_ms2_close_and_live_price_reclaim_weekly_pivot(self):
        # Oct: H=110, L=95, C=102 -> PP=102.33, S2 = 102.33 - 15 = 87.33
        # Nov close = 84.0 <= 87.33 (Passes Last-M MS2 Close)
        dec_bars = [
            ("2026-12-01", 84.0, 86.0, 83.5, 85.0),
            ("2026-12-04", 85.0, 92.0, 84.5, 91.5),  # Live close 91.5 reclaims above Weekly PP (~87.7)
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
        self.assertTrue(res["Has_Curr_M_WPP_Close"])
        self.assertTrue(res["Is_Setup2_Strict"])
        self.assertTrue(res["Is_Setup2_Broad"])
        self.assertEqual(res["Setup2_Week_Close"], 93.0)
        self.assertEqual(res["Setup2_Close_Source"], "Live Price (Running Week)")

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
