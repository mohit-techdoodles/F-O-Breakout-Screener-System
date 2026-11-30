import unittest
import pandas as pd
import numpy as np
from monthly_pivot_engine import (
    calculate_monthly_pivots,
    evaluate_stock_monthly_levels,
    scan_universe_monthly_levels
)

class TestMonthlyPivotEngine(unittest.TestCase):
    def setUp(self):
        # Create 3 months of daily data (e.g. Sept, Oct, Nov)
        dates = pd.date_range(start='2026-09-01', end='2026-11-28', freq='B')
        n = len(dates)
        # Synthetic daily price series
        np.random.seed(42)
        base_price = 1000.0
        prices = [base_price]
        for _ in range(n - 1):
            prices.append(prices[-1] + np.random.uniform(-10, 10))
        
        df = pd.DataFrame({
            'Open': [p - 2.0 for p in prices],
            'High': [p + 15.0 for p in prices],
            'Low': [p - 15.0 for p in prices],
            'Close': prices,
            'Volume': [100000] * n
        }, index=dates)
        self.df_d = df

    def test_calculate_monthly_pivots_math(self):
        # Let's calculate for target date in November 2026
        target_date = pd.Timestamp('2026-11-15')
        pivots = calculate_monthly_pivots(self.df_d, target_date=target_date)
        self.assertIsNotNone(pivots)
        
        # Verify October 2026 was used
        oct_data = self.df_d[self.df_d.index.month == 10]
        exp_h = oct_data['High'].max()
        exp_l = oct_data['Low'].min()
        exp_c = oct_data['Close'].iloc[-1]
        
        exp_pp = (exp_h + exp_l + exp_c) / 3.0
        exp_r1 = 2.0 * exp_pp - exp_l
        exp_s1 = 2.0 * exp_pp - exp_h
        exp_r2 = exp_pp + (exp_h - exp_l)
        exp_s2 = exp_pp - (exp_h - exp_l)
        
        self.assertAlmostEqual(pivots['Monthly_PP'], round(exp_pp, 2), places=2)
        self.assertAlmostEqual(pivots['Monthly_R1'], round(exp_r1, 2), places=2)
        self.assertAlmostEqual(pivots['Monthly_S1'], round(exp_s1, 2), places=2)
        self.assertAlmostEqual(pivots['Monthly_R2'], round(exp_r2, 2), places=2)
        self.assertAlmostEqual(pivots['Monthly_S2'], round(exp_s2, 2), places=2)

    def test_evaluate_stock_monthly_levels_zones(self):
        target_date = pd.Timestamp('2026-11-15')
        pivots = calculate_monthly_pivots(self.df_d, target_date=target_date)
        r2 = pivots['Monthly_R2']
        s2 = pivots['Monthly_S2']
        
        # Test above R2
        eval_breakout = evaluate_stock_monthly_levels(
            'TEST', self.df_d, ltp=r2 + 50.0, target_date=target_date
        )
        self.assertEqual(eval_breakout['Zone_Category'], 'Breakout_R2')
        self.assertTrue(eval_breakout['Is_Macro_Breakout'])
        
        # Test below S2
        eval_breakdown = evaluate_stock_monthly_levels(
            'TEST', self.df_d, ltp=s2 - 50.0, target_date=target_date
        )
        self.assertEqual(eval_breakdown['Zone_Category'], 'Breakdown_S2')
        self.assertTrue(eval_breakdown['Is_Macro_Breakdown'])

    def test_camarilla_toggle(self):
        target_date = pd.Timestamp('2026-11-15')
        res_no_cam = evaluate_stock_monthly_levels(
            'TEST', self.df_d, ltp=1000.0, include_camarilla=False, target_date=target_date
        )
        self.assertNotIn('Monthly_Cam_H3', res_no_cam)
        
        res_cam = evaluate_stock_monthly_levels(
            'TEST', self.df_d, ltp=1000.0, include_camarilla=True, target_date=target_date
        )
        self.assertIn('Monthly_Cam_H3', res_cam)
        self.assertIn('Monthly_Cam_H4', res_cam)
        self.assertIn('Monthly_Cam_L3', res_cam)
        self.assertIn('Monthly_Cam_L4', res_cam)

    def test_scan_universe(self):
        cache = {'STOCK_A': self.df_d, 'STOCK_B': self.df_d}
        df_scan = scan_universe_monthly_levels(['STOCK_A', 'STOCK_B'], daily_cache=cache)
        self.assertEqual(len(df_scan), 2)
        self.assertIn('Nearest_Level', df_scan.columns)
        self.assertIn('Monthly_R1', df_scan.columns)

if __name__ == '__main__':
    unittest.main()
