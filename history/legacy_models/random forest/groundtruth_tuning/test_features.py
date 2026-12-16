"""Offline synthetic checks: no group GroundTruth data required."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import improve_models as m

class FeatureTests(unittest.TestCase):
    def setUp(self):
        dates=pd.date_range('2024-01-01',periods=22,freq='W-MON')
        self.gt=pd.DataFrame({'SKU_ID':['S1']*22,'WeekStart':dates,'WeeklyQuantity':[np.nan if i in [1,8] else float(i+1) for i in range(22)]})
        target=dates[17]
        self.frame=pd.DataFrame({'SKU_ID':['S1'],'target_week':[target],'origin_week':[target-pd.Timedelta(weeks=1)],'lag_1':[17.0],'lag_2':[16.0],'lag_3':[15.0],'mean_3':[16.0],'std_3':[np.std([17,16,15])],'week_sin':[0.0],'week_cos':[1.0]})
    def test_calendar_lags_and_unknowns(self):
        out=m.enrich(self.frame,self.gt).iloc[0]
        self.assertEqual(out.past_4,14.0)
        self.assertTrue(np.isnan(out.past_9))
        self.assertEqual(out.known_13,12)
    def test_future_perturbation(self):
        before=m.enrich(self.frame,self.gt)
        mutated=self.gt.copy();mutated.loc[mutated.WeekStart.ge(self.frame.target_week.iloc[0]),'WeeklyQuantity']=999999
        after=m.enrich(self.frame,mutated)
        pd.testing.assert_frame_equal(before[m.EXT],after[m.EXT])
    def test_observed_mean_excludes_target(self):
        out=m.enrich(self.frame,self.gt).iloc[0]
        history=self.gt.loc[self.gt.WeekStart.lt(self.frame.target_week.iloc[0]),'WeeklyQuantity'].dropna()
        self.assertAlmostEqual(out.historical_positive_mean,history.mean())
        self.assertEqual(out.history_observed_count,len(history))
    def test_allowlist_and_metric(self):
        self.assertNotIn('actual_quantity',m.EXT)
        self.assertNotIn('split',m.EXT)
        self.assertAlmostEqual(m.metric([100,50,50],[90,70,40])['wape'],.2)
        self.assertIsNone(m.metric([0,0],[1,2])['wape'])

if __name__=='__main__':unittest.main()
