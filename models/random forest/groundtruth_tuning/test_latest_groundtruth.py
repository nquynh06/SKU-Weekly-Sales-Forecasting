from pathlib import Path
import sys,tempfile,unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_latest_groundtruth as r

class LatestGroundTruthTests(unittest.TestCase):
 def fixture(self,root):
  weeks=pd.date_range('2024-01-01',periods=24,freq='W-MON')
  quantities=[float(i+1) if i!=15 else np.nan for i in range(24)]
  gt=pd.DataFrame({'SKU_ID':['S']*24,'WeekStart':weeks,'WeeklyQuantity':quantities,'label_status':['unverified_no_sale' if pd.isna(q) else 'observed_positive' for q in quantities]})
  gt.to_csv(root/'ground_truth.csv',index=False)
  for name,indices in [('train',slice(0,14)),('validation',slice(14,19)),('test',slice(19,24))]:gt.iloc[indices].to_csv(root/f'{name}.csv',index=False)
  return gt
 def test_lag_keeps_null_and_ma4_strict(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);self.fixture(root);frame,_=r.load(root)
   after=frame.loc[frame.target_week.eq(pd.Timestamp('2024-04-22'))].iloc[0]
   self.assertTrue(pd.isna(after.lag_1));self.assertTrue(pd.isna(after.MA4))
   self.assertTrue(after.origin_eligible)
 def test_future_perturbation_not_change_past_features(self):
  with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
   aa=Path(a);bb=Path(b);gt=self.fixture(aa);self.fixture(bb)
   cutoff=pd.Timestamp('2024-05-13')
   for name in ['ground_truth','train','validation','test']:
    df=pd.read_csv(bb/f'{name}.csv',parse_dates=['WeekStart']);df.loc[df.WeekStart.gt(cutoff),'WeeklyQuantity']=9999;df.to_csv(bb/f'{name}.csv',index=False)
   first,_=r.load(aa);second,_=r.load(bb)
   pd.testing.assert_frame_equal(first.loc[first.origin_week.le(cutoff),r.EXT],second.loc[second.origin_week.le(cutoff),r.EXT])
 def test_common_cohort_metrics(self):
  f=pd.DataFrame({'actual_quantity':[1.,2.,np.nan],'SKU_ID':['A','B','C'],'a':[1.,np.nan,2.],'b':[2.,2.,np.nan]})
  result=r.evaluate(f,['a','b'])
  self.assertEqual(result[0]['common_rows'],1);self.assertEqual(result[1]['own_scored_rows'],2)
  self.assertEqual(result[0]['mae'],0);self.assertEqual(result[1]['mae'],1)

 def test_nonfinite_prediction_not_scored(self):
  f=pd.DataFrame({'actual_quantity':[1.,2.],'SKU_ID':['A','B'],'a':[np.inf,2.],'b':[1.,2.]})
  result=r.evaluate(f,['a','b'])
  self.assertEqual(result[0]['common_rows'],1)
  self.assertEqual(result[0]['own_scored_rows'],1)
  self.assertEqual(result[1]['own_scored_rows'],2)
 def test_no_labels_coverage_is_none(self):
  f=pd.DataFrame({'actual_quantity':[np.nan],'SKU_ID':['A'],'a':[1.]})
  result=r.evaluate(f,['a'])[0]
  self.assertIsNone(result['prediction_coverage_on_labels'])
  self.assertIsNone(result['wape'])

if __name__=='__main__':unittest.main()
