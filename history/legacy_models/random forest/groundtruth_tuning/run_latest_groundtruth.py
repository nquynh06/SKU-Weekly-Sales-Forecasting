"""Evaluate RF against current repository ground_truth_splits, preserving NA."""
from pathlib import Path
import argparse,hashlib,json,time,sys,platform,subprocess
import numpy as np
import pandas as pd
import joblib,sklearn
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits
from improve_models import enrich,BASE,EXT,metric


def write_json(path,value):
 def clean(x):
  if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,np.generic):return clean(x.item())
  if isinstance(x,float) and not np.isfinite(x):return None
  return x
 path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def load(root):
 parts=[]
 for split in ['train','validation','test']:
  df=pd.read_csv(root/f'{split}.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
  if df.duplicated(['SKU_ID','WeekStart']).any():raise ValueError('Duplicate ground truth keys')
  if df.WeekStart.dt.day_of_week.ne(0).any():raise ValueError('WeekStart must be Monday')
  df['split']=split;parts.append(df)
 full=pd.concat(parts,ignore_index=True).sort_values(['SKU_ID','WeekStart']).reset_index(drop=True)
 if full.duplicated(['SKU_ID','WeekStart']).any():raise ValueError('Overlapping split keys')
 if not parts[0].WeekStart.max()<parts[1].WeekStart.min()<=parts[1].WeekStart.max()<parts[2].WeekStart.min():raise ValueError('Non chronological splits')
 gt=pd.read_csv(root/'ground_truth.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
 check=full.merge(gt,on=['SKU_ID','WeekStart'],suffixes=('_split','_gt'),validate='one_to_one',how='outer',indicator=True)
 if not check._merge.eq('both').all() or not np.allclose(check.WeeklyQuantity_split,check.WeeklyQuantity_gt,equal_nan=True):raise ValueError('Ground truth/splits mismatch')
 if not full.groupby('SKU_ID').WeekStart.apply(lambda s:s.diff().dropna().eq(pd.Timedelta(days=7)).all()).all():raise ValueError('Calendar gaps')
 f=full.rename(columns={'WeekStart':'target_week','WeeklyQuantity':'actual_quantity'}).copy()
 f['origin_week']=f.target_week-pd.Timedelta(days=7)
 lookup=gt.set_index(['SKU_ID','WeekStart']).WeeklyQuantity
 for lag in [1,2,3,4]:f[f'lag_{lag}']=lookup.reindex(pd.MultiIndex.from_arrays([f.SKU_ID,f.target_week-pd.Timedelta(weeks=lag)])).to_numpy()
 f['mean_3']=f[['lag_1','lag_2','lag_3']].mean(axis=1);f['std_3']=f[['lag_1','lag_2','lag_3']].std(axis=1,ddof=0)
 w=f.target_week.dt.isocalendar().week.to_numpy(dtype=float);f['week_sin']=np.sin(2*np.pi*w/52.1775);f['week_cos']=np.cos(2*np.pi*w/52.1775)
 f=enrich(f,gt)
 f['origin_eligible']=f.known_13.ge(1)
 f['MA4']=f[['lag_1','lag_2','lag_3','lag_4']].mean(axis=1).where(f[['lag_1','lag_2','lag_3','lag_4']].notna().all(axis=1))
 f['MA3']=f.mean_3.where(f[['lag_1','lag_2','lag_3']].notna().all(axis=1))
 f['naive']=f.lag_1
 return f,gt


def evaluate(frame,columns):
 labeled=pd.Series(np.isfinite(frame.actual_quantity.to_numpy(dtype=float)),index=frame.index);finite=pd.DataFrame(np.isfinite(frame[columns].to_numpy(dtype=float)),index=frame.index,columns=columns);common=labeled&finite.all(axis=1)
 results=[]
 for name in columns:
  own=labeled&finite[name];m=metric(frame.loc[own,'actual_quantity'],frame.loc[own,name],frame.loc[own,'SKU_ID']) if own.any() else {}
  c=metric(frame.loc[common,'actual_quantity'],frame.loc[common,name],frame.loc[common,'SKU_ID']) if common.any() else {}
  results.append({'model':name,'labeled_rows':int(labeled.sum()),'own_scored_rows':int(own.sum()),'prediction_coverage_on_labels':float(own.sum()/labeled.sum()) if labeled.any() else None,'own_mae':m.get('mae'),'own_rmse':m.get('rmse'),'own_wape':m.get('wape'),'common_rows':int(common.sum()),'mae':c.get('mae'),'rmse':c.get('rmse'),'wape':c.get('wape'),'macro_sku_mae':c.get('macro_sku_mae')})
 return results


def run(data_dir,output_dir):
 out=Path(output_dir);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
 frame,gt=load(Path(data_dir));train=frame.loc[frame.split.eq('train')&frame.actual_quantity.notna()&frame.origin_eligible];val=frame.loc[frame.split.eq('validation')].copy()
 configs=[{'n_estimators':180,'max_depth':12,'min_samples_leaf':10,'max_features':.6},{'n_estimators':160,'max_depth':8,'min_samples_leaf':10,'max_features':.8},{'n_estimators':200,'max_depth':16,'min_samples_leaf':5,'max_features':.8},{'n_estimators':200,'max_depth':12,'min_samples_leaf':20,'max_features':1.0},{'n_estimators':180,'max_depth':None,'min_samples_leaf':10,'max_features':.6},{'n_estimators':160,'max_depth':10,'min_samples_leaf':5,'max_features':.8}]
 rows=[];preds=[]
 validmask=val.actual_quantity.notna()&val.origin_eligible
 for i,params in enumerate(configs):
  est=RandomForestRegressor(random_state=317,n_jobs=2,**params)
  with threadpool_limits(limits=2):est.fit(train[EXT],train.actual_quantity);pred=np.maximum(0,est.predict(val.loc[val.origin_eligible,EXT]))
  p=pd.Series(np.nan,index=val.index);p.loc[val.origin_eligible]=pred
  row={'candidate':i,'params':params,**metric(val.loc[validmask,'actual_quantity'],p.loc[validmask],val.loc[validmask,'SKU_ID'])};rows.append(row);preds.append(p)
  write_json(out/'validation_search.json',rows);print('CANDIDATE',i,'valMAE',row['mae'],'WAPE',row['wape'],flush=True)
 selected=min(rows,key=lambda r:(r['mae'],r['candidate']))
 lock={'selection_metric':'validation MAE per docs/ground_truth_evaluation.md','selected':selected,'data_scope':'observed labels, unknown NA retained','eligibility':'at least1observed quantity in prior13 calendarweeks, determined at origin; no target-status filter for inference','test_used_for_selection':False,'seed':317}
 write_json(out/'locked_selection.json',lock)
 fitting=frame.loc[frame.split.isin(['train','validation'])&frame.actual_quantity.notna()&frame.origin_eligible]
 test=frame.loc[frame.split.eq('test')].copy()
 selected_model=RandomForestRegressor(random_state=317,n_jobs=2,**selected['params'])
 fixed_model=RandomForestRegressor(random_state=317,n_jobs=2,**configs[0])
 with threadpool_limits(limits=2):
  selected_model.fit(fitting[EXT],fitting.actual_quantity);fixed_model.fit(fitting[EXT],fitting.actual_quantity)
  for name,est in [('RF_selected',selected_model),('RF_previous_config',fixed_model)]:
   test[name]=np.nan;test.loc[test.origin_eligible,name]=np.maximum(0,est.predict(test.loc[test.origin_eligible,EXT]))
 # 7-feature control trains/scores only 3-known-history rows; nativeNaN not used to redefine its cohort.
 strict=frame[['lag_1','lag_2','lag_3']].notna().all(axis=1)
 basefit=frame.loc[frame.split.isin(['train','validation'])&frame.actual_quantity.notna()&strict]
 baseline=RandomForestRegressor(n_estimators=80,max_depth=10,min_samples_leaf=5,max_features=.8,random_state=317,n_jobs=2)
 mask=test[['lag_1','lag_2','lag_3']].notna().all(axis=1)
 with threadpool_limits(limits=2):baseline.fit(basefit[BASE],basefit.actual_quantity);test['RF_base7']=np.nan;test.loc[mask,'RF_base7']=np.maximum(0,baseline.predict(test.loc[mask,BASE]))
 models=['MA4','RF_base7','RF_previous_config','RF_selected']
 comparison=evaluate(test,models)
 pd.DataFrame(comparison).to_csv(out/'comparison.csv',index=False)
 keys=test[['SKU_ID','target_week']].rename(columns={'target_week':'WeekStart'})
 for name in models:
  exported=keys.copy();exported['y_pred']=test[name].to_numpy();exported.to_csv(out/f'predictions_{name}.csv',index=False,date_format='%Y-%m-%d')
 test[['SKU_ID','origin_week','target_week','actual_quantity','label_status','origin_eligible',*models]].to_parquet(out/'test_predictions.parquet',index=False)
 common=test.actual_quantity.notna()&test[models].notna().all(axis=1);weekly=[]
 for week,block in test.loc[common].groupby('target_week'):
  for name in models:weekly.append({'WeekStart':str(week.date()),'model':name,**metric(block.actual_quantity,block[name],block.SKU_ID)})
 pd.DataFrame(weekly).to_csv(out/'metrics_by_week.csv',index=False)
 artifacts=[]
 for name,est,columns in [('RF_selected',selected_model,EXT),('RF_previous_config',fixed_model,EXT),('RF_base7',baseline,BASE)]:
  path=out/f'{name}.joblib';joblib.dump({'model':est,'features':columns,'fit_target_through':str(fitting.target_week.max().date()),'sklearn_version':sklearn.__version__},path)
  reloaded=joblib.load(path);m=test.origin_eligible if columns==EXT else mask
  with threadpool_limits(limits=2):np.testing.assert_allclose(test.loc[m,name],np.maximum(0,reloaded['model'].predict(test.loc[m,columns])),atol=1e-12,rtol=1e-12)
  artifacts.append({'name':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
 pd.DataFrame({'feature':EXT,'importance':selected_model.feature_importances_}).sort_values('importance',ascending=False).to_csv(out/'importance.csv',index=False)
 new=gt.set_index(['SKU_ID','WeekStart']).WeeklyQuantity
 oldpath=Path('/home/hexx/Tài liệu/deepseek-harness/default-workspace/work/groundtruth_rf_20261128/input/GroundTruth/data/sku_week_ground_truth_provisional.csv')
 oldequal=None
 if oldpath.exists():
  old=pd.read_csv(oldpath,parse_dates=['WeekStart']).set_index(['SKU_ID','WeekStart']).WeeklyQuantity
  oldequal=bool(new.sort_index().index.equals(old.sort_index().index) and np.allclose(new.sort_index(),old.sort_index(),equal_nan=True))
 summary={'status':'completed','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parent,text=True).strip(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'data_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(data_dir)/f'{s}.csv' for s in ['ground_truth','train','validation','test']]},'old_zip_labels_identical':oldequal,'labels':{'rows':len(gt),'positive':int(gt.WeeklyQuantity.gt(0).sum()),'zero':int(gt.WeeklyQuantity.eq(0).sum()),'unknown':int(gt.WeeklyQuantity.isna().sum()),'units':float(gt.WeeklyQuantity.sum())},'split_counts':{s:{'grid_rows':len(g),'labeled_rows':int(g.actual_quantity.notna().sum()),'origin_eligible_rows':int(g.origin_eligible.sum())} for s,g in frame.groupby('split')},'training_rows':len(train),'refit_rows':len(fitting),'selected':selected,'test_comparison':comparison,'test_common_rows':int(common.sum()),'reload':'passed1e-12','artifact_hashes':artifacts,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},'elapsed_seconds':time.perf_counter()-start,'limitations':['zero labels still unverified; score observed positive only','same historical labels previously explored: not blind','own-row metrics differ in coverage; only common rows support ranking','earlier test actual may enter subsequent closed-origin history in rollingH1']}
 write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
 return summary

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('data/silver/legacy_lab/ground_truth_splits'));p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();run(a.data_dir,a.output_dir)
