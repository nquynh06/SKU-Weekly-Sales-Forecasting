"""Temporal RF improvement experiment on supplied positive-only pilot.

Selection: first13 validation weeks. Confirmation: remaining6 validation weeks.
No test target is scored until shortlist/config/blend rules are persisted.
"""
from pathlib import Path
import hashlib,json,time,sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'input/GroundTruth/data';OUT=ROOT/'experiment'
BASE=['lag_1','lag_2','lag_3','mean_3','std_3','week_sin','week_cos']
SEED=317

def save(name,value):
 (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
def metric(y,p,sku=None):
 y=np.asarray(y,float);p=np.asarray(p,float);e=p-y;den=y.sum()
 m={'rows':len(y),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e*e))),'wape':float(np.abs(e).sum()/den) if den else None,'bias':float(e.sum()/den) if den else None}
 if sku is not None:m['macro_sku_mae']=float(pd.DataFrame({'sku':np.asarray(sku),'error':np.abs(e)}).groupby('sku').error.mean().mean())
 return m

def enrich(frame,gt):
 """All quantities are prior calendar labels; unknowns stay missing, never 0."""
 f=frame.copy();lookup=gt.set_index(['SKU_ID','WeekStart']).WeeklyQuantity
 lagcols=[]
 for lag in range(1,14):
  col=f'past_{lag}';lagcols.append(col)
  f[col]=lookup.reindex(pd.MultiIndex.from_arrays([f.SKU_ID,f.target_week-pd.Timedelta(weeks=lag)])).to_numpy()
 for width in [4,8,13]:
  past=f[[f'past_{lag}' for lag in range(1,width+1)]]
  f[f'known_{width}']=past.notna().sum(axis=1)
  f[f'mean_{width}_known']=past.mean(axis=1)
  f[f'std_{width}_known']=past.std(axis=1,ddof=0)
 f['trend_3']=(f.lag_1-f.lag_3)/2
 f['cv_3']=f.std_3/(f.mean_3+1e-6)
 f['recent_vs_8']=f.mean_3/(f.mean_8_known+1e-6)
 f['month']=f.target_week.dt.month
 f['missing_past_4']=f.past_4.isna().astype(float)
 # Observed-only cumulative mean, shifted one week, does not impute unknown weeks.
 history=gt.sort_values(['SKU_ID','WeekStart']).copy()
 history['past_observed_count']=history.groupby('SKU_ID').WeeklyQuantity.transform(lambda s:s.notna().cumsum().shift(1,fill_value=0))
 history['past_observed_sum']=history.groupby('SKU_ID').WeeklyQuantity.transform(lambda s:s.fillna(0).cumsum().shift(1,fill_value=0))
 history['historical_positive_mean']=history.past_observed_sum/history.past_observed_count.replace(0,np.nan)
 h=history.set_index(['SKU_ID','WeekStart'])
 idx=pd.MultiIndex.from_arrays([f.SKU_ID,f.target_week])
 f['historical_positive_mean']=h.historical_positive_mean.reindex(idx).to_numpy()
 f['history_observed_count']=h.past_observed_count.reindex(idx).to_numpy()
 return f
EXT=BASE+['past_4','past_8','past_13','known_4','known_8','known_13','mean_4_known','mean_8_known','mean_13_known','std_4_known','std_8_known','std_13_known','trend_3','cv_3','recent_vs_8','month','missing_past_4','historical_positive_mean','history_observed_count']

def model_for(spec):
 params={k:v for k,v in spec.items() if k in ['n_estimators','max_depth','min_samples_leaf','max_features','min_samples_split']}
 family=spec['family']
 if family=='RF':est=RandomForestRegressor(random_state=SEED,n_jobs=2,**params)
 elif family=='ET':est=ExtraTreesRegressor(random_state=SEED,n_jobs=2,**params)
 else:est=HistGradientBoostingRegressor(max_iter=spec['iterations'],max_leaf_nodes=spec['leaves'],learning_rate=spec['lr'],min_samples_leaf=spec['min_samples_leaf'],l2_regularization=spec['l2'],early_stopping=False,random_state=SEED,loss=spec.get('loss','squared_error'))
 columns=BASE if spec['features']=='base' else EXT
 if spec.get('identity'):
  pre=ColumnTransformer([('numeric','passthrough',columns),('sku',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['SKU_ID'])],sparse_threshold=0)
  return Pipeline([('features',pre),('model',est)]),columns+['SKU_ID']
 return est,columns

def fitpredict(spec,train,validation):
 est,cols=model_for(spec);y=train.actual_quantity.to_numpy(float)
 if spec.get('log_target'):y=np.log1p(y)
 est.fit(train[cols],y)
 p=est.predict(validation[cols]);p=np.expm1(p) if spec.get('log_target') else p
 return est,np.maximum(0,p)

def main(data_dir=None, output_dir=None):
    global DATA, OUT
    if data_dir is not None: DATA=Path(data_dir).expanduser().resolve()
    if output_dir is not None: OUT=Path(output_dir).expanduser().resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();train=pd.read_csv(DATA/'train.csv',parse_dates=['origin_week','target_week']);val=pd.read_csv(DATA/'validation.csv',parse_dates=['origin_week','target_week'])
    gt=pd.read_csv(DATA/'sku_week_ground_truth_provisional.csv',usecols=['SKU_ID','WeekStart','WeeklyQuantity'],parse_dates=['WeekStart'])
    train=enrich(train,gt);val=enrich(val,gt)
    weeks=sorted(val.target_week.unique());select=val.target_week.isin(weeks[:13]);confirm=~select
    assert len(weeks)==19 and len(weeks[:13])==13
    save('protocol.json',{'data_scope':'positive-only provisional; never fill unknown with zero','base_features':BASE,'extended_features':EXT,'train_end':'2025-03-24','selection_validation_weeks':[str(pd.Timestamp(x).date()) for x in weeks[:13]],'confirmation_validation_weeks':[str(pd.Timestamp(x).date()) for x in weeks[13:]],'search_seed':SEED,'test_used_for_selection':False,'test_blind':'not claimed; historical data previously explored','primary_metric':'WAPE; macro MAE/weekly dispersion reported','budget':'30 candidates: 12 RF base + 6 RF extended + 2 RF identity/log + 6 HGB + 4 ExtraTrees; single seed317, no multi-seed stability claim'})
    records=[];predictions={};models={};specs={}
    def trial(name,spec):
     before=time.perf_counter()
     with threadpool_limits(limits=2):est,p=fitpredict(spec,train,val)
     ms=metric(val.loc[select,'actual_quantity'],p[select],val.loc[select,'SKU_ID']);mc=metric(val.loc[confirm,'actual_quantity'],p[confirm],val.loc[confirm,'SKU_ID'])
     row={'candidate':name,'family':spec['family'],'spec':spec,'selection':ms,'confirmation':mc,'seconds':time.perf_counter()-before}
     records.append(row);predictions[name]=p;models[name]=est;specs[name]=spec
     save('validation_search.json',records)
     print(name,'select_wape',round(ms['wape']*100,4),'confirm_wape',round(mc['wape']*100,4),'sec',round(row['seconds'],1),flush=True)

    # Original-like RF base first; not claiming exact reproduction without original config.
    trial('RF_pilot80',dict(family='RF',features='base',n_estimators=80,max_depth=10,min_samples_leaf=5,max_features=.8))
    configs=[(8,10,.8),(12,5,.8),(16,2,.8),(None,1,.8),(12,10,1.0),(16,5,.6),(24,2,.6),(None,5,1.0),(10,20,1.0),(20,10,.8),(None,2,1.0)]
    for i,(depth,leaf,mf) in enumerate(configs):
     trial(f'RF_base_{i:02}',dict(family='RF',features='base',n_estimators=160,max_depth=depth,min_samples_leaf=leaf,max_features=mf))
    # Evaluate engineered-history RF; missing values supported in tested sklearn.
    for i,(depth,leaf,mf) in enumerate([(12,5,.8),(16,5,.8),(None,5,.8),(12,10,.6),(20,2,1.0),(10,20,1.0)]):
     trial(f'RF_ext_{i:02}',dict(family='RF',features='extended',n_estimators=180,max_depth=depth,min_samples_leaf=leaf,max_features=mf))
    for i,(features,leaves,l2,loss,log) in enumerate([('base',15,1,'squared_error',False),('base',31,5,'poisson',False),('extended',15,5,'squared_error',False),('extended',31,10,'poisson',False),('extended',15,5,'squared_error',True),('extended',31,20,'squared_error',False)]):
     trial(f'HGB_{i:02}',dict(family='HGB',features=features,iterations=220,leaves=leaves,lr=.05,min_samples_leaf=30,l2=l2,loss=loss,log_target=log))
    for i,(depth,leaf) in enumerate([(16,5),(None,5),(None,2),(12,10)]):
     trial(f'ET_ext_{i:02}',dict(family='ET',features='extended',n_estimators=180,max_depth=depth,min_samples_leaf=leaf,max_features=.8))
    # Identity and log variants of the selection-best RF; chosen before looking at confirmation.
    rfbest=min((r for r in records if r['family']=='RF'),key=lambda r:r['selection']['wape'])
    bestspec=dict(rfbest['spec'])
    trial('RF_selected_identity',{**bestspec,'identity':True})
    trial('RF_selected_log',{**bestspec,'log_target':True})
    # Three RFs/family contenders shortlisted on selection period; confirmation chooses locked family representatives.
    short={}
    for family in ['RF','HGB','ET']:
     ranked=sorted([r for r in records if r['family']==family],key=lambda r:r['selection']['wape'])
     top=ranked[:3]
     chosen=min(top,key=lambda r:r['confirmation']['wape'])
     short[family]=chosen['candidate']
    rfname=short['RF'];hgbname=short['HGB'];etname=short['ET']
    # Blend weights chosen only on first13weeks; confirmation selects one predeclared blend family.
    blend_options=[]
    for other in [hgbname,etname]:
     best=None
     for weight in [0.0,.25,.5,.75,1.0]:
      p=weight*predictions[rfname]+(1-weight)*predictions[other]
      row={'other':other,'rf_weight':weight,'selection':metric(val.loc[select,'actual_quantity'],p[select]),'confirmation':metric(val.loc[confirm,'actual_quantity'],p[confirm])}
      if best is None or row['selection']['wape']<best['selection']['wape']:best=row
     blend_options.append(best)
    blend=min(blend_options,key=lambda r:r['confirmation']['wape'])
    rf_model=models[rfname]
    # Validation-only residual bias calibration, clipped factors; optional candidate alongside uncalibrated.
    factor=float(np.clip(val.loc[select,'actual_quantity'].sum()/predictions[rfname][select].sum(),.9,1.1))
    calpred=predictions[rfname]*factor
    calibration={'factor':factor,'selection':metric(val.loc[select,'actual_quantity'],calpred[select]),'confirmation':metric(val.loc[confirm,'actual_quantity'],calpred[confirm])}
    use_factor=factor if calibration['confirmation']['wape']<metric(val.loc[confirm,'actual_quantity'],predictions[rfname][confirm])['wape'] else 1.0
    locked={'selected_by_validation':short,'blend':blend,'rf_bias_factor':use_factor,'bias_trial':calibration,'candidates':specs,'test_access':'no test metrics computed before this file was saved','selection_time_seconds':time.perf_counter()-start}
    save('locked_selection.json',locked)
    # Persist validation predictions and fit metadata BEFORE final test load/scoring.
    vp=val[['SKU_ID','origin_week','target_week','actual_quantity']].copy()
    for name,p in predictions.items():vp[name]=p
    vp['validation_stage']=np.where(select,'selection','confirmation');vp.to_parquet(OUT/'validation_predictions.parquet',index=False)
    # Test is used once for reporting the locked alternatives. No subsequent tuning.
    test=pd.read_csv(DATA/'test.csv',parse_dates=['origin_week','target_week']);test=enrich(test,gt)
    combined=pd.concat([train,val],ignore_index=True)
    finalpred=test[['SKU_ID','origin_week','target_week','actual_quantity']].copy();test_results={};saved={}
    finalnames=['RF_pilot80',rfname,hgbname,etname]
    for name in dict.fromkeys(finalnames):
     with threadpool_limits(limits=2):est,p=fitpredict(specs[name],combined,test)
     finalpred[name]=p;saved[name]=est;test_results[name]=metric(test.actual_quantity,p,test.SKU_ID)
     joblib.dump({'model':est,'spec':specs[name],'columns':model_for(specs[name])[1],'trained_through':'2025-08-04','data_scope':'positive-only provisional'},OUT/f'{name}.joblib')
    for name,p in [('MA3',test.mean_3.to_numpy()),('naive',test.lag_1.to_numpy()),('RF_bias_calibrated',finalpred[rfname].to_numpy()*use_factor),('validation_selected_blend',blend['rf_weight']*finalpred[rfname].to_numpy()+(1-blend['rf_weight'])*finalpred[blend['other']].to_numpy())]:
     finalpred[name]=p;test_results[name]=metric(test.actual_quantity,p,test.SKU_ID)
    finalpred.to_parquet(OUT/'test_predictions_locked.parquet',index=False)
    save('test_metrics.json',test_results)
    # Weekly and volume errors describe locked results; never feed these back to search.
    weekly=[]
    for week,block in finalpred.groupby('target_week'):
     for name in test_results:weekly.append({'target_week':str(week.date()),'model':name,**metric(block.actual_quantity,block[name],block.SKU_ID)})
    pd.DataFrame(weekly).to_csv(OUT/'test_metrics_by_week.csv',index=False)
    summary={'status':'completed','scope':'pilot positive-only, NOT final whole-week forecast','data_status':'PROVISIONAL_BLOCKED remains','training_rows':len(train),'validation_rows':len(val),'test_rows':len(test),'searched_candidates':len(records),'locked_selection':{k:locked[k] for k in ['selected_by_validation','blend','rf_bias_factor']},'test_metrics':test_results,'elapsed_seconds':time.perf_counter()-start,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [DATA/'train.csv',DATA/'validation.csv',DATA/'test.csv']},'no_github_changes':True}
    save('summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Temporal tuning on provisional positive-only GroundTruth; never fill NA with zero')
    parser.add_argument('--data-dir',required=True,type=Path,help='Extracted GroundTruth/data folder')
    parser.add_argument('--output-dir',required=True,type=Path,help='New run directory; existing runs never overwritten')
    args=parser.parse_args()
    main(args.data_dir,args.output_dir)
