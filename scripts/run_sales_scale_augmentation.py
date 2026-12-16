from __future__ import annotations
import json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.workflow.io import csv_write, json_write, sha256
from src.workflow.modeling import estimator, metrics
from src.enrich.augmentation import augment_sales_training

ROOT=Path.cwd()
BASE=Path('artifacts/four_models/20261214T200105032439Z/RESEARCH_RECOVERED')
FEATURES_PATH=BASE/'shared_features.parquet'
BUNDLE_PATH=Path('artifacts/missing_weeks/20261214T194633599912Z/main/HGB_RECOVERED.joblib')
SEEDS=(317,318,319)
RANGES={'scale_0.90_1.10':(.90,1.10),'scale_0.75_1.25':(.75,1.25)}

def main():
    if not FEATURES_PATH.exists() or not BUNDLE_PATH.exists():
        raise FileNotFoundError('Expected verified common RECOVERED feature run and HGB bundle')
    frame=pd.read_parquet(FEATURES_PATH)
    bundle=joblib.load(BUNDLE_PATH)
    features=bundle['features']
    from src.enrich.augmentation import SCALE_COLUMNS
    scale_cols=[c for c in SCALE_COLUMNS if c in features and c in frame]
    config={**bundle['config'],'threads':2}
    params=bundle['model'].steps[-1][1].get_params()
    hgb_params={k:params[k] for k in ['max_iter','max_leaf_nodes','learning_rate','l2_regularization','min_samples_leaf','max_bins'] if k in params}
    tr=frame.split.eq('train') & frame.eligible & frame.WeeklyQuantity.notna()
    va=frame.split.eq('validation') & frame.eligible & frame.WeeklyQuantity.notna()
    te=frame.split.eq('test') & frame.eligible & frame.WeeklyQuantity.notna()
    if not tr.any() or not va.any() or not te.any(): raise ValueError('Train/validation/test labeled eligible cohort is empty')
    outbase=Path('artifacts/data_improvement'); run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=outbase/run_id; out.mkdir(parents=True,exist_ok=False)
    rows=[]; predictions=[]; start=time.perf_counter()
    # Match each augmented replicate to an unaugmented replicate with the same
    # estimator seed, so the comparison is paired and does not privilege seed 317.
    variants=[('baseline',None,seed) for seed in SEEDS] + [(name, limits, seed) for name,limits in RANGES.items() for seed in SEEDS]
    for name, limits, seed in variants:
        train=frame.loc[tr,features].copy(); target=frame.loc[tr,'WeeklyQuantity'].astype(float).copy()
        if limits:
            train,target=augment_sales_training(frame.loc[tr],features,target='WeeklyQuantity',seed=seed,
                low=limits[0],high=limits[1])
        model=estimator('HGB',hgb_params,{**config,'seed':seed})
        model.fit(train,target)
        for split,mask in [('validation',va),('test',te)]:
            actual=frame.loc[mask,'WeeklyQuantity'].astype(float)
            pred=np.maximum(0,model.predict(frame.loc[mask,features]))
            m=metrics(actual,pred)
            rows.append({'variant':name,'seed':seed if seed is not None else config['seed'],'split':split,
              'fit_rows':len(train),'synthetic_rows':len(train)-int(tr.sum()),'scaled_feature_count':len(scale_cols),**m})
            predictions.append(pd.DataFrame({'variant':name,'seed':seed if seed is not None else config['seed'],
              'split':split,'SKU_ID':frame.loc[mask,'SKU_ID'].to_numpy(),'WeekStart':frame.loc[mask,'WeekStart'].to_numpy(),
              'actual':actual.to_numpy(),'prediction':pred}))
        print(f'{name} seed={seed}: val_mae={rows[-2]["mae"]:.6f} test_mae={rows[-1]["mae"]:.6f}',flush=True)
    score=pd.DataFrame(rows); pred=pd.concat(predictions,ignore_index=True)
    csv_write(score,out/'scores.csv'); csv_write(pred,out/'paired_predictions.csv')
    summary=score.groupby(['variant','split'],as_index=False).agg(mae_mean=('mae','mean'),mae_sd=('mae','std'),
      rmse_mean=('rmse','mean'),wape_mean=('wape_pct','mean'),fit_rows=('fit_rows','mean'),synthetic_rows=('synthetic_rows','mean'))
    csv_write(summary,out/'summary.csv')
    # Validation is the selection criterion; Test remains a post-selection description.
    val=summary.loc[summary.split.eq('validation')].sort_values(['mae_mean','mae_sd','variant'])
    winner=val.iloc[0].variant
    # Paired bootstrap over held-out weeks for selected augmentation versus baseline, seed by seed.
    paired=[]
    base=pred.loc[(pred.variant=='baseline') & pred.split.eq('test')].rename(columns={'prediction':'base_prediction'})
    for seed in SEEDS:
        cand=pred.loc[(pred.variant==winner) & (pred.seed==seed) & pred.split.eq('test')]
        base_seed=base.loc[base.seed.eq(seed)]
        joined=cand.merge(base_seed[['SKU_ID','WeekStart','actual','base_prediction']],on=['SKU_ID','WeekStart','actual'],validate='one_to_one')
        joined['delta_abs_error']=abs(joined.prediction-joined.actual)-abs(joined.base_prediction-joined.actual)
        week=joined.groupby('WeekStart').delta_abs_error.agg(['sum','count'])
        rng=np.random.default_rng(317+seed)
        pick=rng.integers(0,len(week),(5000,len(week)))
        boot=week['sum'].to_numpy()[pick].sum(1)/week['count'].to_numpy()[pick].sum(1)
        paired.append({'winner':winner,'seed':seed,'n_sku_weeks':len(joined),'delta_mae':joined.delta_abs_error.mean(),
          'ci95_low':np.quantile(boot,.025),'ci95_high':np.quantile(boot,.975)})
    csv_write(pd.DataFrame(paired),out/'winner_paired_test.csv')
    winner_test=summary.loc[(summary.variant==winner)&summary.split.eq('test')].iloc[0]
    base_test=summary.loc[(summary.variant=='baseline')&summary.split.eq('test')].iloc[0]
    evidence={'run_id':run_id,'status':'completed','baseline_run':str(BASE.parent.parent.resolve()),
      'bundle':str(BUNDLE_PATH.resolve()),'feature_count':len(features),'scaled_features':scale_cols,
      'augmentation':'one synthetic copy of each known eligible Train row; SKU-level coherent multiplicative scaling; no rows from Validation/Test used for fit',
      'ranges':RANGES,'selection':'lowest mean Validation MAE; Test not used for selection',
      'winner':winner,'validation_baseline_mae':float(val.loc[val.variant.eq('baseline'),'mae_mean'].iloc[0]),
      'validation_winner_mae':float(val.loc[val.variant.eq(winner),'mae_mean'].iloc[0]),
      'test_baseline_mae':float(base_test.mae_mean),'test_winner_mae':float(winner_test.mae_mean),
      'test_delta_mae':float(winner_test.mae_mean-base_test.mae_mean),
      'augmentation_accepted_for_main_pipeline':bool(winner!='baseline' and (pd.DataFrame(paired).ci95_high<0).all()),
      'limitation':'Synthetic magnitude changes are sensitivity scenarios, not newly observed labels; historical Test is previously inspected.',
      'elapsed_seconds':time.perf_counter()-start,
      'source_hashes':{str(p):sha256(p) for p in [FEATURES_PATH,BUNDLE_PATH,Path(__file__)]}}
    json_write(out/'manifest.json',evidence)
    json_write(outbase/'latest.json',{'run_id':run_id,'run_dir':str(out.resolve())})
    print(json.dumps(evidence,indent=2),flush=True)
if __name__=='__main__':main()
