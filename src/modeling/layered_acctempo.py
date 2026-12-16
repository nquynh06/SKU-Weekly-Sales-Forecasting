"""Measure adapted AccTEMPO across actual Bronze, Silver and Gold inputs."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from src.workflow.features import KEYS,TARGET
from src.workflow.io import csv_write,json_write
from src.workflow.contracts import fingerprint
from src.workflow.auxiliary_classification import (RecurrentProbe,classification_metrics,fit_tier_edges,
    tier_labels,phase_prefix,sanity_scores)
from src.workflow.quality import acc_tempo


def build_layer_histories(snapshot,baseline_run,four_run,config,options):
    snapshot=Path(snapshot);base=Path(baseline_run);four=Path(four_run)
    from deltalake import DeltaTable
    silver=DeltaTable(str(base/'lakehouse/silver/sku_week')).to_pandas()
    bronze_lines=pd.read_csv(snapshot/'SalesOrderLines.csv',dtype='string')
    bronze_orders=pd.read_csv(snapshot/'SalesOrders.csv',dtype='string')
    # Preserve the 845 duplicate raw order headers as duplicated source records.
    raw=bronze_lines.merge(bronze_orders[['SalesOrderID','OrderDate']],on='SalesOrderID',how='inner')
    raw['SKU_ID']=raw.SKU_ID.astype('string')
    raw['WeekStart']=pd.to_datetime(raw.OrderDate,errors='coerce',format='mixed').dt.to_period('W-SUN').dt.start_time
    raw['Quantity']=pd.to_numeric(raw.Quantity,errors='coerce')
    raw=raw.loc[raw.WeekStart.between(pd.Timestamp(config['start_week']),pd.Timestamp(config['end_week'])) &
        raw.Quantity.gt(0) & np.isfinite(raw.Quantity)].copy()
    bronze=raw.groupby(KEYS,as_index=False).Quantity.sum().rename(columns={'Quantity':TARGET})
    gold=pd.read_parquet(four/'RESEARCH_RECOVERED/shared_features.parquet')
    if 'history_estimate' not in gold:raise ValueError('Gold recovery history estimate is missing')
    gold=gold[KEYS+[TARGET,'history_estimate']].copy()
    gold['layer_quantity']=gold[TARGET].where(gold[TARGET].notna(),gold.history_estimate)
    silver=silver[KEYS+[TARGET]].copy()
    start,end=pd.Timestamp(config['start_week']),pd.Timestamp(config['end_week'])
    calendar=pd.date_range(start,end,freq='W-MON');skus=sorted(silver.SKU_ID.astype('string').unique())
    grid=pd.MultiIndex.from_product([skus,calendar],names=KEYS).to_frame(index=False)
    panels={}
    for name,source,value in [('BRONZE',bronze,TARGET),('SILVER',silver,TARGET),('GOLD',gold,'layer_quantity')]:
        panel=grid.merge(source[KEYS+[value]],on=KEYS,how='left',validate='one_to_one')
        panel=panel.rename(columns={value:'layer_quantity'})
        panel=panel.merge(silver,on=KEYS,how='left',validate='one_to_one',suffixes=('','_target'))
        panel[TARGET]=panel[TARGET].astype(float)
        panels[name]=panel
    # Assert identical labels for every stage; only input histories differ.
    for name,panel in panels.items():
        np.testing.assert_allclose(panel[TARGET],panels['SILVER'][TARGET],equal_nan=True)
    cohort=panels['SILVER'][KEYS+[TARGET]].copy()
    cohort['calendar_index']=cohort.groupby('SKU_ID').cumcount()
    cohort=cohort.loc[cohort[TARGET].notna() & cohort.calendar_index.ge(options['history_weeks']),KEYS]
    outputs={}
    for name,panel in panels.items():
        group=panel.groupby('SKU_ID',sort=False).layer_quantity
        for lag in range(options['history_weeks'],0,-1):panel[f'history_lag_{lag}']=group.shift(lag)
        outputs[name]=panel.merge(cohort,on=KEYS,how='inner',validate='one_to_one')
    return outputs


def run_layered_acctempo(layer_panels,config,policy,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'models').mkdir()
    options=policy['auxiliary'];columns=[f'history_lag_{lag}' for lag in range(options['history_weeks'],0,-1)]
    reference=layer_panels['SILVER'].sort_values(KEYS).reset_index(drop=True)
    base=reference[KEYS+[TARGET]].copy()
    base['split']=np.select([base.WeekStart.le(pd.Timestamp(config['train_end'])),base.WeekStart.le(pd.Timestamp(config['validation_end']))],['train','validation'],default='test')
    train=base.split.eq('train');validation=base.split.eq('validation');test=base.split.eq('test')
    edges=fit_tier_edges(base[TARGET],train);base['auxiliary_tier']=tier_labels(base[TARGET],edges)
    prior=np.bincount(base.loc[train,'auxiliary_tier'],minlength=3)/train.sum()
    contract={'task':'EARLY_THREE_TIER_CLASSIFICATION_FIXED_SILVER_LABELS_ACROSS_BRONZE_SILVER_GOLD_INPUTS',
        'class_edges_fit_on_train_only':edges.tolist(),'classes':['LOW','MID','HIGH'],
        'phase_weights':options['phase_weights'],'class_prior_train':prior.tolist(),
        'phase_definition':'Oldest chronological slots of the same 13-week pre-label history window',
        'class_labels_source':'Silver sku_week verified observed labels; no missing target imputed',
        'cohorts':{},'layers':{}}
    evidence=[];predictions=[];search=[]
    for split,mask in [('train',train),('validation',validation),('test',test)]:
        contract['cohorts'][split]={'n':int(mask.sum()),'keys_sha256':fingerprint(base.loc[mask],KEYS)}
    input_rows=[]
    for layer,panel in layer_panels.items():
        panel=panel.sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(panel[KEYS+[TARGET]],base[KEYS+[TARGET]],check_dtype=False)
        x=panel[columns].to_numpy(dtype=float)
        contract['layers'][layer]={'input_source':{'BRONZE':'raw SalesOrderLines joined to raw SalesOrders by order date; raw statuses and duplicates retained','SILVER':'cleaned Silver sku_week panel; unknown weeks retained as missing','GOLD':'RECOVERED Gold history estimate; observed labels retained and missing history uses frozen estimate'}[layer],
            'known_input_fraction':float(np.isfinite(x).mean()),'cohort_sha256':fingerprint(panel,KEYS)}
        panel_rows=base.copy()
        panel_rows['layer']=layer
        for col in columns:panel_rows[col]=panel[col].to_numpy()
        input_rows.append(panel_rows)
        for phase,fraction in options['phases'].items():
            xp=phase_prefix(x,fraction);missing=np.isfinite(xp)
            probe=LogisticRegression(max_iter=500,random_state=options['seed']).fit(missing[train].astype(float),base.loc[train,'auxiliary_tier'])
            joblib.dump(probe,output/'models'/f'{layer}_{phase}_missingness_probe.joblib')
            for family in options['models']:
                print(f'  AccTEMPO layer {layer}/{phase}/{family}',flush=True)
                model=RecurrentProbe(family,layer,options).fit(xp[train],base.loc[train,'auxiliary_tier'],xp[validation],base.loc[validation,'auxiliary_tier'])
                path=output/'models'/f'{layer}_{phase}_{family}.joblib';joblib.dump(model,path)
                json_write(output/f'{layer}_{phase}_{family}_curve.json',model.history_)
                search.append({'layer':layer,'phase':phase,'model':family,'best_epoch':model.best_epoch_,
                    'fit_seconds':model.fit_seconds_,'selection':'Validation macro-F1'})
                for split,mask in [('validation',validation),('test',test)]:
                    p=model.predict_proba(xp[mask]);prior_auc=roc_auc_score(base.loc[mask,'auxiliary_tier'],probe.predict_proba(missing[mask].astype(float)),multi_class='ovr',average='macro',labels=[0,1,2])
                    metrics=classification_metrics(base.loc[mask,'auxiliary_tier'].to_numpy(),p)
                    sanity=sanity_scores(p,prior,model.effective_mask(xp[mask]),prior_auc)
                    evidence.append({'layer':layer,'phase':phase,'model':family,'split':split,**metrics,**sanity})
                    rows=base.loc[mask,KEYS+['auxiliary_tier']].copy();rows['layer']=layer;rows['phase']=phase;rows['model']=family;rows['split']=split
                    for k in range(3):rows[f'p{k}']=p[:,k]
                    predictions.append(rows)
                np.testing.assert_allclose(model.predict_proba(xp[test][:64]),joblib.load(path).predict_proba(xp[test][:64]),atol=1e-10)
    result=pd.DataFrame(evidence);csv_write(result,output/'measured_evidence.csv')
    pred=pd.concat(predictions,ignore_index=True);pred.to_parquet(output/'class_predictions.parquet',index=False)
    pd.concat(input_rows,ignore_index=True).to_parquet(output/'layered_inputs.parquet',index=False)
    csv_write(pd.DataFrame(search),output/'validation_search.csv')
    aggregates=[]
    for split in ('validation','test'):
        for layer,block in result.loc[result.split.eq(split)].groupby('layer'):
            m3,m2,m1=acc_tempo(block.rename(columns={'layer':'variant'}),phase_weights=options['phase_weights'])
            csv_write(m3,output/f'{split}_{layer}_M3.csv');csv_write(m2,output/f'{split}_{layer}_M2.csv')
            one=m1.rename(columns={'variant':'layer'});one['split']=split;aggregates.append(one)
    summary=pd.concat(aggregates,ignore_index=True);csv_write(summary,output/'layer_acctempo_m1.csv')
    json_write(output/'layer_contract.json',contract)
    selected=summary.loc[summary.split.eq('validation')].sort_values('AccTEMPO_M1',ascending=False).iloc[0].layer
    json_write(output/'selection.json',{'selection_metric':'Validation AccTEMPO_M1','selected_input_layer':selected,
        'test_used_for_selection':False,'main_regression_models_unchanged':True})
    return result,summary,contract
