"""Sealed supplementary operational evidence, SKU costs and auxiliary AccTEMPO."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.workflow.io import Lake,csv_write,json_write,sha256
from src.workflow.features import KEYS,TARGET
from src.workflow.source_audit import run_source_audit
from src.workflow.sku_costs import sku_cost_experiments
from src.workflow.auxiliary_classification import run_auxiliary,classification_metrics,sanity_scores,fit_tier_edges,tier_labels
from src.workflow.quality import acc_tempo


def verify_limitations(output,replay_models=True):
    output=Path(output);m=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='completed':raise ValueError('Extension is not complete')
    for path,digest in m['input_hashes'].items():
        if sha256(Path(path))!=digest:raise AssertionError(f'Changed input: {path}')
    for path,digest in m['output_hashes'].items():
        if sha256(output/path)!=digest:raise AssertionError(f'Changed extension output: {path}')
    from deltalake import DeltaTable
    for row in pd.read_csv(output/'reports/delta_tables.csv').itertuples():
        if DeltaTable(str(output/'lakehouse'/row.layer/row.table)).count()!=row.rows:raise AssertionError('Extension Delta count mismatch')
    policy=m['policy'];aux=output/'auxiliary'
    contract=json.loads((aux/'auxiliary_contract.json').read_text())
    inputs=pd.read_parquet(aux/'auxiliary_inputs.parquet')
    history=pd.read_parquet(Path(m['completed_run'])/'context/history.parquet').sort_values(KEYS).reset_index(drop=True)
    source=history.copy()
    columns=[f'history_lag_{lag}' for lag in range(policy['auxiliary']['history_weeks'],0,-1)]
    for lag,col in zip(range(policy['auxiliary']['history_weeks'],0,-1),columns):source[col]=source.groupby('SKU_ID')[TARGET].shift(lag)
    source=source.loc[source[TARGET].notna() & source.groupby('SKU_ID').cumcount().ge(policy['auxiliary']['history_weeks'])]
    pd.testing.assert_frame_equal(inputs[KEYS+[TARGET]+columns].reset_index(drop=True),source[KEYS+[TARGET]+columns].reset_index(drop=True),check_dtype=False)
    train=inputs.split.eq('train')
    cuts=fit_tier_edges(inputs[TARGET],train)
    np.testing.assert_allclose(cuts,contract['edges_train_only'])
    np.testing.assert_array_equal(inputs.auxiliary_tier,tier_labels(inputs[TARGET],cuts))
    prior=np.bincount(inputs.loc[train,'auxiliary_tier'],minlength=3)/train.sum()
    np.testing.assert_allclose(prior,contract['class_prior_train'])
    predictions=pd.read_parquet(aux/'class_predictions.parquet');rows=[];replayed=0
    for (split,phase,variant,family),block in predictions.groupby(['split','phase','variant','model'],sort=False):
        scope=inputs.loc[inputs.split.eq(split)]
        pd.testing.assert_frame_equal(block[KEYS].reset_index(drop=True),scope[KEYS].reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(block.auxiliary_tier,scope.auxiliary_tier)
        x=scope[contract['phases'][phase]['columns']].to_numpy(dtype=float)
        probe=joblib.load(aux/'models'/f'{phase}_missingness_probe.joblib')
        probe_auc=roc_auc_score(scope.auxiliary_tier,probe.predict_proba(np.isfinite(x).astype(float)),multi_class='ovr',average='macro',labels=[0,1,2])
        p=block[['p0','p1','p2']].to_numpy()
        if replay_models:
            model=joblib.load(aux/'models'/f'{phase}_{variant}_{family}.joblib')
            np.testing.assert_allclose(p,model.predict_proba(x),atol=1e-10);replayed+=1
        mask=np.isfinite(x) if variant=='RAW' else np.ones(x.shape,dtype=bool)
        rows.append({'split':split,'phase':phase,'variant':variant,'model':family,
            **classification_metrics(scope.auxiliary_tier,p),**sanity_scores(p,prior,mask,probe_auc)})
    measured=pd.read_csv(aux/'measured_evidence.csv');computed=pd.DataFrame(rows)
    idcols=['split','phase','variant','model']
    a=measured.sort_values(idcols).reset_index(drop=True);b=computed.sort_values(idcols).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[idcols],b[idcols])
    numeric=['macro_f1','balanced_accuracy','mcc','kappa','n','s_nan','s_maj_jsd','s_ent','s_drift','s_eff','s_leak','probe_macro_auc']
    np.testing.assert_allclose(a[numeric],b[numeric],atol=1e-10)
    for split in ('validation','test'):
        tables=acc_tempo(computed.loc[computed.split.eq(split)],phase_weights=policy['auxiliary']['phase_weights'])
        for level,table in zip(('M3','M2','M1'),tables):
            saved=pd.read_csv(aux/f'{split}_AccTEMPO_{level}.csv')
            ids=['variant']+(['phase'] if level!='M1' else [])+(['model'] if level=='M3' else [])
            expected=table.sort_values(ids).reset_index(drop=True);actual=saved.sort_values(ids).reset_index(drop=True)
            pd.testing.assert_frame_equal(actual[ids],expected[ids])
            np.testing.assert_allclose(actual[f'AccTEMPO_{level}'],expected[f'AccTEMPO_{level}'],atol=1e-10)
    four=Path(m['four_model_run']);economics=pd.read_csv(output/'audit/sku_economics_train.csv',dtype={'SKU_ID':'string'})
    costs=[]
    for case in m['cases']:
        frame=pd.read_parquet(four/case/'shared_features.parquet')
        prediction=pd.read_csv(four/case/'predictions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        costs.append(sku_cost_experiments(frame,prediction,economics,policy)[0].assign(case=case))
    saved=pd.read_csv(output/'reports/sku_cost_scenarios.csv');expected=pd.concat(costs,ignore_index=True)
    ids=['case','scenario','model','decision']
    saved=saved.sort_values(ids).reset_index(drop=True);expected=expected.sort_values(ids).reset_index(drop=True)
    pd.testing.assert_frame_equal(saved[ids],expected[ids])
    np.testing.assert_allclose(saved[['n','source_unit_total_loss','shortfall_units','surplus_units']],expected[['n','source_unit_total_loss','shortfall_units','surplus_units']],atol=1e-7)
    return {'status':'passed','output_hashes':len(m['output_hashes']),'auxiliary_metric_rows_recomputed':len(rows),
        'probability_model_replays':replayed,'sku_cost_rows_recomputed':len(expected),
        'unknown_labels_unchanged':int(history[TARGET].isna().sum())==m['unknown_labels'],
        'delta_tables':len(pd.read_csv(output/'reports/delta_tables.csv'))}


def finish_limitations(completed_run,output_base,policy_path):
    from .completion import verify_completion
    from src.modeling.four_models import verify_four_models
    completed_run=Path(completed_run).resolve();verify_completion(completed_run)
    cm=json.loads((completed_run/'manifest.json').read_text(encoding='utf-8'))
    four=Path(cm['four_model_run']);verify_four_models(four)
    fm=json.loads((four/'manifest.json').read_text());baseline=Path(cm['baseline_run'])
    policy_bytes=Path(policy_path).read_bytes();policy=json.loads(policy_bytes)
    output=Path(output_base).resolve()/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True,exist_ok=False)
    (output/'reports').mkdir();(output/'context').mkdir()
    (output/'context/evidence_extension.json').write_bytes(policy_bytes)
    paths=[completed_run/'manifest.json',completed_run/'context/history.parquet',four/'manifest.json',baseline/'silver/clean_sales_transactions.csv']
    paths+=list((baseline/'source_snapshot').glob('*.csv'))
    for case in fm['cases']:paths.extend([four/case/'shared_features.parquet',four/case/'predictions.csv'])
    code={str(p.resolve()):sha256(p) for p in Path('src').rglob('*.py')}
    m={'status':'running','completed_run':str(completed_run),'four_model_run':str(four),'baseline_run':str(baseline),
        'cases':fm['cases'],'policy':policy,'code_hashes':code,'input_hashes':{str(p.resolve()):sha256(p) for p in paths}}
    json_write(output/'manifest.json',m)
    try:
        print('[1/4] Actual movement/payment reconciliation, operational events and Train SKU economics',flush=True)
        clean=pd.read_csv(baseline/'silver/clean_sales_transactions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart','OrderDate'])
        history=pd.read_parquet(completed_run/'context/history.parquet');m['unknown_labels']=int(history[TARGET].isna().sum())
        report,economics=run_source_audit(baseline/'source_snapshot',clean,history,fm['config'],policy,output/'audit')
        del clean
        print('[2/4] Six SKU-specific cost scenarios, four families, three feature variants',flush=True)
        results=[[],[],[],[]];cohorts={}
        from src.workflow.contracts import fingerprint
        for case in fm['cases']:
            frame=pd.read_parquet(four/case/'shared_features.parquet')
            prediction=pd.read_csv(four/case/'predictions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
            cohort=frame.loc[frame.split.eq('test') & frame[TARGET].notna() & prediction[['MA4','RF','HGB','TabM']].notna().all(axis=1).to_numpy() & frame.SKU_ID.isin(economics.loc[economics.priced,'SKU_ID'])]
            cohorts[case]={'n':len(cohort),'keys_sha256':fingerprint(cohort,KEYS)}
            for destination,table in zip(results,sku_cost_experiments(frame,prediction,economics,policy)):destination.append(table.assign(case=case))
        if len({r['keys_sha256'] for r in cohorts.values()})!=1:raise ValueError('Cost variants require identical common priced Test cohorts')
        names=['sku_cost_scenarios','sku_cost_by_sku','sku_cost_calibration','sku_cost_by_week']
        tables={name:pd.concat(parts,ignore_index=True) for name,parts in zip(names,results)}
        for name,table in tables.items():csv_write(table,output/'reports'/f'{name}.csv')
        json_write(output/'reports/cost_cohorts.json',cohorts)
        print('[3/4] Train 36 real auxiliary recurrent classifiers; all six sanity factors measured',flush=True)
        evidence,m1=run_auxiliary(history,fm['config'],policy,output/'auxiliary')
        print('[3b/4] AccTEMPO on common labels/cohort across Bronze, Silver and Gold',flush=True)
        from src.modeling.layered_acctempo import build_layer_histories,run_layered_acctempo
        layer_panels=build_layer_histories(baseline/'source_snapshot',baseline,four,fm['config'],policy['auxiliary'])
        layer_evidence,layer_m1,layer_contract=run_layered_acctempo(layer_panels,fm['config'],policy,output/'auxiliary/layers')
        print('[4/4] Publish supplementary Delta/SQLite, hash and replay verification',flush=True)
        lake=Lake(output/'lakehouse')
        stored={'sku_economics_train':economics,'operational_delays':pd.read_csv(output/'audit/operational_delay_summary.csv'),
            'movement_agreement_week':pd.read_csv(output/'audit/sales_movement_week_comparison.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart']),
            'sku_cost_scenarios':tables['sku_cost_scenarios'],'sku_cost_by_week':tables['sku_cost_by_week'],
            'auxiliary_evidence':evidence.drop(columns='confusion_matrix'),'auxiliary_acctempo_m1':m1}
        stored['layer_acctempo_evidence']=layer_evidence.drop(columns='confusion_matrix')
        stored['layer_acctempo_m1']=layer_m1
        with sqlite3.connect(output/'serve.sqlite') as connection:
            for name,table in stored.items():
                lake.write('gold' if name in ('sku_economics_train','movement_agreement_week') else 'serve',name,table)
                table.to_sql(name,connection,index=False,if_exists='fail')
        csv_write(pd.DataFrame(lake.versions),output/'reports/delta_tables.csv')
        json_write(output/'reports/evidence_interpretation.json',{
            'movement_accuracy':{'status':'MEASURED_CROSS_SOURCE','scope':'Internal source corroboration; channels may share upstream generation','report':report},
            'operational_latency':{'status':'MEASURED','scope':'Order-to-event timestamps; negative chronology excluded from valid-delay distribution and queued'},
            'sku_costs':{'status':'MEASURED_SCENARIOS','scope':'Train price/cost/receipt lead time; Validation-only residual calibration; unverified currency; no realized profit claim'},
            'auxiliary_acctempo':{'status':'MEASURED_ADAPTED_TASK','scope':'Separate three-class retail classification across actual Bronze/Silver/Gold inputs on common Silver labels, common cohort and phases; RNN/GRU/LSTM; not main regression accuracy','layer_contract':layer_contract},
            'external_ground_truth':{'status':'REQUIRES_EXTERNAL_RECORDS','scope':'Internal matching cannot certify real world truth'},
            'historical_ingest_sla':{'status':'REQUIRES_HISTORICAL_RECEIPTS','scope':'Forward receipt collector provided; cannot infer past availability from processing time'},
            'human_interrater_kappa':{'status':'REQUIRES_TWO_REAL_REVIEWERS','scope':'Source agreement kappa and prediction kappa measured separately; annotation evidence importer already provided'}})
        acctempo_summary={
            'status':'MEASURED_ADAPTED_MULTICLASS_TASK',
            'completed_project_release':str(completed_run),
            'completed_project_release_run_id':completed_run.name,
            'scope':{'main_sales_regression':'NOT_APPLICABLE_TO_REGRESSION',
                'adapted_task':'early three-tier observed-sales classification; results are a separate operational-DQ view, not H=1 regression accuracy',
                'purpose':'compare preprocessing variants and Bronze/Silver/Gold operational fitness on fixed cohorts'},
            'reference':'https://doi.org/10.1016/j.ipm.2026.105175',
            'formulas':{'S_perf':'(MacroF1 * BalancedAccuracy * ((MCC+1)/2) * ((CohenKappa+1)/2))^(1/4)',
                'S_san+':'(s_nan * s_maj_jsd * s_ent * s_drift * s_eff * s_leak)^(1/6)',
                'M3':'S_perf^0.6 * S_san+^0.4',
                'M2':'weighted mean of M3 over RNN/GRU/LSTM for each phase',
                'M1':'weighted mean of M2 over P1/P2/P3/P4; phase weights P1=.4, P2=.3, P3=.2, P4=.1',
                'model_weights':'equal (1/3); alpha=.6; beta=.4'},
            'validation_variant_m1':m1.loc[m1.split.eq('validation'),['variant','AccTEMPO_M1']].to_dict('records'),
            'test_variant_m1':m1.loc[m1.split.eq('test'),['variant','AccTEMPO_M1']].to_dict('records'),
            'validation_layer_m1':layer_m1.loc[layer_m1.split.eq('validation'),['layer','AccTEMPO_M1']].to_dict('records'),
            'test_layer_m1':layer_m1.loc[layer_m1.split.eq('test'),['layer','AccTEMPO_M1']].to_dict('records'),
            'evidence_files':{'local':'auxiliary/measured_evidence.csv','M3_validation':'auxiliary/validation_AccTEMPO_M3.csv',
                'M2_validation':'auxiliary/validation_AccTEMPO_M2.csv','M1_validation':'auxiliary/validation_AccTEMPO_M1.csv',
                'M3_test':'auxiliary/test_AccTEMPO_M3.csv','M2_test':'auxiliary/test_AccTEMPO_M2.csv',
                'M1_test':'auxiliary/test_AccTEMPO_M1.csv','layer_M1':'auxiliary/layers/layer_acctempo_m1.csv'},
            'test_used_for_selection':False,
            'interpretation':'M1 is an adapted auxiliary multiclass operational-DQ score. It must not be reported as a score of the HGB sales regression.'}
        json_write(output/'reports/acctempo_assessment.json',acctempo_summary)
        (output/'reports/acctempo_assessment.md').write_text(
            '# AccTEMPO assessment for this release\n\n'
            f"- Completed project release: `{completed_run.name}`\n"
            '- Result: AccTEMPO was computed on a separate early three-tier sales classification task. The main H=1 sales regression remains outside the metric’s multiclass definition.\n'
            '- Temporal phases: P1–P4 expose progressively longer prefixes of the same pre-target history; weights are 0.4/0.3/0.2/0.1. Model committee: RNN, GRU, LSTM with equal weights.\n'
            '- M3 combines normalized Macro-F1, Balanced Accuracy, MCC and Cohen kappa with the six measured sanity factors; M2 pools models per phase; M1 pools phases. α=0.6, β=0.4.\n'
            '- Class cutpoints are fit on Train only. Validation selects; Test is report-only. Unknown sales labels are excluded rather than converted to zero.\n\n'
            '## M1 results\n\n'
            '| View | Validation | Test |\n|---|---:|---:|\n'
            + ''.join(f"| {variant} | {float(m1.loc[(m1.split.eq('validation')) & m1.variant.eq(variant),'AccTEMPO_M1'].iloc[0]):.4f} | {float(m1.loc[(m1.split.eq('test')) & m1.variant.eq(variant),'AccTEMPO_M1'].iloc[0]):.4f} |\n" for variant in sorted(m1.variant.unique()))
            + ''.join(f"| {layer} layer | {float(layer_m1.loc[(layer_m1.split.eq('validation')) & layer_m1.layer.eq(layer),'AccTEMPO_M1'].iloc[0]):.4f} | {float(layer_m1.loc[(layer_m1.split.eq('test')) & layer_m1.layer.eq(layer),'AccTEMPO_M1'].iloc[0]):.4f} |\n" for layer in ('BRONZE','SILVER','GOLD'))
            + '\nFull local evidence is in `../auxiliary/`; the machine-readable scope, formulas and cohort results are in `acctempo_assessment.json`.\n',encoding='utf-8')
        for path,digest in {**m['input_hashes'],**code}.items():
            if sha256(Path(path))!=digest:raise AssertionError(f'Input/code changed during experiment: {path}')
        m['status']='completed';m['source_audit']=report
        m['output_hashes']={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p.name!='manifest.json'}
        json_write(output/'manifest.json',m)
        check=verify_limitations(output);json_write(output/'verification.json',check)
        json_write(Path(output_base)/'latest.json',{'run_dir':str(output),'run_id':output.name})
        print(f'Completed and verified: {output}',flush=True)
        return output
    except BaseException as exc:
        m['status']='failed';m['error']=str(exc);json_write(output/'manifest.json',m);raise
