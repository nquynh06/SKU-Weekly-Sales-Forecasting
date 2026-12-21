"""Sealed supplementary operational evidence, SKU costs, and AccTEMPO-R."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from src.workflow.io import Lake,csv_write,json_write,sha256
from src.workflow.features import KEYS,TARGET
from src.workflow.source_audit import run_source_audit
from src.workflow.sku_costs import sku_cost_experiments


def verify_limitations(output, replay_models=True):
    """Verify the sealed AccTEMPO-R run and its recorded layer comparison."""
    output = Path(output)
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'completed':
        raise ValueError('Extension is not complete')
    for path, digest in manifest['input_hashes'].items():
        if sha256(Path(path)) != digest:
            raise AssertionError(f'Changed input: {path}')
    for path, digest in manifest['output_hashes'].items():
        if sha256(output / path) != digest:
            raise AssertionError(f'Changed extension output: {path}')
    from deltalake import DeltaTable
    delta_report = pd.read_csv(output / 'reports/delta_tables.csv')
    for row in delta_report.itertuples():
        if DeltaTable(str(output / 'lakehouse' / row.layer / row.table)).count() != row.rows:
            raise AssertionError('Extension Delta count mismatch')
    contract_path = output / 'auxiliary/layers/layer_contract.json'
    if not contract_path.is_file():
        raise ValueError('This extension predates AccTEMPO-R and is archived evidence only')
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    if not contract.get('method', '').startswith('AccTEMPO-R'):
        raise ValueError('Unexpected supplementary metric; expected AccTEMPO-R')
    evidence = pd.read_csv(output / 'auxiliary/layers/measured_evidence.csv')
    summary = pd.read_csv(output / 'auxiliary/layers/layer_summary_M1.csv')
    if len(evidence) != 48 or len(summary) != 6:
        raise AssertionError('Unexpected AccTEMPO-R evidence dimensions')
    required = ['mae', 'rmse', 'wape_pct', 'reference_mae', 'AccTEMPO_R_M3']
    if evidence[required].isna().any().any():
        raise AssertionError('AccTEMPO-R contains missing score fields')
    if not evidence.AccTEMPO_R_M3.le(1).all():
        raise AssertionError('Invalid AccTEMPO-R skill score')
    labels = pd.read_parquet(Path(manifest['completed_run']) / 'context/history.parquet')[TARGET]
    if int(labels.isna().sum()) != int(manifest['unknown_labels']):
        raise AssertionError('Unknown labels changed during the supplementary run')
    return {'status': 'passed', 'acctempo_method': 'AccTEMPO-R pre-main-pipeline forecasting probe',
            'forecast_probe_rows': len(evidence), 'layer_summary_rows': len(summary),
            'unknown_labels_unchanged': True, 'delta_tables': len(delta_report)}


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
        print('[3/4] AccTEMPO-R fixed simple forecast probes on common Bronze/Silver/Gold labels',flush=True)
        from src.modeling.layered_acctempo import build_layer_histories,run_layered_acctempo
        layer_panels=build_layer_histories(baseline/'source_snapshot',baseline,four,fm['config'],policy['auxiliary'])
        evidence,m1,layer_contract=run_layered_acctempo(layer_panels,fm['config'],policy,output/'auxiliary/layers')
        layer_evidence,layer_m1=evidence,m1
        print('[4/4] Publish supplementary Delta/SQLite, hash and replay verification',flush=True)
        lake=Lake(output/'lakehouse')
        stored={'sku_economics_train':economics,'operational_delays':pd.read_csv(output/'audit/operational_delay_summary.csv'),
            'movement_agreement_week':pd.read_csv(output/'audit/sales_movement_week_comparison.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart']),
            'sku_cost_scenarios':tables['sku_cost_scenarios'],'sku_cost_by_week':tables['sku_cost_by_week'],
            'acctempo_r_evidence':evidence,'acctempo_r_m1':m1}
        stored['acctempo_r_evidence']=layer_evidence
        stored['acctempo_r_m1']=layer_m1
        with sqlite3.connect(output/'serve.sqlite') as connection:
            for name,table in stored.items():
                lake.write('gold' if name in ('sku_economics_train','movement_agreement_week') else 'serve',name,table)
                table.to_sql(name,connection,index=False,if_exists='fail')
        csv_write(pd.DataFrame(lake.versions),output/'reports/delta_tables.csv')
        json_write(output/'reports/evidence_interpretation.json',{
            'movement_accuracy':{'status':'MEASURED_CROSS_SOURCE','scope':'Internal source corroboration; channels may share upstream generation','report':report},
            'operational_latency':{'status':'MEASURED','scope':'Order-to-event timestamps; negative chronology excluded from valid-delay distribution and queued'},
            'sku_costs':{'status':'MEASURED_SCENARIOS','scope':'Train price/cost/receipt lead time; Validation-only residual calibration; unverified currency; no realized profit claim'},
            'acctempo_r':{'status':'MEASURED_REGRESSION_ADAPTATION','scope':'Fixed recent-mean and Ridge H=1 probes across actual Bronze/Silver/Gold inputs, phases, common Silver observed labels/cohort; separate from six DQ dimensions and main champion ranking','layer_contract':layer_contract},
            'external_ground_truth':{'status':'REQUIRES_EXTERNAL_RECORDS','scope':'Internal matching cannot certify real world truth'},
            'historical_ingest_sla':{'status':'REQUIRES_HISTORICAL_RECEIPTS','scope':'Forward receipt collector provided; cannot infer past availability from processing time'},
            'human_interrater_kappa':{'status':'REQUIRES_TWO_REAL_REVIEWERS','scope':'Source agreement kappa and prediction kappa measured separately; annotation evidence importer already provided'}})
        acctempo_summary={
            'status':'MEASURED_REGRESSION_ADAPTATION',
            'completed_project_release':str(completed_run),
            'completed_project_release_run_id':completed_run.name,
            'scope':{'task':'separate simple H=1 sales regression probe before the main model pipeline',
                'purpose':'compare Bronze/Silver/Gold history inputs using common observed Silver labels; does not select main champion',
                'dq_six_dimensions':'measured separately and not included in this score'},
            'reference':'https://doi.org/10.1016/j.ipm.2026.105175',
            'formulas':{'M3':'1 - MAE(layer/probe) / MAE(Silver RECENT_MEAN) on same phase/split/keys',
                'M2':'unweighted average of M3 for RECENT_MEAN and RIDGE_ALPHA_10',
                'M1':'weighted average of phase M2 using configured P1-P4 weights',
                'meaning':'positive beats reference; zero ties; negative is worse'},
            'validation_layer_m1':m1.loc[m1.split.eq('validation'),['layer','AccTEMPO_R_M1']].to_dict('records'),
            'test_layer_m1':m1.loc[m1.split.eq('test'),['layer','AccTEMPO_R_M1']].to_dict('records'),
            'evidence_files':{'metrics':'auxiliary/layers/measured_evidence.csv','M2':'auxiliary/layers/phase_summary_M2.csv',
                'M1':'auxiliary/layers/layer_summary_M1.csv','predictions':'auxiliary/layers/forecast_probe_predictions.parquet'},
            'test_used_for_selection':False,'main_champion_unchanged':True,
            'interpretation':'Project-specific regression adaptation of AccTEMPO aggregation levels; not the original multiclass formula.'}
        json_write(output/'reports/acctempo_assessment.json',acctempo_summary)
        (output/'reports/acctempo_assessment.md').write_text(
            '# AccTEMPO-R assessment for this release\n\n'
            f"- Completed project release: `{completed_run.name}`\n"
            '- Scope: fixed simple one-step regression probes on Bronze/Silver/Gold inputs; six conventional DQ dimensions remain separate.\n'
            '- Phases P1-P4 use progressively longer recent histories (3/6/9/11 weeks); weights are 0.4/0.3/0.2/0.1.\n'
            '- Ridge imputer/scaler/model fit on Train only; alpha=10 is fixed. Validation and Test are report-only. Unknown targets remain NA.\n'
            '- M3 is relative MAE skill against Silver RECENT_MEAN on the same keys; M2 averages probes; M1 weights phases. Positive beats reference, zero ties, negative is worse.\n'
            '- This is a project-specific regression adaptation, not the original multiclass AccTEMPO formula; it does not select the main champion.\n\n'
            '## M1 results\n\n| Layer | Validation | Test |\n|---|---:|---:|\n'
            + ''.join(f"| {layer} | {float(m1.loc[(m1.split.eq('validation')) & m1.layer.eq(layer),'AccTEMPO_R_M1'].iloc[0]):.4f} | {float(m1.loc[(m1.split.eq('test')) & m1.layer.eq(layer),'AccTEMPO_R_M1'].iloc[0]):.4f} |\n" for layer in ('BRONZE','SILVER','GOLD'))
            + '\nDetailed metrics and predictions are saved under `auxiliary/layers/`.\n', encoding='utf-8')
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
