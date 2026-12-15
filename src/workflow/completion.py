"""Complete operational and business evidence around immutable four-model runs."""
from __future__ import annotations

from datetime import datetime,timezone
from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .business import business_reference,cluster_business_evaluation,cost_experiments,service_level_experiments
from .evidence import measure_evidence
from .features import KEYS,TARGET
from .four_models import verify_four_models
from .io import Lake,csv_write,json_write,sha256
from .operations import group_monitoring
from .quality import weekly_dimension_quality
from .research_serving import predict_research


def verify_completion(output):
    from deltalake import DeltaTable
    output=Path(output)
    m=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='completed':raise ValueError('Completion run is not complete')
    for path,digest in m['input_hashes'].items():
        if sha256(Path(path))!=digest:raise AssertionError(f'Changed input: {path}')
    for path,digest in m['output_hashes'].items():
        if sha256(output/path)!=digest:raise AssertionError(f'Changed output: {path}')
    for row in pd.read_csv(output/'reports/delta_tables.csv').itertuples():
        if DeltaTable(str(output/'lakehouse'/row.layer/row.table)).count()!=row.rows:
            raise AssertionError('Delta count mismatch')
    replay=pd.read_csv(output/'reports/online_offline_replay.csv')
    if not replay.passed.all():raise AssertionError('Online/offline mismatch')
    evidence=json.loads((output/'reports/evidence_status.json').read_text(encoding='utf-8'))
    source=Path(m['four_model_run'])
    saved=pd.read_csv(output/'reports/inventory_cost_scenarios.csv')
    expected=[]
    for case in json.loads((source/'manifest.json').read_text())['cases']:
        f=pd.read_parquet(source/case/'shared_features.parquet');p=pd.read_csv(source/case/'predictions.csv')
        expected.append(cost_experiments(f,p,m['policy']).assign(case=case))
    recomputed=pd.concat(expected,ignore_index=True)
    np.testing.assert_allclose(saved[['n','normalized_total_cost','shortfall_units','surplus_units']],
        recomputed[['n','normalized_total_cost','shortfall_units','surplus_units']],atol=1e-8)
    labels=pd.read_parquet(output/'context/history.parquet')
    if int(labels[TARGET].isna().sum())!=m['unknown_labels']:raise AssertionError('Unknown labels changed')
    return {'status':'passed','sealed_input_runs':3,'hashes':len(m['output_hashes']),
            'online_offline_replay':True,'delta_tables':len(pd.read_csv(output/'reports/delta_tables.csv')),
            'unknown_labels_unchanged':True,'evidence_status':{k:v['status'] for k,v in evidence.items()}}


def complete_project(four_run,output_base,policy_path,accuracy=None,arrivals=None,annotations=None,backtest=True,promote=True):
    four_run=Path(four_run);verify_four_models(four_run)
    fm=json.loads((four_run/'manifest.json').read_text(encoding='utf-8'))
    if fm['mode']!='full' or 'RESEARCH_RECOVERED' not in fm['cases']:
        raise ValueError('Completion requires full baseline and RECOVERED models')
    baseline,research=Path(fm['baseline_run']),Path(fm['research_run'])
    from .verify import verify
    from .experiments import verify_experiments
    verify(baseline);verify_experiments(research)
    policy_bytes=Path(policy_path).read_bytes()
    policy=json.loads(policy_bytes.decode('utf-8'))
    config=fm['config']
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output=Path(output_base)/run_id;output.mkdir(parents=True,exist_ok=False)
    for name in ('context','models','reports','serve','gold','evidence_templates'):(output/name).mkdir()
    policy_snapshot=output/'context/business_policy.json';policy_snapshot.write_bytes(policy_bytes)
    manifests=[four_run/'manifest.json',baseline/'manifest.json',research/'manifest.json']
    inputs={str(p.resolve()):sha256(p) for p in manifests+[policy_snapshot]}
    inputs.update({str(p.resolve()):sha256(p) for p in (baseline/'source_snapshot').glob('*.csv')})
    sources={str(p):sha256(p) for p in Path('src/workflow').glob('*.py')}
    m={'run_id':run_id,'status':'running','four_model_run':str(four_run.resolve()),'baseline_run':str(baseline),
       'research_run':str(research),'policy':policy,'input_hashes':inputs,'code_hashes':sources,
       'policy_source':{'original_path':str(Path(policy_path).resolve()),'captured_sha256':sha256(policy_snapshot)},
       'evidence_provenance':{},
       'claims':'Policy references and normalized scenarios do not certify historical arrivals, unknown zeros or realized money'}
    json_write(output/'manifest.json',m)
    try:
        print('[1/7] Package frozen models and historical context',flush=True)
        history=pd.read_csv(baseline/'splits/ground_truth.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        frame=pd.read_parquet(four_run/'RESEARCH_RECOVERED/shared_features.parquet')
        prediction=pd.read_csv(four_run/'RESEARCH_RECOVERED/predictions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        models={family:joblib.load(research/'main'/f'{family}_RECOVERED.joblib')['model'] for family in ('RF','HGB')}
        transforms=joblib.load(research/'main/HGB_RECOVERED.joblib')['transforms']
        tm=joblib.load(four_run/'RESEARCH_RECOVERED/TabM.joblib');models['TabM']=tm['model']
        selected=json.loads((four_run/'RESEARCH_RECOVERED/selection.json').read_text())['preferred_on_validation']
        bundle={'models':models,'model':models[selected],'selected_family':selected,'name':f'{selected}_RECOVERED',
            'transforms':transforms,'features':tm['features'],'config':config,'fit_through':config['validation_end'],
            'sku_universe':sorted(history.SKU_ID.unique()),'horizon':1,'target':'observed completed sales, unknowns retained'}
        joblib.dump(bundle,output/'models/RECOVERED.joblib')
        history.to_parquet(output/'context/history.parquet',index=False)
        prediction.loc[frame.split.eq('validation'),KEYS+[TARGET,'RF','HGB','TabM']].to_parquet(output/'context/validation_predictions.parquet',index=False)
        frame.loc[frame.split.eq('train'),KEYS+['history_estimate']].to_parquet(output/'context/training_recovery.parquet',index=False)
        metadata_path=baseline/'reports/data_dictionary.csv'
        shutil.copy2(metadata_path,output/'reports/data_dictionary.csv')
        for family in ('RF','HGB'):
            p=research/'main'/f'{family}_RECOVERED.joblib';inputs[str(p.resolve())]=sha256(p)
        inputs[str((four_run/'RESEARCH_RECOVERED/TabM.joblib').resolve())]=sha256(four_run/'RESEARCH_RECOVERED/TabM.joblib')
        for p in (four_run/'RESEARCH_RECOVERED/shared_features.parquet',baseline/'splits/ground_truth.csv'):
            inputs[str(p.resolve())]=sha256(p)
        print('[2/7] Replay actual raw-source online inference against saved features',flush=True)
        closed=str(history.WeekStart.max().date())
        online=predict_research(output,baseline/'source_snapshot',closed,output/'live_demo',_building=True)
        actual=pd.read_parquet(output/'live_demo/inference_features.parquet')
        expected=frame.loc[frame.split.eq('future'),KEYS+bundle['features']]
        joined=expected.merge(actual,on=KEYS,suffixes=('_expected','_actual'),validate='one_to_one')
        if len(joined)!=len(expected):raise AssertionError('Feature grid differs')
        for col in bundle['features']:
            np.testing.assert_allclose(joined[f'{col}_expected'],joined[f'{col}_actual'],atol=1e-10,equal_nan=True)
        expected_prediction=pd.read_csv(four_run/'RESEARCH_RECOVERED/next_week_forecast.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        replay=online.merge(expected_prediction,on=KEYS,suffixes=('_online','_offline'),validate='one_to_one')
        checks=[]
        for family in ('MA4','RF','HGB','TabM'):
            np.testing.assert_allclose(replay[f'{family}_online'],replay[f'{family}_offline'],atol=1e-10,equal_nan=True)
            checks.append({'model':family,'rows':len(replay),'features':len(bundle['features']),'passed':True})
        csv_write(pd.DataFrame(checks),output/'reports/online_offline_replay.csv')
        print('[3/7] Business reference, cluster diagnostics and cost scenarios',flush=True)
        reference=business_reference(history,config['train_end'],policy)
        csv_write(reference,output/'reports/business_reference.csv')
        profiles,cluster=cluster_business_evaluation(frame,reference,config['train_end'])
        csv_write(profiles,output/'reports/cluster_business_profiles.csv');json_write(output/'reports/cluster_reference_metrics.json',cluster)
        costs=[];services=[]
        for case in fm['cases']:
            data=pd.read_parquet(four_run/case/'shared_features.parquet')
            pred=pd.read_csv(four_run/case/'predictions.csv')
            costs.append(cost_experiments(data,pred,policy).assign(case=case))
            services.append(service_level_experiments(data,pred,policy).assign(case=case))
        csv_write(pd.concat(costs,ignore_index=True),output/'reports/inventory_cost_scenarios.csv')
        csv_write(pd.concat(services,ignore_index=True),output/'reports/service_level_scenarios.csv')
        print('[4/7] Group monitoring and retraining triggers',flush=True)
        groups,decisions=group_monitoring(frame,prediction,reference,policy,selected)
        csv_write(groups,output/'reports/group_monitoring.csv');csv_write(decisions,output/'reports/retraining_decisions.csv')
        source=pd.read_csv(baseline/'silver/clean_sales_transactions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        dq=weekly_dimension_quality(frame.loc[~frame.split.eq('future')],'research_gold',source)
        csv_write(dq,output/'reports/recovered_quality_by_week.csv')
        evidence=measure_evidence(history,accuracy,arrivals,annotations,policy['arrival_sla_hours_after_week_end'])
        json_write(output/'reports/evidence_status.json',evidence)
        evidence_folder=output/'evidence_supplied';evidence_folder.mkdir()
        for name,supplied in [('accuracy',accuracy),('arrivals',arrivals),('annotations',annotations)]:
            if supplied is not None:
                csv_write(supplied,evidence_folder/f'{name}.csv')
                provenance=supplied.attrs.get('source_path')
                if provenance:
                    p=Path(provenance).resolve();digest=sha256(p)
                    if digest!=supplied.attrs.get('source_sha256',digest):
                        raise ValueError('Supplied evidence changed after loading')
                    shutil.copy2(p,evidence_folder/f'{name}.original.csv')
                    if sha256(evidence_folder/f'{name}.original.csv')!=digest:
                        raise ValueError('Evidence changed while snapshotting')
                    inputs[str((evidence_folder/f'{name}.original.csv').resolve())]=digest
                    m['evidence_provenance'][name]={'original_path':str(p),'captured_sha256':digest}
        for name,columns in [('accuracy',KEYS+['reference_quantity','reference_uri','reviewer']),
            ('arrivals',KEYS+['available_at_utc','arrival_log_uri']),
            ('annotations',KEYS+['decision_1','decision_2','reviewer_1','reviewer_2'])]:
            csv_write(pd.DataFrame(columns=columns),output/'evidence_templates'/f'{name}.csv')
        json_write(output/'reports/acctempo_status.json',{'status':'NOT_APPLICABLE_TO_MAIN_SALES_REGRESSION',
            'value':None,'implementation':'quality.acc_tempo; supplied measured multiclass evidence only',
            'reference':'https://doi.org/10.1016/j.ipm.2026.105175',
            'reason':'No replacement of required multiclass performance or six sanity factors by regression metrics or fabricated annotations'})
        if backtest:
            print('[5/7] Two-origin H=1 sensitivity with fixed candidate budgets',flush=True)
            from .backtest import rolling_origin_check
            csv_write(rolling_origin_check(frame,bundle['features'],config),output/'reports/rolling_origin_check.csv')
        else:
            json_write(output/'reports/backtest_status.json',{'status':'EXPLICITLY_SKIPPED'})
        print('[6/7] Publish actual Delta Gold, Serve, monitoring and SQLite',flush=True)
        lake=Lake(output/'lakehouse')
        lake.write('gold','recovered_features',frame)
        frame.to_parquet(output/'gold/recovered_features.parquet',index=False)
        import sqlite3
        with sqlite3.connect(output/'serve/warehouse.sqlite') as connection:
            for p in (baseline/'serve').glob('*.csv'):
                if p.stem not in ('fact_forecast','dim_model','next_week_forecast'):
                    table=pd.read_csv(p,dtype={'SKU_ID':'string'})
                    csv_write(table,output/'serve'/p.name);table.to_sql(p.stem,connection,index=False,if_exists='replace')
                    lake.write('serve',p.stem,table)
            fact=prediction.loc[~prediction.split.eq('train')].melt(id_vars=KEYS+[TARGET,'split'],
                value_vars=['MA4','RF','HGB','TabM'],var_name='model',value_name='prediction')
            if fact.duplicated(KEYS+['model']).any():raise AssertionError('Forecast star key violation')
            for name,table in [('fact_forecast',fact),('dim_model',pd.DataFrame({'model':['MA4','RF','HGB','TabM']})),
                ('next_week_forecast',online),('dim_business_segment',reference)]:
                csv_write(table,output/'serve'/f'{name}.csv');table.to_sql(name,connection,index=False,if_exists='replace')
                lake.write('serve',name,table)
            connection.execute('CREATE VIEW vw_forecast_business AS SELECT f.*, b.ABC, b.XYZ, b.action FROM fact_forecast f LEFT JOIN dim_business_segment b USING(SKU_ID)')
        lake.write('monitoring','group_monitoring',groups)
        lake.write('monitoring','quality_by_week',dq)
        csv_write(pd.DataFrame(lake.versions),output/'reports/delta_tables.csv')
        json_write(output/'models/champion.json',{'name':bundle['name'],'selected_on':'Validation of sealed four-model source run',
                                                 'Test_used_for_promotion':False,'path':'RECOVERED.joblib'})
        m.update(status='completed',input_hashes=inputs,unknown_labels=int(history[TARGET].isna().sum()),
                 selected_family=selected,completed_at_utc=datetime.now(timezone.utc).isoformat())
        if sources!={str(p):sha256(p) for p in Path('src/workflow').glob('*.py')}:
            raise RuntimeError('Code changed during completion; rerun with stable code')
        m['output_hashes']={str(p.relative_to(output)):sha256(p) for p in output.rglob('*')
            if p.is_file() and p.name!='manifest.json'}
        json_write(output/'manifest.json',m)
        result=verify_completion(output);json_write(output/'verification.json',result)
        json_write(Path(output_base)/('latest.json' if promote else 'candidate.json'),{'run_id':run_id,'run_dir':str(output.resolve())})
        print(f'[7/7] Verified completion: {output}',flush=True)
        return output
    except BaseException as exc:
        m.update(status='failed',error=f'{type(exc).__name__}: {exc}');json_write(output/'manifest.json',m)
        raise
