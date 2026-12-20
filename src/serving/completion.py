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

from src.workflow.business import business_reference,cluster_business_evaluation,cost_experiments,service_level_experiments
from src.workflow.evidence import measure_evidence
from src.workflow.features import KEYS,TARGET
from src.workflow.four_models import verify_four_models
from src.workflow.io import Lake,csv_write,json_write,sha256
from src.workflow.operations import group_monitoring
from src.workflow.quality import weekly_dimension_quality
from src.workflow.research_serving import predict_research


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


def complete_project(four_run,output_base,policy_path,accuracy=None,arrivals=None,annotations=None,backtest=True,promote=True,
                     stability_run=None,champion_model=None):
    four_run=Path(four_run);verify_four_models(four_run)
    fm=json.loads((four_run/'manifest.json').read_text(encoding='utf-8'))
    if fm['mode']!='full' or 'RESEARCH_RECOVERED' not in fm['cases']:
        raise ValueError('Completion requires full baseline and RECOVERED models')
    baseline,research=Path(fm['baseline_run']),Path(fm['research_run'])
    from src.workflow.verify import verify
    from src.workflow.experiments import verify_experiments
    verify(baseline);verify_experiments(research)
    policy_bytes=Path(policy_path).read_bytes()
    policy=json.loads(policy_bytes.decode('utf-8'))
    config=fm['config']
    stability=None
    if stability_run is not None:
        stability_run=Path(stability_run).resolve()
        stability=json.loads((stability_run/'manifest.json').read_text(encoding='utf-8'))
        if stability.get('status')!='completed' or stability.get('test_used_for_selection') is not False:
            raise ValueError('Stability evidence must be completed and must not select on Test')
        for relative,digest in stability.get('output_hashes',{}).items():
            if sha256(stability_run/relative)!=digest:
                raise ValueError(f'Stability artifact hash mismatch: {relative}')
        if stability.get('selected_family') not in ('RF','HGB','TabM'):
            raise ValueError('Stability evidence selected an unsupported family')
        required=('prequential_scores.csv','prequential_predictions.parquet','paired_week_bootstrap.csv',
                  'family_stability_summary.csv','final_model.joblib')
        for name in required:
            if not (stability_run/name).is_file():
                raise ValueError(f'Stability evidence is incomplete: {name}')
        scores=pd.read_csv(stability_run/'prequential_scores.csv')
        if scores.scored_origin.nunique()<6 or set(scores.family.unique())!={'RF','HGB','TabM'}:
            raise ValueError('Stability evidence must contain six scored origins for RF/HGB/TabM')
        predictions=pd.read_parquet(stability_run/'prequential_predictions.parquet')
        if predictions.empty or set(predictions.model.unique())!={'RF','HGB','TabM'}:
            raise ValueError('Stability evidence lacks paired predictions for all learned families')
        scored=scores.groupby(['scored_origin','family'],as_index=False).agg(n=('n','first'),mae=('mae','first'))
        predictions=predictions.assign(abs_error=lambda x:(x.prediction-x.WeeklyQuantity).abs())
        replay=predictions.groupby(['origin','model'],as_index=False).agg(n=('abs_error','size'),
            mae=('abs_error','mean')).rename(columns={'origin':'scored_origin','model':'family'})
        joined_scores=scored.merge(replay,on=['scored_origin','family'],suffixes=('_score','_replay'),validate='one_to_one')
        if len(joined_scores)!=len(scored) or not np.array_equal(joined_scores.n_score,joined_scores.n_replay) or \
                not np.allclose(joined_scores.mae_score,joined_scores.mae_replay,rtol=0,atol=1e-9):
            raise ValueError('Saved stability scores do not reconcile to paired out-of-time predictions')
        bootstrap=pd.read_csv(stability_run/'paired_week_bootstrap.csv')
        if len(bootstrap)<6 or bootstrap[['ci95_low','ci95_high']].isna().any().any():
            raise ValueError('Stability paired-week uncertainty output is missing or incomplete')
        stability_summary=pd.read_csv(stability_run/'family_stability_summary.csv')
        expected=stability_summary.sort_values(['mean_origin_mae','sd_origin_mae','family']).iloc[0].family
        if expected!=stability['selected_family']:
            raise ValueError('Stability manifest champion does not match the saved family ranking')
    champion_model=Path(champion_model).resolve() if champion_model is not None else None
    if champion_model is not None:
        if stability is None or stability['selected_family']!='HGB':
            raise ValueError('A stability-refit HGB artifact requires a stability-selected HGB release')
        replacement=joblib.load(champion_model)
        contract=json.loads((four_run/'RESEARCH_RECOVERED/shared_input_contract.json').read_text(encoding='utf-8'))
        expected_features=contract['variants']['RESEARCH_RECOVERED']['features']
        if replacement.get('family')!='HGB' or replacement.get('features')!=expected_features:
            raise ValueError('Champion override does not match HGB and the sealed shared RECOVERED feature contract')
        if replacement.get('selection_run')!=str(stability_run):
            raise ValueError('Champion override was not refit from this stability run')
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output=Path(output_base)/run_id;output.mkdir(parents=True,exist_ok=False)
    for name in ('context','models','reports','serve','gold','evidence_templates'):(output/name).mkdir()
    policy_snapshot=output/'context/business_policy.json';policy_snapshot.write_bytes(policy_bytes)
    manifests=[four_run/'manifest.json',baseline/'manifest.json',research/'manifest.json']
    inputs={str(p.resolve()):sha256(p) for p in manifests+[policy_snapshot]}
    inputs.update({str(p.resolve()):sha256(p) for p in (baseline/'source_snapshot').glob('*.csv')})
    sources={str(p):sha256(p) for p in Path('src').rglob('*.py')}
    m={'run_id':run_id,'status':'running','four_model_run':str(four_run.resolve()),'baseline_run':str(baseline),
       'research_run':str(research),'policy':policy,'input_hashes':inputs,'code_hashes':sources,
       'policy_source':{'original_path':str(Path(policy_path).resolve()),'captured_sha256':sha256(policy_snapshot)},
       'evidence_provenance':{},
       'claims':'Policy references and normalized scenarios do not certify historical arrivals, unknown zeros or realized money'}
    if stability is not None:
        m['stability_selection']={'run_dir':str(stability_run),'selected_family':stability['selected_family'],
            'selection_rule':stability.get('selection','lowest mean MAE across six prequential origins; tie-break SD then model name'),
            'selection_scope':'model-family and selected HGB configuration; serving features/transforms remain the sealed shared-pipeline contract' if champion_model is not None else 'model-family selection; feature/model serving contract remains the sealed shared-pipeline contract',
            'serving_model_artifact_source':str(champion_model if champion_model is not None else ((research/'main'/f"{stability['selected_family']}_RECOVERED.joblib") if stability['selected_family'] in ('RF','HGB') else (four_run/'RESEARCH_RECOVERED/TabM.joblib')).resolve()),
            'test_used_for_selection':False,'test_used_before_this_run_elsewhere':True}
        inputs[str((stability_run/'manifest.json').resolve())]=sha256(stability_run/'manifest.json')
        for name in ('prequential_scores.csv','prequential_predictions.parquet','paired_week_bootstrap.csv',
                     'family_stability_summary.csv','final_model.joblib','REPORT.md'):
            path=stability_run/name
            if path.is_file():inputs[str(path.resolve())]=sha256(path)
    json_write(output/'manifest.json',m)
    try:
        print('[1/7] Package frozen models and historical context',flush=True)
        history=pd.read_csv(baseline/'splits/ground_truth.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        frame=pd.read_parquet(four_run/'RESEARCH_RECOVERED/shared_features.parquet')
        prediction=pd.read_csv(four_run/'RESEARCH_RECOVERED/predictions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
        models={family:joblib.load(research/'main'/f'{family}_RECOVERED.joblib')['model'] for family in ('RF','HGB')}
        if champion_model is not None:
            models['HGB']=joblib.load(champion_model)['model']
        transforms=joblib.load(research/'main/HGB_RECOVERED.joblib')['transforms']
        tm=joblib.load(four_run/'RESEARCH_RECOVERED/TabM.joblib');models['TabM']=tm['model']
        validation_selected=json.loads((four_run/'RESEARCH_RECOVERED/selection.json').read_text())['preferred_on_validation']
        selected=stability['selected_family'] if stability is not None else validation_selected
        bundle={'models':models,'model':models[selected],'selected_family':selected,'name':f'{selected}_RECOVERED',
            'transforms':transforms,'features':tm['features'],'config':config,'fit_through':config['validation_end'],
            'sku_universe':sorted(history.SKU_ID.unique()),'horizon':1,'target':'observed completed sales, unknowns retained',
            'selection_rule':m.get('stability_selection',{}).get('selection_rule','lowest Validation MAE in sealed four-model run'),
            'stability_run':str(stability_run) if stability is not None else None}
        joblib.dump(bundle,output/'models/RECOVERED.joblib')
        history.to_parquet(output/'context/history.parquet',index=False)
        prediction.loc[frame.split.eq('validation'),KEYS+[TARGET,'RF','HGB','TabM']].to_parquet(output/'context/validation_predictions.parquet',index=False)
        frame.loc[frame.split.eq('train'),KEYS+['history_estimate']].to_parquet(output/'context/training_recovery.parquet',index=False)
        metadata_path=baseline/'reports/data_dictionary.csv'
        shutil.copy2(metadata_path,output/'reports/data_dictionary.csv')
        for family in ('RF','HGB'):
            p=research/'main'/f'{family}_RECOVERED.joblib';inputs[str(p.resolve())]=sha256(p)
        inputs[str((four_run/'RESEARCH_RECOVERED/TabM.joblib').resolve())]=sha256(four_run/'RESEARCH_RECOVERED/TabM.joblib')
        if champion_model is not None:
            inputs[str(champion_model)]=sha256(champion_model)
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
        if champion_model is not None:
            future=frame.loc[frame.split.eq('future') & frame.eligible,KEYS+bundle['features']].copy()
            future['HGB']=np.maximum(0,models['HGB'].predict(future[bundle['features']]))
            expected_prediction=expected_prediction.drop(columns=['HGB']).merge(
                future[KEYS+['HGB']],on=KEYS,how='left',validate='one_to_one')
        replay=online.merge(expected_prediction,on=KEYS,suffixes=('_online','_offline'),validate='one_to_one')
        checks=[]
        for family in ('MA4','RF','HGB','TabM'):
            np.testing.assert_allclose(replay[f'{family}_online'],replay[f'{family}_offline'],atol=1e-10,equal_nan=True)
            checks.append({'model':family,'rows':len(replay),'features':len(bundle['features']),'passed':True})
        csv_write(pd.DataFrame(checks),output/'reports/online_offline_replay.csv')
        json_write(output/'reports/model_selection.json',{'selected_family':selected,
            'selection_rule':bundle['selection_rule'],'selection_source':'six-origin pre-Test stability experiment' if stability is not None else 'sealed four-model Validation',
            'validation_selected_family':validation_selected,'stability_run':str(stability_run) if stability is not None else None,
            'serving_model_artifact_source':m.get('stability_selection',{}).get('serving_model_artifact_source'),
            'serving_model_artifact_scope':'The stability protocol selects the family and final HGB configuration; HGB is refit on the sealed shared 190-feature matrix through validation, while feature construction/transforms remain those of the sealed RECOVERED pipeline.' if champion_model is not None else 'The stability protocol selects the model family; serving uses that family model from the sealed shared-input RECOVERED pipeline with the canonical 190-feature inference contract.',
            'test_used_for_selection':False,'test_was_inspected_in_prior_analyses':stability is not None})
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
        json_write(output/'reports/acctempo_status.json',{'status':'MEASURE_SEPARATELY_ON_ADAPTED_MULTICLASS_TASK',
            'main_sales_regression':{'status':'NOT_APPLICABLE_TO_REGRESSION','value':None,
                'reason':'AccTEMPO S_perf requires multiclass Macro-F1, Balanced Accuracy, MCC and Cohen kappa; regression losses are not substitutes.'},
            'adapted_accTempo':{'status':'GENERATED_BY_FINISH_LIMITATIONS_STAGE',
                'task':'early three-tier sales classification; reported separately from H=1 sales regression',
                'artifact':'artifacts/limitations_completed/<matching_run>/reports/acctempo_assessment.json',
                'evidence':'auxiliary/validation_AccTEMPO_M1.csv; auxiliary/test_AccTEMPO_M1.csv; auxiliary/layers/layer_acctempo_m1.csv'},
            'reference':'https://doi.org/10.1016/j.ipm.2026.105175'})
        if backtest:
            print('[5/7] Two-origin H=1 sensitivity with fixed candidate budgets',flush=True)
            from src.workflow.backtest import rolling_origin_check
            csv_write(rolling_origin_check(frame,bundle['features'],config),output/'reports/rolling_origin_check.csv')
        else:
            json_write(output/'reports/backtest_status.json',{'status':'EXPLICITLY_SKIPPED'})
        print('[6/7] Publish actual Delta Gold, Serve, monitoring and SQLite',flush=True)
        lake=Lake(output/'lakehouse')
        lake.write('gold','recovered_features',frame)
        frame.to_parquet(output/'gold/recovered_features.parquet',index=False)
        import sqlite3
        sql_star_tables={'dim_date','dim_sku','dim_location','dim_channel','dim_promotion','fact_sales'}
        with sqlite3.connect(output/'serve/warehouse.sqlite') as connection:
            for p in (baseline/'serve').glob('*.csv'):
                if p.stem in sql_star_tables:
                    table=pd.read_csv(p,dtype={'sku_id':'string','location_id':'string','channel_id':'string','promotion_id':'string'})
                    csv_write(table,output/'serve'/p.name);table.to_sql(p.stem,connection,index=False,if_exists='replace')
                    lake.write('serve',p.stem,table)
            present={p.stem for p in (baseline/'serve').glob('*.csv')}
            if not sql_star_tables.issubset(present):
                raise ValueError(f'Baseline serve output does not match SQL star: {sorted(sql_star_tables-present)}')
            connection.execute('DROP VIEW IF EXISTS vw_sales_olap')
            connection.execute('CREATE VIEW vw_sales_olap AS SELECT f.*, d.full_date, d.week_start, d.month, d.quarter, d.year, s.sku_id, s.product_name, s.subcategory_name, l.location_name, c.channel_name, p.promotion_name, p.is_promoted FROM fact_sales f JOIN dim_date d USING(date_key) JOIN dim_sku s USING(sku_key) JOIN dim_location l USING(location_key) JOIN dim_channel c USING(channel_key) JOIN dim_promotion p USING(promotion_key)')
        csv_write(online,output/'serve/next_week_forecast.csv')
        csv_write(reference,output/'serve/business_segment_reference.csv')
        lake.write('serve','next_week_forecast',online)
        lake.write('serve','business_segment_reference',reference)
        lake.write('monitoring','group_monitoring',groups)
        lake.write('monitoring','quality_by_week',dq)
        csv_write(pd.DataFrame(lake.versions),output/'reports/delta_tables.csv')
        json_write(output/'models/champion.json',{'name':bundle['name'],
            'selected_on':bundle['selection_rule'],'selection_source':'six-origin pre-Test stability experiment' if stability is not None else 'Validation of sealed four-model source run',
            'Test_used_for_promotion':False,'path':'RECOVERED.joblib'})
        m.update(status='completed',input_hashes=inputs,unknown_labels=int(history[TARGET].isna().sum()),
                 selected_family=selected,completed_at_utc=datetime.now(timezone.utc).isoformat())
        if sources!={str(p):sha256(p) for p in Path('src').rglob('*.py')}:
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


def publish_demo_package(release_run, output_dir):
    """Atomically publish stable BI tables and the verified serving champion for demos."""
    release_run=Path(release_run).resolve();output_dir=Path(output_dir).resolve()
    verification_path=release_run/'verification.json'
    if not verification_path.is_file() or json.loads(verification_path.read_text(encoding='utf-8')).get('status')!='passed':
        raise ValueError('Refusing to publish an unverified serving release')
    release=json.loads((release_run/'manifest.json').read_text(encoding='utf-8'))
    run_id=release['run_id']
    staged=output_dir.with_name(f'.{output_dir.name}.{run_id}.staged')
    backup=output_dir.with_name(f'.{output_dir.name}.{run_id}.previous')
    if staged.exists():shutil.rmtree(staged)
    if backup.exists():shutil.rmtree(backup)
    tables=staged/'tables';model=staged/'model'
    tables.mkdir(parents=True);model.mkdir(parents=True)
    for path in (release_run/'serve').glob('*.csv'):
        shutil.copy2(path,tables/path.name)
    shutil.copy2(release_run/'serve/warehouse.sqlite',tables/'warehouse.sqlite')
    shutil.copy2(release_run/'models/champion.json',model/'champion.json')
    locked=json.loads((release_run/'models/champion.json').read_text(encoding='utf-8'))
    shutil.copy2(release_run/'models'/locked['path'],model/locked['path'])
    json_write(staged/'manifest.json',{
        'status':'ready','release_run_id':run_id,'selected_family':release['selected_family'],
        'selection_rule':locked['selected_on'],'baseline_run_id':Path(release['baseline_run']).name,
        'release_artifact':f"artifacts/completed_project/{run_id}",'table_files':sorted(p.name for p in tables.glob('*.csv')),
        'model_file':locked['path'],'verification':'passed'})
    try:
        if output_dir.exists():output_dir.rename(backup)
        staged.rename(output_dir)
    except Exception:
        if backup.exists() and not output_dir.exists():backup.rename(output_dir)
        raise
    finally:
        if staged.exists():shutil.rmtree(staged)
    if backup.exists():shutil.rmtree(backup)
    return output_dir
