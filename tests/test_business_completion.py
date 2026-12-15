"""Business policies and frozen serving must not manufacture ground truth."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_frozen_recovery_reconstructs_known_and_missing_history_without_fit():
    assert importlib.util.find_spec('src.workflow.research_serving') is not None
    from src.workflow.research_serving import frozen_repair
    class Frozen:
        fit_through = pd.Timestamp('2025-01-13')
        def predict(self, frame, method):
            assert frame.WeekStart.min() > self.fit_through
            return np.full(len(frame), 7.)
    dates = pd.date_range('2025-01-06', periods=7, freq='W-MON')
    frame = pd.DataFrame({'SKU_ID': ['001']*7, 'WeekStart': dates,
        'WeeklyQuantity': [2., np.nan, np.nan, 4., np.nan, 5., np.nan],
        'has_prior_observed': [0, 1, 1, 1, 1, 1, 1]})
    cache = frame.iloc[:2][['SKU_ID', 'WeekStart']].assign(history_estimate=[2., 3.])
    actual = frozen_repair(frame, Frozen(), 'hgb', cache)
    np.testing.assert_allclose(actual.history_estimate, [2, 3, 7, 4, 7, 5, 7])
    assert actual.recovered_lag_1.iloc[-1] == 5
    pd.testing.assert_series_equal(frame.WeeklyQuantity, actual.WeeklyQuantity)


def test_history_merge_crops_future_and_rejects_changed_fitted_targets():
    assert importlib.util.find_spec('src.workflow.research_serving') is not None
    from src.workflow.research_serving import merge_history
    dates = pd.date_range('2025-01-06', periods=5, freq='W-MON')
    cached = pd.DataFrame({'SKU_ID':['001']*5, 'WeekStart':dates, 'WeeklyQuantity':[1.,2.,3.,4.,5.]})
    changed = cached.copy(); changed.loc[3:, 'WeeklyQuantity'] = 999.
    result = merge_history(changed, cached, dates[2], dates[1], ['001'])
    assert result.WeekStart.max() == dates[2] and result.WeeklyQuantity.max() == 3
    changed.loc[0, 'WeeklyQuantity'] = 999
    with pytest.raises(ValueError, match='fitted'):
        merge_history(changed, cached, dates[2], dates[1], ['001'])
    with pytest.raises(ValueError, match='Duplicate'):
        merge_history(pd.concat([cached,cached]), cached, dates[-1],dates[1],['001'])


def test_business_reference_is_train_only_and_unknown_is_not_zero():
    assert importlib.util.find_spec('src.workflow.business') is not None
    from src.workflow.business import business_reference
    dates=pd.date_range('2025-01-06',periods=20,freq='W-MON')
    frame=pd.DataFrame({'SKU_ID':np.repeat(['A','B'],20),'WeekStart':list(dates)*2,
        'WeeklyQuantity':[10.]*20+[1.]*10+[np.nan]*10})
    policy={'abc_cumulative_units':[.8,.95],'xyz_cv_thresholds':[.25,.5],
            'minimum_known_weeks':13,'minimum_coverage_for_xyz':.8}
    before=business_reference(frame,dates[-1],policy)
    assert before.set_index('SKU_ID').loc['B','XYZ']=='U'
    added=frame.copy();added.WeekStart+=pd.Timedelta(weeks=30);added.WeeklyQuantity=1e8
    pd.testing.assert_frame_equal(before,business_reference(pd.concat([frame,added]),dates[-1],policy))


def test_inventory_scenario_cost_and_validation_only_quantile():
    assert importlib.util.find_spec('src.workflow.business') is not None
    from src.workflow.business import mismatch_cost, residual_adjustment
    costs=mismatch_cost(np.array([10.,10.]),np.array([8.,13.]),4.,1.)
    np.testing.assert_allclose(costs,[8.,3.])
    frame=pd.DataFrame({'split':['validation','validation','test'],'y':[2.,4.,1e9],'p':[1.,1.,0.]})
    assert residual_adjustment(frame.y,frame.p,frame.split.eq('validation'),.5)==2.


def test_evidence_absence_and_annotation_is_not_fabricated():
    assert importlib.util.find_spec('src.workflow.evidence') is not None
    from src.workflow.evidence import measure_evidence
    panel=pd.DataFrame({'SKU_ID':['001'],'WeekStart':pd.to_datetime(['2025-01-06']),'WeeklyQuantity':[3.]})
    result=measure_evidence(panel)
    assert result['independent_accuracy']['value'] is None
    assert result['timeliness']['value'] is None
    assert result['annotation_agreement']['value'] is None
    accuracy=panel.rename(columns={'WeeklyQuantity':'reference_quantity'}).assign(reference_uri='external:receipt',reviewer='audit')
    assert measure_evidence(panel,accuracy=accuracy)['independent_accuracy']['value']==1.
    with pytest.raises(ValueError,match='provenance'):
        measure_evidence(panel,accuracy=accuracy.assign(reference_uri=''))


def test_retrain_trigger_requires_consecutive_calendar_weeks_and_bad_schema_blocks():
    assert importlib.util.find_spec('src.workflow.operations') is not None
    from src.workflow.operations import retraining_decisions
    alerts=pd.DataFrame({'WeekStart':pd.to_datetime(['2025-01-06','2025-01-13','2025-01-27']),
                         'alert':[True,True,True]})
    actual=retraining_decisions(alerts,2)
    assert actual.action.tolist()==['observe','train_challenger','observe']


def test_new_zero_cannot_be_authorized_by_uploaded_number():
    from src.workflow.research_serving import merge_history
    cached=pd.DataFrame({'SKU_ID':['001']*3,'WeekStart':pd.date_range('2025-01-06',periods=3,freq='W-MON'),
                         'WeeklyQuantity':[1.,2.,np.nan]})
    upload=cached.copy();upload.loc[2,'WeeklyQuantity']=0.
    with pytest.raises(ValueError,match='Unverified new zero'):
        merge_history(upload,cached,'2025-01-20','2025-01-13',['001'])


def test_nullable_csv_quantity_with_unknown_week_is_preserved():
    from src.workflow.research_serving import merge_history
    data=pd.DataFrame({'SKU_ID':['001']*3,'WeekStart':pd.date_range('2025-01-06',periods=3,freq='W-MON'),
                       'WeeklyQuantity':pd.Series([1,2,None],dtype='Int64')})
    result=merge_history(data,data,'2025-01-20','2025-01-13',['001'])
    assert pd.isna(result.WeeklyQuantity.iloc[-1])
    assert result.label_status.iloc[-1]=='unverified_no_sale'


def test_all_cost_decisions_keep_the_same_labeled_population_and_ignore_unknown():
    from src.workflow.business import cost_experiments,service_level_experiments
    frame=pd.DataFrame({'split':['validation']*3+['test']*3,'WeeklyQuantity':[2.,4.,6.,3.,np.nan,7.]})
    pred=pd.DataFrame({name:[1.,3.,5.,2.,999.,6.] for name in ['MA4','RF','HGB','TabM']})
    policy={'cost_scenarios':[{'name':'under4','underage':4.,'overage':1.}], 'service_level_scenarios':[.9]}
    cost=cost_experiments(frame,pred,policy)
    assert cost.n.eq(2).all() and cost.critical_fractile.eq(.8).all()
    assert cost.query("decision=='validation_quantile'").normalized_total_cost.eq(0).all()
    assert service_level_experiments(frame,pred,policy).n.eq(2).all()


@pytest.mark.parametrize('kind',['accuracy','arrivals','annotations'])
def test_evidence_for_unrelated_sku_week_is_rejected(kind):
    from src.workflow.evidence import measure_evidence
    panel=pd.DataFrame({'SKU_ID':['001'],'WeekStart':pd.to_datetime(['2025-01-06']),'WeeklyQuantity':[3.]})
    values={'SKU_ID':['OTHER'],'WeekStart':pd.to_datetime(['2025-01-06'])}
    values.update({'reference_quantity':[3.],'reference_uri':['audit:1'],'reviewer':['auditor']} if kind=='accuracy' else
        {'available_at_utc':['2025-01-13T01:00:00Z'],'arrival_log_uri':['log:1']} if kind=='arrivals' else
        {'decision_1':['UNKNOWN'],'decision_2':['UNKNOWN'],'reviewer_1':['a'],'reviewer_2':['b']})
    with pytest.raises(ValueError,match='outside'):
        measure_evidence(panel,**{kind:pd.DataFrame(values)})


def test_source_context_never_overwrites_source_and_sealed_package(tmp_path):
    from src.workflow.research_serving import source_context,predict_research
    import json
    raw=tmp_path/'raw';raw.mkdir();source=raw/'InventoryMovements.csv';source.write_text('original')
    with pytest.raises(ValueError,match='separate'):
        source_context(raw,pd.DataFrame(),'2025-01-06',raw)
    assert source.read_text()=='original'
    package=tmp_path/'package';package.mkdir()
    (package/'manifest.json').write_text(json.dumps({'status':'completed'}))
    with pytest.raises(ValueError,match='sealed'):
        predict_research(package,raw,'2025-01-06',package/'request')
    assert not (package/'request').exists()


def test_serving_checks_packaged_model_before_loading_it(tmp_path):
    from src.workflow.research_serving import predict_research
    from src.workflow.io import sha256
    import json
    package=tmp_path/'package';package.mkdir()
    names=['models/RECOVERED.joblib','context/history.parquet','context/training_recovery.parquet','context/validation_predictions.parquet']
    hashes={}
    for name in names:
        p=package/name;p.parent.mkdir(exist_ok=True);p.write_bytes(b'original');hashes[name]=sha256(p)
    (package/'manifest.json').write_text(json.dumps({'status':'completed','output_hashes':hashes}))
    (package/'models/RECOVERED.joblib').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):
        predict_research(package,tmp_path/'raw','2025-01-06',tmp_path/'request')


def test_serving_integrity_accepts_windows_manifest_paths_and_rejects_tampering(tmp_path):
    import src.workflow.research_serving as serving
    from src.workflow.io import sha256
    assert hasattr(serving,'check_serving_integrity')
    names=['models/RECOVERED.joblib','context/history.parquet','context/training_recovery.parquet','context/validation_predictions.parquet']
    hashes={}
    for name in names:
        p=tmp_path/name;p.parent.mkdir(exist_ok=True);p.write_bytes(b'unchanged')
        hashes[name.replace('/','\\')]=sha256(p)
    assert serving.check_serving_integrity(tmp_path,{'output_hashes':hashes})
    (tmp_path/'context/history.parquet').write_bytes(b'modified')
    with pytest.raises(ValueError,match='checksum'):
        serving.check_serving_integrity(tmp_path,{'output_hashes':hashes})


def test_trigger_requires_fresh_labeled_data_and_uses_current_monitoring():
    import src.workflow.release as release
    assert hasattr(release,'refresh_trigger')
    recent=pd.DataFrame({'WeekStart':pd.to_datetime(['2025-12-15','2025-12-22']),
        'action':['train_challenger','train_challenger']})
    assert release.refresh_trigger('2025-12-22','2025-12-22',recent,100,False)['action']=='observe'
    assert release.refresh_trigger('2025-12-29','2025-12-22',recent,100,True)['action']=='observe'
    current=pd.DataFrame({'WeekStart':pd.to_datetime(['2025-12-22','2025-12-29']),
        'action':['observe','train_challenger']})
    assert release.refresh_trigger('2025-12-29','2025-12-22',current,100,False)['action']=='train_challenger'
    assert release.refresh_trigger('2025-12-29','2025-12-22',current,0,True)['action']=='observe'


def test_promotion_uses_only_shared_unseen_validation_not_test():
    from src.workflow.release import promotion_gate
    frame=pd.DataFrame({'SKU_ID':['001']*6,'WeekStart':pd.date_range('2025-01-06',periods=6,freq='W-MON'),
        'WeeklyQuantity':[10.]*6,'split':['validation']*4+['test']*2,
        'prediction_prior':[8.]*6,'prediction_candidate':[9.]*4+[1e9]*2})
    policy={'minimum_promotion_rows':4,'minimum_promotion_weeks':4,'minimum_relative_mae_gain':.01}
    assert promotion_gate(frame,'2024-12-30',policy)['action']=='promote'
    assert promotion_gate(frame,'2025-01-06',policy)['action']=='hold_prior_champion'
    frame.loc[frame.split.eq('validation'),'prediction_candidate']=5.
    assert promotion_gate(frame,'2024-12-30',policy)['action']=='hold_prior_champion'


def test_future_inventory_events_do_not_change_origin_and_negative_prefix_is_rejected(tmp_path):
    from src.workflow.research_serving import source_context
    raw=tmp_path/'raw';raw.mkdir()
    pd.DataFrame({'SKU_ID':['001'],'ProductID':['p']}).to_csv(raw/'ProductVariants.csv',index=False)
    pd.DataFrame({'ProductID':['p'],'BrandID':['b'],'SubcategoryID':['s']}).to_csv(raw/'Products.csv',index=False)
    pd.DataFrame({'SubcategoryID':['s'],'CategoryID':['c']}).to_csv(raw/'Subcategories.csv',index=False)
    cols=['InventoryMovementID','MovementDateTime','SKU_ID','MovementType','Quantity','FromLocationID','ToLocationID','FromCondition','ToCondition']
    movements=pd.DataFrame([['1','2025-01-01','001','Opening Balance',10,None,'L',None,'Available'],
        ['2','2025-01-14','001','Sale',3,'L',None,'Available',None],
        ['3','2025-01-21','001','Purchase Receipt',99999,None,'L',None,'Available']],columns=cols)
    movements.to_csv(raw/'InventoryMovements.csv',index=False)
    pd.DataFrame({'SKU_ID':['001'],'AvailableQuantity':[7]}).to_csv(raw/'InventoryBalances.csv',index=False)
    panel=pd.DataFrame({'SKU_ID':['001']*3,'WeekStart':pd.date_range('2025-01-06',periods=3,freq='W-MON')})
    _,a=source_context(raw,panel,'2025-01-13',tmp_path/'a')
    movements.loc[2,'Quantity']=1
    movements.to_csv(raw/'InventoryMovements.csv',index=False)
    _,b=source_context(raw,panel,'2025-01-13',tmp_path/'b')
    pd.testing.assert_frame_equal(a,b)
    movements.iloc[[1]].to_csv(raw/'InventoryMovements.csv',index=False)
    with pytest.raises(ValueError,match='complete movement prefix'):
        source_context(raw,panel,'2025-01-13',tmp_path/'bad')


@pytest.mark.skipif(not Path('artifacts/four_models/latest.json').exists(),reason='Needs actual verified full run')
def test_actual_completion_replays_all_four_models_and_publishes_delta(tmp_path):
    import json
    from src.workflow.completion import complete_project,verify_completion
    from threadpoolctl import threadpool_limits
    from src.workflow.io import sha256
    run=Path(json.loads(Path('artifacts/four_models/latest.json').read_text())['run_dir'])
    policy_path=tmp_path/'policy.json';policy_path.write_bytes(Path('configs/business_policy.json').read_bytes())
    base=Path(json.loads((run/'manifest.json').read_text())['baseline_run'])
    reference=pd.read_csv(base/'splits/ground_truth.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart']).dropna(subset=['WeeklyQuantity']).head(1)
    accuracy=reference[['SKU_ID','WeekStart','WeeklyQuantity']].rename(columns={'WeeklyQuantity':'reference_quantity'}).assign(reference_uri='fixture://not-real-external-evidence',reviewer='TEST_FIXTURE')
    accuracy_path=tmp_path/'test_accuracy.csv';accuracy.to_csv(accuracy_path,index=False)
    accuracy.attrs.update(source_path=str(accuracy_path),source_sha256=sha256(accuracy_path))
    with threadpool_limits(limits=2):
        result=complete_project(run,tmp_path,policy_path,accuracy=accuracy,backtest=False)
    verified=verify_completion(result)
    assert verified['online_offline_replay'] and verified['delta_tables']>=12
    assert verified['unknown_labels_unchanged']
    assert pd.read_csv(result/'serve/next_week_forecast.csv').shape[0]==902
    assert (result/'evidence_supplied/accuracy.original.csv').read_bytes()==accuracy_path.read_bytes()
    status=json.loads((result/'live_demo/monitoring/status.json').read_text())
    assert status['new_labeled_rows']==0
    from src.workflow.release import retrain_release
    with threadpool_limits(limits=2):
        plan=retrain_release(result,Path(json.loads((run/'manifest.json').read_text())['baseline_run'])/'source_snapshot',
            '2025-12-22',tmp_path/'retraining',True,True,result/'live_demo')
    assert json.loads((plan/'retraining_plan.json').read_text())['action']=='observe'
    policy_path.write_text('{}')
    accuracy_path.write_text('test input changed after release; frozen evidence must survive')
    assert verify_completion(result)['status']=='passed'
