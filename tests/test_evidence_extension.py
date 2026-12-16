import importlib.util
import numpy as np
import pandas as pd
import pytest


def test_linked_movements_sum_partial_events_and_keep_missing_reference_unknown():
    assert importlib.util.find_spec('src.workflow.source_audit') is not None
    from src.workflow.source_audit import linked_movement_comparison
    clean=pd.DataFrame({'SalesOrderLineID':['L1','L2','L3'],'SalesOrderID':['O1','O1','O2'],
        'SKU_ID':['001']*3,'WeekStart':pd.to_datetime(['2025-01-06','2025-01-06','2025-01-13']),
        'Quantity':[5.,2.,4.]})
    moves=pd.DataFrame({'InventoryMovementID':['M1','M2','M3'],'SalesOrderLineID':['L1','L1','L3'],
        'SKU_ID':['001']*3,'MovementType':['Sale']*3,'Quantity':[2.,3.,4.],
        'MovementDateTime':['2025-01-07','2025-01-08','2025-02-01']})
    lines,weeks,orphans=linked_movement_comparison(clean,moves,pd.Timestamp('2025-01-20'))
    assert lines.movement_quantity.iloc[0]==5
    assert pd.isna(lines.movement_quantity.iloc[1]) and pd.isna(lines.movement_quantity.iloc[2])
    assert weeks.movement_quantity.isna().all()
    assert weeks.movement_partial_quantity.iloc[0]==5
    assert not lines.reference_status.eq('MISMATCH').any()


def test_sku_price_cost_fit_uses_only_train_records():
    assert importlib.util.find_spec('src.workflow.source_audit') is not None
    from src.workflow.source_audit import sku_economics
    lines=pd.DataFrame({'SKU_ID':['001','001'],'WeekStart':pd.to_datetime(['2025-01-06','2025-02-03']),
        'Quantity':[2.,100.],'ActualSellingPrice':[20.,9999.],'UnitCostAtSale':[10.,999.]})
    empty={name:pd.DataFrame() for name in ['PurchaseOrderLines','PurchaseOrders','PurchaseReceipts','PurchaseReceiptLines']}
    result=sku_economics(lines,empty,pd.Timestamp('2025-01-13'),['001'])
    assert result.train_unit_price.iloc[0]==20 and result.train_unit_cost.iloc[0]==10
    assert result.lead_time_status.iloc[0]=='ASSUMED_7_DAYS_NO_PREFIX_RECEIPTS'


def test_latency_is_operational_and_negative_chronology_is_separate():
    assert importlib.util.find_spec('src.workflow.source_audit') is not None
    from src.workflow.source_audit import delay_summary
    detail=pd.DataFrame({'event':['payment']*3,'delay_days':[2.,-1.,np.nan]})
    result=delay_summary(detail,[1,3])
    row=result.iloc[0]
    assert row.observed_valid==1 and row.negative_chronology==1 and row.unobserved==1
    assert row.pct_within_3_days==1
    assert row.metric_scope=='OPERATIONAL_EVENT_DELAY_NOT_INGEST_ARRIVAL'


def test_auxiliary_tiers_and_phase_mask_cannot_see_later_history():
    assert importlib.util.find_spec('src.workflow.auxiliary_classification') is not None
    from src.workflow.auxiliary_classification import phase_prefix,fit_tier_edges,tier_labels
    x=np.array([[1.,np.nan,3.,4.,5.,6.,7.,8.,9.,10.,11.,12.,13.]])
    early=phase_prefix(x,.25)
    changed=x.copy();changed[:,3:]=99999
    np.testing.assert_allclose(early,phase_prefix(changed,.25),equal_nan=True)
    edges=fit_tier_edges(np.array([1.,2.,3.,4.,10000.]),np.array([True]*4+[False]))
    assert max(edges)<5
    labels=tier_labels(np.array([1.,np.nan,10000.]),edges)
    assert labels.tolist()==[0,-1,2]


def test_sanity_scores_measure_all_factors_and_missingness_auc():
    assert importlib.util.find_spec('src.workflow.auxiliary_classification') is not None
    from src.workflow.auxiliary_classification import sanity_scores,numerical_sanity
    p=np.full((4,3),1/3)
    mask=np.array([[True,False],[True,True],[False,True],[True,False]])
    result=sanity_scores(p,np.array([1/3]*3),mask,.7)
    assert result['s_nan']==1 and result['s_jsd']==pytest.approx(1)
    assert result['s_ent']==pytest.approx(0,abs=1e-12)
    assert result['s_eff']==pytest.approx(5/8) and result['s_leak']==pytest.approx(.3)
    assert numerical_sanity(np.array([[np.nan,.3,.7]]))==0


def test_masked_recurrent_probe_reloads_identically_and_returns_valid_probabilities(tmp_path):
    assert importlib.util.find_spec('src.workflow.auxiliary_classification') is not None
    from src.workflow.auxiliary_classification import RecurrentProbe
    import joblib
    x=np.tile(np.array([[1.,np.nan,2.],[4.,5.,6.],[10.,11.,12.]]),(15,1))
    y=np.tile([0,1,2],15)
    params={'hidden_size':8,'batch_size':16,'max_epochs':2,'patience':2,'learning_rate':.01,'weight_decay':.0001,'seed':317,'threads':1}
    for family in ['RNN','GRU','LSTM']:
        model=RecurrentProbe(family,'RAW',params).fit(x,y,x,y)
        p=model.predict_proba(x)
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
        file=tmp_path/f'{family}.joblib';joblib.dump(model,file)
        np.testing.assert_allclose(p,joblib.load(file).predict_proba(x),atol=1e-10)
        assert model.effective_mask(x).mean()==pytest.approx(8/9)


def test_weighted_acctempo_respects_phase_weights_and_shared_committee():
    from src.workflow.quality import acc_tempo
    rows=[]
    for phase,value in [('early',.25),('late',1.)]:
        rows.append({'variant':'v','model':'m','phase':phase,'macro_f1':value,'balanced_accuracy':value,
            'mcc':2*value-1,'kappa':2*value-1,**{name:1. for name in ['s_nan','s_maj_jsd','s_ent','s_drift','s_eff','s_leak']}})
    evidence=pd.DataFrame(rows)
    _,_,m1=acc_tempo(evidence,phase_weights={'early':.8,'late':.2})
    expected=.8*(.25**.6)+.2
    assert m1.AccTEMPO_M1.iloc[0]==pytest.approx(expected)


def test_audit_csv_preserves_event_time(tmp_path):
    from src.workflow.source_audit import audit_csv
    path=tmp_path/'events.csv'
    audit_csv(pd.DataFrame({'event_date':pd.to_datetime(['2025-01-06 16:30:15'])}),path)
    assert '16:30:15' in path.read_text(encoding='utf-8-sig')


def test_sku_costs_calibrate_only_validation_and_check_alignment():
    from src.workflow.sku_costs import sku_cost_experiments
    f=pd.DataFrame({'SKU_ID':['001']*4,'WeekStart':pd.date_range('2025-01-06',periods=4,freq='7D'),
        'WeeklyQuantity':[999.,5.,4.,20.],'split':['train','validation','test','test']})
    p=f[['SKU_ID','WeekStart']].copy()
    for name in ['MA4','RF','HGB','TabM']:p[name]=2.2
    e=pd.DataFrame({'SKU_ID':['001'],'priced':[True],'train_unit_margin':[10.],
        'train_unit_cost':[5.],'lead_time_days':[7.]})
    policy={'minimum_sku_validation_rows':1,'annual_holding_rates':[.25],'markdown_fraction_scenarios':[0.]}
    s,_,c,_=sku_cost_experiments(f,p,e,policy)
    assert c.adjustment.eq(2.8).all()
    calibrated=s.loc[s.decision.eq('validation_quantile_integer')]
    assert calibrated['n'].eq(2).all() and calibrated.mean_quantity.eq(5).all()
    assert calibrated.shortfall_units.eq(15).all() and calibrated.surplus_units.eq(1).all()
    with pytest.raises(ValueError,match='aligned'):
        sku_cost_experiments(f,p.iloc[::-1],e,policy)


def test_actual_arrival_capture_keeps_first_time_and_excludes_initial_backfill(tmp_path):
    from src.workflow.arrival_log import record_arrivals
    source=tmp_path/'history.csv'
    pd.DataFrame({'SKU_ID':['001'],'WeekStart':['2025-01-06'],'WeeklyQuantity':[3.]}).to_csv(source,index=False)
    report=record_arrivals(source,tmp_path/'log','2025-01-06')
    assert report['backfill_versions']==1 and report['prospective_week_rows']==0
    first=pd.read_csv(tmp_path/'log/all_receipts.csv').available_at_utc.iloc[0]
    repeated=record_arrivals(source,tmp_path/'log','2025-01-06')
    assert repeated['observed_versions']==1
    assert pd.read_csv(tmp_path/'log/all_receipts.csv').available_at_utc.iloc[0]==first


def test_delivery_before_dispatch_is_not_valid_delivery_and_invalid_payment_cannot_settle():
    from src.workflow.source_audit import operational_audit
    clean=pd.DataFrame({'SalesOrderID':['O1'],'OrderDate':pd.to_datetime(['2025-01-01']),
        'Quantity':[1.],'line_revenue':[10.],'invalid_price':[False]})
    orders=pd.DataFrame({'SalesOrderID':['O1'],'ShippingFeeAmount':['0'],'FulfillmentMethod':['Home Delivery']})
    pay=pd.DataFrame({'PaymentID':['P1','P2'],'SalesOrderID':['O1','O1'],
        'PaymentDate':['2025-01-02','2025-01-03'],'PaymentAmount':['-1','11']})
    shipments=pd.DataFrame({'ShipmentID':['S1'],'SalesOrderID':['O1'],'ShipmentDate':['2025-01-10'],
        'FinalStatusDate':['2025-01-05'],'ShipmentStatus':['Delivered']})
    lines=pd.DataFrame({'SalesOrderID':['O1'],'movement_last_date':pd.to_datetime(['2025-01-02']),
        'reference_complete':[True]})
    scope,_,_=operational_audit(clean,orders,pay,shipments,lines,pd.Timestamp('2025-02-01'),.01,[1,7])
    assert scope.invalid_delivery_chronology.iloc[0]
    assert pd.isna(scope.delivered_date.iloc[0])
    assert pd.isna(scope.fully_paid_date.iloc[0])


def test_forward_arrival_collects_new_closed_week_without_relabeling_backfill(tmp_path,monkeypatch):
    import src.ingest.arrival_log as arrival_impl
    import src.workflow.arrival_log as module
    from datetime import datetime,timezone
    class Clock:
        now_value=datetime(2026,12,15,tzinfo=timezone.utc)
        @classmethod
        def now(cls,tz):return cls.now_value
    monkeypatch.setattr(arrival_impl,'datetime',Clock)
    source=tmp_path/'history.csv';output=tmp_path/'log'
    data=pd.DataFrame({'SKU_ID':['001'],'WeekStart':['2025-01-06'],'WeeklyQuantity':[3.]})
    data.to_csv(source,index=False)
    module.record_arrivals(source,output,'2025-01-06')
    Clock.now_value=datetime(2026,12,29,tzinfo=timezone.utc)
    data=pd.concat([data,pd.DataFrame({'SKU_ID':['001'],'WeekStart':['2026-12-21'],'WeeklyQuantity':[7.]})])
    data.to_csv(source,index=False)
    report=module.record_arrivals(source,output,'2026-12-21')
    assert report['backfill_versions']==1 and report['prospective_week_rows']==1
    evidence=pd.read_csv(output/'prospective_arrival_evidence.csv')
    assert evidence.WeekStart.tolist()==['2026-12-21']
    assert pd.Timestamp(evidence.available_at_utc.iloc[0])==pd.Timestamp('2026-12-29T00:00:00Z')
