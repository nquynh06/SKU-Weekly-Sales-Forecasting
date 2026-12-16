"""Retrospective corroboration across operational records, never label repair."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.workflow.features import KEYS,TARGET
from src.workflow.io import csv_write,json_write


def audit_csv(frame,path):
    """Keep event seconds; weekly-only exports elsewhere use date precision."""
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding='utf-8-sig',date_format='%Y-%m-%dT%H:%M:%S.%f')


def unique_records(frame,key):
    clean=frame.drop_duplicates().copy()
    if clean[key].isna().any() or clean[key].duplicated().any():
        raise ValueError(f'Ambiguous source identifier: {key}')
    return clean


def linked_movement_comparison(clean,movements,audit_end):
    lines=unique_records(clean,'SalesOrderLineID').copy()
    lines['Quantity']=pd.to_numeric(lines.Quantity,errors='raise').astype(float)
    m=unique_records(movements,'InventoryMovementID')
    sale=m.loc[m.MovementType.str.strip().str.lower().eq('sale')].copy()
    sale['movement_date']=pd.to_datetime(sale.MovementDateTime,errors='coerce',format='mixed')
    sale['quantity']=pd.to_numeric(sale.Quantity,errors='coerce').astype(float)
    in_time=sale.movement_date.notna() & sale.movement_date.lt(pd.Timestamp(audit_end))
    sale=sale.loc[in_time].copy()
    sale['invalid_quantity']=~np.isfinite(sale.quantity) | sale.quantity.lt(0)
    known=sale.loc[sale.SalesOrderLineID.notna()]
    aggregate=known.groupby('SalesOrderLineID',as_index=False).agg(
        movement_quantity=('quantity',lambda s:s.sum(min_count=1)),movement_events=('quantity','size'),
        movement_first_date=('movement_date','min'),movement_last_date=('movement_date','max'),
        invalid_quantity=('invalid_quantity','any'),movement_sku=('SKU_ID','first'),sku_count=('SKU_ID','nunique'))
    aggregate.loc[aggregate.invalid_quantity,'movement_quantity']=np.nan
    lines=lines.merge(aggregate,on='SalesOrderLineID',how='left',validate='one_to_one')
    comparable=lines.movement_quantity.notna()
    same=np.isclose(lines.Quantity,lines.movement_quantity,equal_nan=False)
    same &= lines.SKU_ID.eq(lines.movement_sku).fillna(False).to_numpy(dtype=bool) & lines.sku_count.eq(1).to_numpy()
    lines['reference_status']=np.select([comparable & same,comparable],['MATCH','MISMATCH'],default='UNOBSERVED_AT_AUDIT_HORIZON')
    lines['reference_complete']=comparable & lines.sku_count.eq(1) & lines.SKU_ID.eq(lines.movement_sku).fillna(False)
    weeks=lines.groupby(KEYS,as_index=False).agg(order_quantity=('Quantity','sum'),
        movement_partial_quantity=('movement_quantity',lambda s:s.sum(min_count=1)),
        sales_lines=('SalesOrderLineID','size'),corroborated_lines=('reference_complete','sum'))
    weeks['movement_quantity']=weeks.movement_partial_quantity.where(weeks.sales_lines.eq(weeks.corroborated_lines))
    orphans=sale.loc[sale.SalesOrderLineID.isna() | ~sale.SalesOrderLineID.isin(lines.SalesOrderLineID)].copy()
    return lines,weeks,orphans


def delay_summary(detail,thresholds):
    rows=[]
    for event,block in detail.groupby('event',sort=True):
        block=block.loc[block.applicable] if 'applicable' in block else block
        delay=pd.to_numeric(block.delay_days,errors='coerce')
        valid=delay.loc[delay.ge(0) & np.isfinite(delay)]
        row={'event':event,'applicable':len(block),'observed_valid':len(valid),
             'negative_chronology':int(delay.lt(0).sum()),'unobserved':int(delay.isna().sum()),
             'mean_days':valid.mean(),'median_days':valid.median(),'p90_days':valid.quantile(.9),'p95_days':valid.quantile(.95),
             'metric_scope':'OPERATIONAL_EVENT_DELAY_NOT_INGEST_ARRIVAL'}
        for days in thresholds:row[f'pct_within_{days}_days']=float(valid.le(days).mean()) if len(valid) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def operational_audit(clean,orders,payments,shipments,line_comparison,audit_end,tolerance,thresholds):
    headers=unique_records(orders,'SalesOrderID')
    scope=clean.groupby('SalesOrderID',as_index=False).agg(order_date=('OrderDate','first'),
        line_units=('Quantity','sum'),gross_value=('line_revenue',lambda s:s.sum(min_count=1)),
        invalid_price_lines=('invalid_price','sum'))
    scope=scope.merge(headers[['SalesOrderID','ShippingFeeAmount','FulfillmentMethod']],on='SalesOrderID',validate='one_to_one')
    scope['order_date']=pd.to_datetime(scope.order_date,errors='coerce')
    scope['shipping_fee']=pd.to_numeric(scope.ShippingFeeAmount,errors='coerce').astype(float)
    scope['expected_order_amount']=(scope.gross_value+scope.shipping_fee).where(scope.invalid_price_lines.eq(0) & scope.shipping_fee.ge(0))
    pay=unique_records(payments,'PaymentID')
    pay['payment_date']=pd.to_datetime(pay.PaymentDate,errors='coerce',format='mixed')
    pay['amount']=pd.to_numeric(pay.PaymentAmount,errors='coerce').astype(float)
    pay=pay.loc[pay.payment_date.lt(audit_end)].copy()
    invalid_payment=pay.amount.isna() | ~np.isfinite(pay.amount.astype(float)) | pay.amount.lt(0)
    pay['invalid_payment']=invalid_payment
    totals=pay.groupby('SalesOrderID',as_index=False).agg(paid_amount=('amount',lambda s:s.sum(min_count=1)),
        payment_first_date=('payment_date','min'),payment_last_date=('payment_date','max'),invalid_payment=('invalid_payment','any'))
    totals.loc[totals.invalid_payment,'paid_amount']=np.nan
    scope=scope.merge(totals,on='SalesOrderID',how='left',validate='one_to_one')
    known=scope.expected_order_amount.notna() & scope.paid_amount.notna()
    scope['payment_reference_status']=np.select([known & np.isclose(scope.expected_order_amount,scope.paid_amount,atol=tolerance,rtol=0),known],
        ['MATCH_AT_HORIZON','PARTIAL_OR_INCONSISTENT_AT_HORIZON'],default='UNAVAILABLE_AT_HORIZON')
    # First event at which observed payments cover the expected amount, not merely last installment.
    steps=pay.merge(scope[['SalesOrderID','expected_order_amount']],on='SalesOrderID',how='inner',validate='many_to_one')
    steps=steps.sort_values(['SalesOrderID','payment_date','PaymentID'])
    steps['cumulative_payment']=steps.groupby('SalesOrderID').amount.cumsum()
    reached=steps.loc[steps.cumulative_payment.ge(steps.expected_order_amount-tolerance) & ~steps.invalid_payment]
    fully_paid=reached.groupby('SalesOrderID').payment_date.min().rename('fully_paid_date')
    scope=scope.merge(fully_paid,on='SalesOrderID',how='left',validate='one_to_one')
    scope.loc[scope.invalid_payment.fillna(False),'fully_paid_date']=pd.NaT
    shipment=unique_records(shipments,'ShipmentID')
    shipment['shipment_date']=pd.to_datetime(shipment.ShipmentDate,errors='coerce',format='mixed')
    shipment['final_date']=pd.to_datetime(shipment.FinalStatusDate,errors='coerce',format='mixed')
    shipment['normalized_status']=shipment.ShipmentStatus.str.strip().str.lower().replace({'deliverd':'delivered','fail':'failed','canceled':'cancelled'})
    shipment=shipment.loc[shipment.shipment_date.lt(audit_end)].copy()
    shipment['invalid_delivery_chronology']=shipment.final_date.lt(shipment.shipment_date)
    shipment['raw_final_date']=shipment.final_date.where(shipment.invalid_delivery_chronology)
    shipment['delivered_date']=shipment.final_date.where(shipment.normalized_status.eq('delivered') & shipment.final_date.lt(audit_end))
    delivery=shipment.groupby('SalesOrderID',as_index=False).agg(shipment_date=('shipment_date','min'),
        delivered_date=('delivered_date','max'),shipments=('ShipmentID','size'),delivered_shipments=('delivered_date','count'),
        invalid_delivery_chronology=('invalid_delivery_chronology','any'),invalid_final_date=('raw_final_date','min'))
    delivery.loc[delivery.shipments.ne(delivery.delivered_shipments) | delivery.invalid_delivery_chronology,'delivered_date']=pd.NaT
    scope=scope.merge(delivery,on='SalesOrderID',how='left',validate='one_to_one')
    sold=line_comparison.groupby('SalesOrderID',as_index=False).agg(sale_date=('movement_last_date','max'),complete_reference=('reference_complete','all'))
    sold.loc[~sold.complete_reference,'sale_date']=pd.NaT
    scope=scope.merge(sold,on='SalesOrderID',how='left',validate='one_to_one')
    mode=scope.FulfillmentMethod.str.strip().str.lower().str.replace(r'\s+',' ',regex=True)
    scope['fulfillment_mode']=mode.replace({'take away':'immediate takeaway','store pick-up':'store pickup','delivery':'home delivery'})
    rows=[]
    for event,column in [('sale_movement','sale_date'),('first_payment','payment_first_date'),('fully_paid','fully_paid_date'),
                         ('shipment','shipment_date'),('delivery','delivered_date')]:
        data=scope[['SalesOrderID','order_date',column,'fulfillment_mode']].copy()
        data['event']=event;data['event_date']=pd.to_datetime(data[column])
        data['delay_days']=(data.event_date-data.order_date).dt.total_seconds()/86400
        data['applicable']=scope.fulfillment_mode.eq('home delivery').to_numpy() if event in ('shipment','delivery') else True
        rows.append(data[['SalesOrderID','order_date','event','event_date','delay_days','applicable','fulfillment_mode']])
    detail=pd.concat(rows,ignore_index=True)
    return scope,detail,delay_summary(detail,thresholds)


def sku_economics(clean,purchase,train_end,skus):
    data=clean.loc[clean.WeekStart.le(pd.Timestamp(train_end))].copy()
    for c in ['Quantity','ActualSellingPrice','UnitCostAtSale']:data[c]=pd.to_numeric(data[c],errors='coerce').astype(float)
    valid=data.Quantity.gt(0) & data.ActualSellingPrice.gt(0) & data.UnitCostAtSale.gt(0)
    valid &= np.isfinite(data[['Quantity','ActualSellingPrice','UnitCostAtSale']]).all(axis=1)
    priced=data.loc[valid].copy();priced['revenue']=priced.Quantity*priced.ActualSellingPrice;priced['cost_value']=priced.Quantity*priced.UnitCostAtSale
    agg=priced.groupby('SKU_ID').agg(train_priced_units=('Quantity','sum'),train_revenue=('revenue','sum'),train_cost_value=('cost_value','sum'),train_priced_lines=('Quantity','size'))
    agg['train_unit_price']=agg.train_revenue/agg.train_priced_units
    agg['train_unit_cost']=agg.train_cost_value/agg.train_priced_units
    agg['train_unit_margin']=agg.train_unit_price-agg.train_unit_cost
    result=pd.DataFrame({'SKU_ID':sorted(skus)}).merge(agg,on='SKU_ID',how='left',validate='one_to_one')
    result['lead_time_days']=np.nan;result['lead_time_status']='ASSUMED_7_DAYS_NO_PREFIX_RECEIPTS';result['lead_reference_rows']=0
    if all(len(purchase.get(k,pd.DataFrame())) for k in ['PurchaseOrderLines','PurchaseOrders','PurchaseReceipts','PurchaseReceiptLines']):
        pol=unique_records(purchase['PurchaseOrderLines'],'PurchaseOrderLineID')
        po=unique_records(purchase['PurchaseOrders'],'PurchaseOrderID')
        receipts=unique_records(purchase['PurchaseReceipts'],'PurchaseReceiptID')
        rl=unique_records(purchase['PurchaseReceiptLines'],'PurchaseReceiptLineID')
        joined=rl.merge(receipts[['PurchaseReceiptID','PurchaseOrderID','ReceiptDate']],on='PurchaseReceiptID',validate='many_to_one')
        joined=joined.merge(pol[['PurchaseOrderLineID','PurchaseOrderID','SKU_ID']],on=['PurchaseOrderLineID','PurchaseOrderID'],validate='many_to_one')
        joined=joined.merge(po[['PurchaseOrderID','OrderDate']],on='PurchaseOrderID',validate='many_to_one')
        joined['receipt_date']=pd.to_datetime(joined.ReceiptDate,errors='coerce',format='mixed')
        joined['order_date']=pd.to_datetime(joined.OrderDate,errors='coerce',format='mixed')
        joined['lead_days']=(joined.receipt_date-joined.order_date).dt.total_seconds()/86400
        prefix=joined.receipt_date.lt(pd.Timestamp(train_end)+pd.Timedelta(days=7)) & joined.lead_days.ge(0)
        prefix &= pd.to_numeric(joined.AcceptedQuantity,errors='coerce').gt(0)
        lead=joined.loc[prefix].groupby('SKU_ID').lead_days.agg(['median','count'])
        result['lead_time_days']=result.SKU_ID.map(lead['median'])
        observed=result.lead_time_days.notna()
        result.loc[observed,'lead_time_status']='OBSERVED_RECEIPT_EVENTS_IN_TRAIN'
        result['lead_reference_rows']=result.SKU_ID.map(lead['count']).fillna(0).astype(int)
    result['lead_time_days']=result.lead_time_days.fillna(7.)
    result['priced']=result.train_unit_margin.gt(0) & result.train_unit_cost.gt(0)
    result['parameter_scope']='TRAIN_ONLY_SOURCE_CURRENCY_UNVERIFIED'
    return result


def run_source_audit(snapshot,clean,panel,config,policy,output):
    from pathlib import Path
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    names=['SalesOrders','InventoryMovements','Payments','Shipments','PurchaseOrderLines','PurchaseOrders','PurchaseReceipts','PurchaseReceiptLines']
    tables={name:pd.read_csv(Path(snapshot)/f'{name}.csv',dtype='string') for name in names}
    data=clean.copy()
    data['OrderDate']=pd.to_datetime(data.OrderDate);data['WeekStart']=pd.to_datetime(data.WeekStart)
    data['Quantity']=pd.to_numeric(data.Quantity).astype(float)
    data['price']=pd.to_numeric(data.ActualSellingPrice,errors='coerce').astype(float)
    data['invalid_price']=~np.isfinite(data.price) | data.price.lt(0)
    data['line_revenue']=(data.Quantity*data.price).where(~data.invalid_price)
    end=pd.Timestamp(config['end_week'])+pd.Timedelta(days=7+policy['audit_grace_days'])
    lines,weeks,orphans=linked_movement_comparison(data,tables['InventoryMovements'],end)
    scope=lines.WeekStart.between(pd.Timestamp(config['start_week']),pd.Timestamp(config['end_week']))
    lines=lines.loc[scope].copy();weeks=weeks.loc[weeks.WeekStart.between(pd.Timestamp(config['start_week']),pd.Timestamp(config['end_week']))]
    audit_csv(lines,output/'sales_movement_line_comparison.csv');csv_write(weeks,output/'sales_movement_week_comparison.csv')
    audit_csv(lines.loc[lines.reference_status.ne('MATCH')],output/'movement_review_queue.csv');audit_csv(orphans,output/'orphan_sale_movements.csv')
    clean_scope=data.loc[data.WeekStart.between(pd.Timestamp(config['start_week']),pd.Timestamp(config['end_week']))]
    order_comparison,delays,summary=operational_audit(clean_scope,tables['SalesOrders'],tables['Payments'],tables['Shipments'],lines,end,
        policy['amount_absolute_tolerance'],policy['operational_delay_scenarios_days'])
    audit_csv(order_comparison,output/'order_payment_shipment_comparison.csv')
    audit_csv(order_comparison.loc[order_comparison.payment_reference_status.ne('MATCH_AT_HORIZON')],output/'payment_review_queue.csv')
    chronology=order_comparison.loc[order_comparison.invalid_delivery_chronology.fillna(False)]
    audit_csv(chronology,output/'shipment_status_chronology_queue.csv')
    audit_csv(delays,output/'operational_delay_details.csv');csv_write(summary,output/'operational_delay_summary.csv')
    audit_csv(delays.loc[delays.delay_days.lt(0)],output/'negative_chronology_queue.csv')
    economics=sku_economics(data,tables,config['train_end'],panel.SKU_ID.unique())
    csv_write(economics,output/'sku_economics_train.csv')
    edges=np.quantile(panel.loc[panel.WeekStart.le(pd.Timestamp(config['train_end'])),TARGET].dropna(),[1/3,2/3])
    paired=weeks.loc[weeks.movement_quantity.notna()].copy()
    a=np.searchsorted(edges,paired.order_quantity,side='right');b=np.searchsorted(edges,paired.movement_quantity,side='right')
    kappa=cohen_kappa_score(a,b,labels=[0,1,2]) if len(paired) and len(set(a)|set(b))>1 else np.nan
    agreement={'scope':'TWO_OPERATIONAL_SOURCE_CHANNELS_NOT_TWO_HUMAN_REVIEWERS','n':len(paired),
        'tier_edges_train_only':edges.tolist(),'kappa':float(kappa) if np.isfinite(kappa) else None,
        'quantity_exact_agreement':float(np.isclose(paired.order_quantity,paired.movement_quantity).mean()) if len(paired) else None,
        'zero_labels_authorized':False,'audit_end_exclusive':str(end)}
    json_write(output/'source_agreement_kappa.json',agreement)
    report={'scope':'INTERNAL_CROSS_SOURCE_CORROBORATION_NOT_EXTERNAL_CERTIFICATION',
        'audit_end_exclusive':str(end),'line_status_counts':lines.reference_status.value_counts().to_dict(),
        'payment_status_counts':order_comparison.payment_reference_status.value_counts().to_dict(),
        'orders_with_status_before_dispatch':len(chronology),
        'operational_delays_not_ingest_arrival':True,'tier_source_agreement':agreement,
        'train_priced_skus':int(economics.priced.sum()),'observed_prefix_lead_time_skus':int(economics.lead_time_status.eq('OBSERVED_RECEIPT_EVENTS_IN_TRAIN').sum())}
    json_write(output/'source_audit_summary.json',report)
    return report,economics
