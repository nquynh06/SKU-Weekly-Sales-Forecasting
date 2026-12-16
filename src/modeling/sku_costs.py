"""SKU-valued one-period decision scenarios with prefix-estimated parameters."""
import numpy as np
import pandas as pd
from src.workflow.features import TARGET


def sku_cost_experiments(frame,prediction,economics,policy):
    names=['MA4','RF','HGB','TabM']
    if len(frame)!=len(prediction):raise ValueError('Mismatched cost input rows')
    for key in ['SKU_ID','WeekStart']:
        left=frame[key].reset_index(drop=True);right=prediction[key].reset_index(drop=True)
        if key=='WeekStart':left,right=pd.to_datetime(left),pd.to_datetime(right)
        else:left,right=left.astype(str),right.astype(str)
        if not left.equals(right):raise ValueError('Cost prediction keys must be aligned')
    tagged=frame[['SKU_ID','WeekStart',TARGET,'split']].merge(economics,on='SKU_ID',how='left',validate='many_to_one')
    for name in names:tagged[name]=prediction[name].to_numpy()
    common=tagged[TARGET].notna() & tagged[names].notna().all(axis=1) & tagged.priced.fillna(False)
    validation=tagged.loc[common & tagged.split.eq('validation')]
    test=tagged.loc[common & tagged.split.eq('test')]
    if validation.empty or test.empty:raise ValueError('No common priced Validation/Test cohort')
    summary=[];by_sku=[];calibration=[];weekly=[]
    minimum=policy['minimum_sku_validation_rows']
    parameters=economics.loc[economics.priced].copy().set_index('SKU_ID')
    for rate in policy['annual_holding_rates']:
        if rate<=0:raise ValueError('Annual holding rates must be positive')
        for markdown in policy['markdown_fraction_scenarios']:
            if not 0<=markdown<1:raise ValueError('Invalid markdown loss fraction')
            scenario=f'holding_{rate:g}_markdown_{markdown:g}'
            cu=parameters.train_unit_margin
            co=parameters.train_unit_cost*(rate*(parameters.lead_time_days+7)/365+markdown)
            tau=cu/(cu+co)
            for name in names:
                residual=validation[TARGET]-validation[name]
                pools={sku:block.to_numpy() for sku,block in residual.groupby(validation.SKU_ID)}
                global_shift=pd.Series(np.quantile(residual.to_numpy(),tau.to_numpy()),index=tau.index)
                shifts=global_shift.copy()
                for sku,values in pools.items():
                    if len(values)>=minimum:shifts.loc[sku]=np.quantile(values,tau.loc[sku])
                for sku in tau.index:
                    calibration.append({'scenario':scenario,'model':name,'SKU_ID':sku,'Cu':cu.loc[sku],'Co':co.loc[sku],
                        'critical_fractile':tau.loc[sku],'validation_rows':len(pools.get(sku,[])),
                        'adjustment':shifts.loc[sku], 'calibration':'SKU_VALIDATION' if len(pools.get(sku,[]))>=minimum else 'POOLED_VALIDATION',
                        'parameter_scope':'PRICE_COST_LEAD_TIME_TRAIN_ONLY'})
                for decision in ['point_integer','validation_quantile_integer']:
                    adjustment=test.SKU_ID.map(shifts).to_numpy() if decision.startswith('validation') else 0.
                    q=np.ceil(np.maximum(0,test[name].to_numpy()+adjustment))
                    actual=test[TARGET].to_numpy()
                    shortage=np.maximum(actual-q,0);surplus=np.maximum(q-actual,0)
                    loss=test.SKU_ID.map(cu).to_numpy()*shortage+test.SKU_ID.map(co).to_numpy()*surplus
                    row={'scenario':scenario,'model':name,'decision':decision,'n':len(test),
                        'annual_holding_rate':rate,'markdown_fraction':markdown,'mean_quantity':q.mean(),
                        'source_unit_total_loss':loss.sum(),'source_unit_mean_loss':loss.mean(),
                        'shortfall_units':shortage.sum(),'surplus_units':surplus.sum(),
                        'observed_label_coverage':float(np.mean(actual<=q)),
                        'status':'SOURCE_CURRENCY_UNVERIFIED;COUNTERFACTUAL_COST_NOT_REALIZED_SAVINGS;OBSERVED_SALES_ONLY'}
                    summary.append(row)
                    details=pd.DataFrame({'SKU_ID':test.SKU_ID.to_numpy(),'WeekStart':test.WeekStart.to_numpy(),
                        'loss':loss,'shortfall':shortage,'surplus':surplus})
                    for sku,block in details.groupby('SKU_ID'):
                        by_sku.append({'scenario':scenario,'model':name,'decision':decision,'SKU_ID':sku,'n':len(block),
                            'source_unit_total_loss':block.loss.sum(),'shortfall_units':block.shortfall.sum(),'surplus_units':block.surplus.sum()})
                    for week,block in details.groupby('WeekStart'):
                        weekly.append({'scenario':scenario,'model':name,'decision':decision,'WeekStart':week,'n':len(block),
                            'source_unit_total_loss':block.loss.sum()})
    return pd.DataFrame(summary),pd.DataFrame(by_sku),pd.DataFrame(calibration),pd.DataFrame(weekly)
