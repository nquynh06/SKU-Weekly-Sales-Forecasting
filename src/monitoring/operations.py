"""SKU-group monitoring and explicit retraining decisions, without Test promotion."""
import numpy as np
import pandas as pd
from src.workflow.features import TARGET
from src.workflow.modeling import metrics


def retraining_decisions(alerts, required_weeks=2):
    result=alerts.sort_values('WeekStart').copy()
    previous=None;streak=0;actions=[]
    for row in result.itertuples():
        consecutive=previous is not None and row.WeekStart-previous==pd.Timedelta(weeks=1)
        streak=(streak+1 if consecutive else 1) if row.alert else 0
        actions.append('train_challenger' if streak>=required_weeks else 'observe')
        previous=row.WeekStart
    result['action']=actions
    result['promotion_policy']='Validation comparison required; never auto-promote from Test score'
    return result


def group_monitoring(frame,predictions,reference,policy,family='TabM'):
    tagged=frame.merge(reference[['SKU_ID','ABC','XYZ']],on='SKU_ID',how='left',validate='many_to_one')
    tagged['group']=tagged.ABC.fillna('U')+tagged.XYZ.fillna('U')
    tagged['prediction']=predictions[family].to_numpy()
    base=tagged.loc[tagged.split.eq('train')]
    rows=[]
    groups=sorted(tagged.group.unique())
    ref_units=base.groupby('group')[TARGET].sum(min_count=1).reindex(groups).fillna(0)
    ref_share=ref_units/ref_units.sum() if ref_units.sum()>0 else ref_units*0
    for week,block in tagged.loc[tagged.split.eq('test')].groupby('WeekStart'):
        units=block.groupby('group')[TARGET].sum(min_count=1).reindex(groups).fillna(0)
        share=units/units.sum() if units.sum()>0 else units*0
        tv=float(abs(share-ref_share).sum()/2)
        for name,group in block.groupby('group'):
            train=base.loc[base.group.eq(name)]
            coverage=float(group[TARGET].notna().mean())
            baseline_coverage=float(train[TARGET].notna().mean()) if len(train) else 0
            validation=tagged.loc[tagged.split.eq('validation') & tagged.group.eq(name)]
            mask=group[TARGET].notna() & group.prediction.notna()
            vm=validation[TARGET].notna() & validation.prediction.notna()
            score=metrics(group.loc[mask,TARGET],group.loc[mask,'prediction'])
            v=metrics(validation.loc[vm,TARGET],validation.loc[vm,'prediction'])['mae']
            coverage_alert=baseline_coverage-coverage>policy['group_coverage_drop']
            performance_alert=score['mae'] is not None and v is not None and score['mae']>v*policy['group_mae_ratio']
            rows.append({'WeekStart':week,'group':name,'rows':len(group),'label_coverage':coverage,
                'reference_coverage':baseline_coverage,'coverage_alert':coverage_alert,
                'observed_volume_share':float(share.loc[name]),'volume_share_tv':tv,
                'composition_alert':tv>policy['group_share_total_variation'],
                'performance_alert':performance_alert,'validation_mae_reference':v,**score})
    table=pd.DataFrame(rows)
    weekly=table.groupby('WeekStart')[['coverage_alert','composition_alert','performance_alert']].any()
    weekly['alert']=weekly.any(axis=1)
    return table,retraining_decisions(weekly.reset_index(),policy['persistent_alert_weeks'])
