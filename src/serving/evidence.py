"""Accept provenance-bearing evidence; never synthesize independent truth."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

KEYS=['SKU_ID','WeekStart']


def _validate(frame, columns):
    if set(columns)-set(frame):
        raise ValueError(f'Evidence missing required columns: {sorted(set(columns)-set(frame))}')
    if frame.empty or frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError('Evidence needs nonempty unique valid keys')
    for field in [c for c in columns if c in ('reference_uri','reviewer','arrival_log_uri','reviewer_1','reviewer_2')]:
        if frame[field].isna().any() or frame[field].astype(str).str.strip().eq('').any():
            raise ValueError('Evidence provenance is required')


def _bind(panel,frame):
    evidence=frame.copy()
    evidence['SKU_ID']=evidence.SKU_ID.astype('string')
    evidence['WeekStart']=pd.to_datetime(evidence.WeekStart,errors='raise')
    if evidence.WeekStart.isna().any() or evidence.WeekStart.dt.dayofweek.ne(0).any() or evidence.duplicated(KEYS).any():
        raise ValueError('Evidence must have unique Monday-start keys')
    keys=panel[KEYS].copy();keys['SKU_ID']=keys.SKU_ID.astype('string');keys['WeekStart']=pd.to_datetime(keys.WeekStart)
    checked=evidence.merge(keys,on=KEYS,how='left',validate='one_to_one',indicator=True)
    if checked['_merge'].ne('both').any():
        raise ValueError('Evidence contains SKU-week keys outside this release')
    return evidence


def measure_evidence(panel, accuracy=None, arrivals=None, annotations=None, sla_hours=24):
    result={key:{'status':'UNAVAILABLE_NO_INDEPENDENT_EVIDENCE','value':None,'n':0}
            for key in ('independent_accuracy','timeliness','annotation_agreement')}
    if accuracy is not None:
        _validate(accuracy,KEYS+['reference_quantity','reference_uri','reviewer'])
        evidence=_bind(panel,accuracy)
        canonical=panel.copy();canonical['SKU_ID']=canonical.SKU_ID.astype('string')
        checked=canonical.merge(evidence,on=KEYS,how='inner',validate='one_to_one')
        q=pd.to_numeric(checked.reference_quantity,errors='raise')
        if q.isna().any() or q.lt(0).any() or not np.isfinite(q).all():
            raise ValueError('Independent reference quantities must be known nonnegative finite')
        known=checked.WeeklyQuantity.notna()
        result['independent_accuracy']={'status':'SUPPLIED_EXTERNAL_REFERENCE_NOT_INDEPENDENTLY_CERTIFIED',
            'value':float(np.isclose(checked.loc[known,'WeeklyQuantity'],q.loc[known]).mean()) if known.any() else None,
            'n':int(known.sum()),'reference_rows_without_model_label':int((~known).sum())}
    if arrivals is not None:
        _validate(arrivals,KEYS+['available_at_utc','arrival_log_uri'])
        arrivals=_bind(panel,arrivals)
        arrived=pd.to_datetime(arrivals.available_at_utc,utc=True,errors='raise')
        # WeekStart is a business calendar date in Asia/Ho_Chi_Minh.
        end=(pd.to_datetime(arrivals.WeekStart).dt.tz_localize('Asia/Ho_Chi_Minh')+pd.Timedelta(days=7)).dt.tz_convert('UTC')
        if arrived.isna().any() or (arrived<end).any():
            raise ValueError('Closed-week label availability cannot precede week end')
        hours=(arrived-end).dt.total_seconds()/3600
        result['timeliness']={'status':'SUPPLIED_AVAILABILITY_LOG','value':float(hours.le(sla_hours).mean()),
            'n':len(arrivals),'sla_hours':sla_hours,'mean_delay_hours':float(hours.mean())}
    if annotations is not None:
        _validate(annotations,KEYS+['decision_1','decision_2','reviewer_1','reviewer_2'])
        annotations=_bind(panel,annotations)
        if annotations.reviewer_1.eq(annotations.reviewer_2).any():
            raise ValueError('Agreement requires distinct reviewers')
        allowed={'ELIGIBLE_ZERO','UNKNOWN','OUT_OF_SCOPE'}
        if not set(annotations.decision_1).issubset(allowed) or not set(annotations.decision_2).issubset(allowed):
            raise ValueError('Invalid annotation decision')
        labels=set(annotations.decision_1)|set(annotations.decision_2)
        kappa=cohen_kappa_score(annotations.decision_1,annotations.decision_2) if len(labels)>1 else np.nan
        result['annotation_agreement']={'status':'SUPPLIED_TWO_REVIEWER_ANNOTATIONS',
            'value':float(kappa) if np.isfinite(kappa) else None,'n':len(annotations),
            'percent_agreement':float(annotations.decision_1.eq(annotations.decision_2).mean()),
            'zero_labels_authorized':False}
    return result
