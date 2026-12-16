"""Sourced, configurable operational reference and normalized cost scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.workflow.features import TARGET
from src.workflow.enrichment import purity_entropy


def business_reference(panel, train_end, policy):
    scope = panel.loc[panel.WeekStart.le(pd.Timestamp(train_end))]
    agg = scope.groupby('SKU_ID')[TARGET].agg(observed_units=lambda s:s.sum(min_count=1), known_weeks='count',
                                             grid_weeks='size', mean_observed='mean', std_observed=lambda s:s.std(ddof=0))
    agg['coverage'] = agg.known_weeks / agg.grid_weeks
    agg['cv_observed'] = agg.std_observed / agg.mean_observed.replace(0, np.nan)
    agg = agg.reset_index().sort_values(['observed_units','SKU_ID'], ascending=[False,True], na_position='last')
    total = agg.observed_units.sum()
    prior_share = (agg.observed_units.fillna(0).cumsum() - agg.observed_units.fillna(0)) / total if total > 0 else pd.Series(np.nan,index=agg.index)
    a,b = policy['abc_cumulative_units']
    agg['ABC'] = np.select([prior_share.lt(a),prior_share.lt(b)],['A','B'],default='C')
    agg.loc[agg.observed_units.isna(),'ABC']='U'
    x,y = policy['xyz_cv_thresholds']
    sufficient = agg.known_weeks.ge(policy['minimum_known_weeks']) & agg.coverage.ge(policy['minimum_coverage_for_xyz']) & agg.mean_observed.gt(0)
    agg['XYZ'] = np.select([sufficient & agg.cv_observed.le(x),sufficient & agg.cv_observed.le(y),sufficient],['X','Y','Z'],default='U')
    agg['reference_segment'] = agg.ABC + agg.XYZ
    agg['reference_status'] = np.where(sufficient,'RULE_BASED_OBSERVED_SALES_REFERENCE','LOW_COVERAGE_NOT_DEMAND_CLASS')
    agg['action'] = np.select([agg.XYZ.eq('U'),agg.ABC.eq('A') & agg.XYZ.eq('Z'),agg.ABC.eq('A')],
        ['investigate_feed_and_lifecycle','review_inventory_and_high_variability','prioritize_weekly_replenishment_review'],default='standard_review')
    return agg.sort_values('SKU_ID').reset_index(drop=True)


def cluster_business_evaluation(frame, reference, train_end):
    sample = frame.loc[frame.WeekStart.le(pd.Timestamp(train_end)) & frame.eligible].copy()
    # One SKU -> one dominant cluster; no target-week class is fed into clustering.
    labels = sample.groupby('SKU_ID').cluster.agg(lambda s:int(s.mode().iloc[0])).rename('cluster')
    joined = reference.merge(labels, on='SKU_ID', how='inner', validate='one_to_one')
    usable = joined.XYZ.ne('U')
    subset = joined.loc[usable]
    if subset.empty:
        summary={'status':'UNAVAILABLE_LOW_REFERENCE_COVERAGE','n':0}
    else:
        purity, entropy = purity_entropy(subset.cluster, subset.reference_segment)
        summary={'status':'POLICY_REFERENCE_NOT_HUMAN_GROUND_TRUTH','n':len(subset), 'purity':purity,
                 'entropy_bits':entropy,'ari':adjusted_rand_score(subset.reference_segment,subset.cluster)}
    return joined, summary


def mismatch_cost(actual, quantity, underage, overage):
    if underage <= 0 or overage <= 0:
        raise ValueError('Scenario penalties must be positive')
    actual,quantity=np.asarray(actual,dtype=float),np.asarray(quantity,dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(quantity).all():
        raise ValueError('Scenario cost requires known finite paired observations')
    return underage*np.maximum(actual-quantity,0)+overage*np.maximum(quantity-actual,0)


def residual_adjustment(actual, prediction, validation_mask, quantile):
    a,p=np.asarray(actual,dtype=float),np.asarray(prediction,dtype=float)
    mask=np.asarray(validation_mask,dtype=bool) & np.isfinite(a) & np.isfinite(p)
    if not 0 < quantile < 1 or not mask.any():
        raise ValueError('Quantile calibration requires known Validation residuals')
    return float(np.quantile(a[mask]-p[mask],quantile))


def cost_experiments(frame, prediction, policy, names=('MA4','RF','HGB','TabM')):
    common=frame[TARGET].notna() & prediction[list(names)].notna().all(axis=1)
    validation=common & frame.split.eq('validation')
    test=common & frame.split.eq('test')
    rows=[]
    for scenario in policy['cost_scenarios']:
        cu,co=scenario['underage'],scenario['overage']
        tau=cu/(cu+co)
        for model in names:
            shift=residual_adjustment(frame[TARGET],prediction[model],validation,tau)
            for mode,adjustment in [('point_forecast',0.),('validation_quantile',shift)]:
                actual=frame.loc[test,TARGET].to_numpy()
                q=np.maximum(0,prediction.loc[test,model].to_numpy()+adjustment)
                cost=mismatch_cost(actual,q,cu,co)
                rows.append({'scenario':scenario['name'],'model':model,'decision':mode,'n':len(actual),
                    'critical_fractile':tau,'validation_residual_adjustment':adjustment,
                    'normalized_total_cost':cost.sum(),'normalized_cost_per_labeled_week':cost.mean(),
                    'shortfall_units':np.maximum(actual-q,0).sum(),'surplus_units':np.maximum(q-actual,0).sum(),
                    'labeled_week_coverage_rate':float(np.mean(actual<=q)),
                    'status':'SCENARIO_NOT_ACTUAL_MONEY;OBSERVED_LABELS_ONLY;L1_REVIEW_PERIOD'})
    return pd.DataFrame(rows)


def service_level_experiments(frame,prediction,policy,names=('MA4','RF','HGB','TabM')):
    common=frame[TARGET].notna() & prediction[list(names)].notna().all(axis=1)
    validation=common & frame.split.eq('validation')
    test=common & frame.split.eq('test')
    rows=[]
    for tau in policy['service_level_scenarios']:
        for model in names:
            shift=residual_adjustment(frame[TARGET],prediction[model],validation,tau)
            actual=frame.loc[test,TARGET].to_numpy()
            q=np.maximum(0,prediction.loc[test,model].to_numpy()+shift)
            rows.append({'model':model,'target_quantile':tau,'n':len(actual),
                'validation_adjustment':shift,'mean_quantity':float(q.mean()),
                'observed_labeled_week_coverage':float(np.mean(actual<=q)),
                'status':'H1_NORMALIZED_SCENARIO_NOT_LATENT_DEMAND_SERVICE_LEVEL'})
    return pd.DataFrame(rows)
