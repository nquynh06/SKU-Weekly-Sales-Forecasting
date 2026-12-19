"""Reproducible refresh command with chronological splits and no Test promotion."""
from datetime import datetime,timezone
from pathlib import Path
import json
import pandas as pd
from src.workflow.io import json_write,sha256


def refresh_trigger(closed_week,snapshot_end,decisions,new_labeled_rows,scheduled):
    closed,end=pd.Timestamp(closed_week),pd.Timestamp(snapshot_end)
    fresh=bool(len(decisions) and pd.Timestamp(decisions.iloc[-1].WeekStart)==closed)
    persistent=bool(fresh and decisions.iloc[-1].action=='train_challenger')
    ready=closed>end and new_labeled_rows>0 and fresh
    return {'action':'train_challenger' if ready and (persistent or scheduled) else 'observe',
        'fresh_monitoring':fresh,'new_labeled_rows':int(new_labeled_rows),'persistent_alert':persistent,
        'scheduled_refresh_due':scheduled,'new_closed_week':closed>end}


def promotion_gate(comparison,prior_fit_through,policy):
    import numpy as np
    from src.workflow.modeling import metrics
    if comparison.duplicated(['SKU_ID','WeekStart']).any():raise ValueError('Duplicate promotion keys')
    scope=comparison.split.eq('validation') & comparison.WeekStart.gt(pd.Timestamp(prior_fit_through))
    labeled=scope & comparison.WeeklyQuantity.notna()
    paired=labeled & comparison[['prediction_prior','prediction_candidate']].notna().all(axis=1)
    rows=comparison.loc[paired]
    coverage=float(paired.sum()/labeled.sum()) if labeled.sum() else 0.
    prior=metrics(rows.WeeklyQuantity,rows.prediction_prior)
    candidate=metrics(rows.WeeklyQuantity,rows.prediction_candidate)
    enough=len(rows)>=policy['minimum_promotion_rows'] and rows.WeekStart.nunique()>=policy['minimum_promotion_weeks'] and coverage>=.8
    better=enough and candidate['mae']<=prior['mae']*(1-policy['minimum_relative_mae_gain'])
    accepted=better and candidate['wape_pct'] is not None and candidate['wape_pct']<=40
    return {'action':'promote' if accepted else 'hold_prior_champion','paired_rows':len(rows),
        'unseen_validation_weeks':int(rows.WeekStart.nunique()),'paired_coverage':coverage,
        'prior':prior,'candidate':candidate,'test_used_for_promotion':False,
        'reason':'shared unseen Validation and improvement gate' if accepted else 'insufficient shared unseen Validation or insufficient improvement'}


def compare_and_promote(prior,candidate,raw_dir,closed_week,output):
    from .completion import verify_completion
    from .research_serving import predict_research
    import joblib
    import numpy as np
    prior,candidate,output=Path(prior),Path(candidate),Path(output)
    verify_completion(prior);verify_completion(candidate)
    output.mkdir(parents=True,exist_ok=True)
    pm=json.loads((prior/'manifest.json').read_text());cm=json.loads((candidate/'manifest.json').read_text())
    old=joblib.load(prior/'models/RECOVERED.joblib')
    predict_research(prior,raw_dir,closed_week,output/'prior_replay')
    prior_pred=pd.read_csv(output/'prior_replay/monitoring/historical_predictions.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
    source=Path(cm['four_model_run'])/'RESEARCH_RECOVERED/predictions.csv'
    new=pd.read_csv(source,dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
    new=new.loc[new.split.eq('validation'),['SKU_ID','WeekStart','WeeklyQuantity','split',cm['selected_family']]]
    joined=new.merge(prior_pred,on=['SKU_ID','WeekStart'],how='left',suffixes=('_candidate','_prior'),validate='one_to_one')
    valid=joined.WeeklyQuantity_prior.notna()
    if not np.allclose(joined.loc[valid,'WeeklyQuantity_candidate'],joined.loc[valid,'WeeklyQuantity_prior']):
        raise ValueError('Promotion labels differ across releases')
    joined=joined.rename(columns={'WeeklyQuantity_candidate':'WeeklyQuantity','prediction':'prediction_prior',cm['selected_family']:'prediction_candidate'})
    result=promotion_gate(joined,old['fit_through'],cm['policy'])
    result.update(prior_release=str(prior),candidate_release=str(candidate),
        input_hashes={str(prior/'manifest.json'):sha256(prior/'manifest.json'),str(candidate/'manifest.json'):sha256(candidate/'manifest.json')})
    from src.workflow.io import csv_write
    csv_write(joined,output/'shared_validation_comparison.csv');json_write(output/'promotion_gate.json',result)
    if result['action']=='promote':
        json_write(candidate.parent/'latest.json',{'run_id':candidate.name,'run_dir':str(candidate.resolve()),'promotion_gate':str((output/'promotion_gate.json').resolve())})
    return result


def retrain_release(current,raw_dir,closed_week,output_base,plan_only=False,if_triggered=False,monitoring_dir=None):
    from .completion import verify_completion,complete_project
    current,raw_dir,output_base=Path(current).resolve(),Path(raw_dir).resolve(),Path(output_base).resolve()
    verify_completion(current)
    manifest=json.loads((current/'manifest.json').read_text(encoding='utf-8'))
    end=pd.Timestamp(closed_week)
    if end.dayofweek!=0:raise ValueError('Closed week must be Monday')
    old=json.loads((Path(manifest['four_model_run'])/'manifest.json').read_text())['config']
    config={**old,'end_week':str(end.date()),'validation_end':str((end-pd.Timedelta(weeks=20)).date()),
            'train_end':str((end-pd.Timedelta(weeks=39)).date())}
    if end<pd.Timestamp(old['end_week']):raise ValueError('A refresh cannot move the release cutoff backward')
    if raw_dir==output_base or raw_dir.is_relative_to(output_base) or output_base.is_relative_to(raw_dir):
        raise ValueError('Raw and release output paths must be separate and non-nested')
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(manifest['completed_at_utc'])).total_seconds()/86400
    scheduled=elapsed>=manifest['policy']['retrain_interval_days']
    if monitoring_dir is None:
        decision={'action':'observe','reason':'Fresh request monitoring required; run predict-research first'}
    else:
        monitor=Path(monitoring_dir)
        status=json.loads((monitor/'monitoring/status.json').read_text())
        receipt=json.loads((monitor/'request.json').read_text())
        if receipt.get('history_mode')!='raw_aggregation':
            raise ValueError('Raw-based retraining requires raw-aggregation monitoring; provide transaction sources and rerun without --history')
        if sha256(monitor/'history_input.csv')!=receipt['history_sha256']:
            raise ValueError('Monitored history changed; rerun predict-research')
        if Path(status['source_release']).resolve()!=current or pd.Timestamp(status['closed_week'])!=end:
            raise ValueError('Monitoring receipt belongs to another release or closed week')
        for name,digest in receipt['raw_source_hashes'].items():
            if sha256(raw_dir/name)!=digest:raise ValueError('Sources changed since monitoring; rerun predict-research')
        decisions=pd.read_csv(monitor/'monitoring/retraining_decisions.csv',parse_dates=['WeekStart'])
        decision=refresh_trigger(end,old['end_week'],decisions,status['new_labeled_rows'],scheduled)
        if not if_triggered and decision['fresh_monitoring'] and decision['new_closed_week'] and decision['new_labeled_rows']>0:
            decision['action']='train_challenger'
    plan={'prior_release':str(current),'prior_manifest_sha256':sha256(current/'manifest.json'),
          'closed_week':str(end.date()),**decision,
          'config':config,'promotion':'Validation selection on new time split; never on Test',
          'rollback':'prior release is immutable; new pointer changes only after complete verification'}
    output_base.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    plan_dir=output_base/stamp;plan_dir.mkdir()
    json_write(plan_dir/'retraining_plan.json',plan)
    if plan_only or plan['action']=='observe':
        print(json.dumps(plan,indent=2));return plan_dir
    from src.workflow.pipeline import run
    from src.workflow.experiments import run_experiments
    from src.workflow.four_models import complete_tabm
    from src.workflow.tabm_adapter import tabm_settings
    baseline=run(config,plan_dir/'baseline',raw_dir)
    settings=json.loads(Path('configs/missing_weeks_experiments.json').read_text())
    research=run_experiments(baseline,plan_dir/'research',settings)
    four=complete_tabm(baseline,research,plan_dir/'four_models',tabm_settings(config))
    candidate=complete_project(four,Path('artifacts/completed_project'),Path('configs/business_policy.json'),promote=False)
    try:
        result=compare_and_promote(current,candidate,raw_dir,closed_week,plan_dir/'promotion')
    except ValueError as exc:
        result={'action':'hold_prior_champion','reason':str(exc)}
        json_write(plan_dir/'promotion_error.json',result)
    print(json.dumps(result,indent=2))
    return candidate
