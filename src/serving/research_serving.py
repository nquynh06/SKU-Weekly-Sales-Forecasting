"""Frozen RECOVERED feature reconstruction for real H=1 requests.

Cached prefix estimates are the original forward-crossfit TRAIN history, not
test labels. Recovery and every other transformer remain frozen at inference.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.workflow.features import KEYS, TARGET, validate_panel
from src.workflow.research_features import build_context, catalog, inventory_ledger
from src.workflow.serving import history_from_transactions
from src.workflow.io import csv_write, json_write, sha256


def merge_history(upload, cached, closed_week, fit_through, sku_universe):
    end, fitted = pd.Timestamp(closed_week), pd.Timestamp(fit_through)
    if end.dayofweek != 0 or end < fitted:
        raise ValueError('Closed week must be Monday and not earlier than fitted history')
    source = upload[KEYS + [TARGET]].copy()
    source['SKU_ID'] = source.SKU_ID.astype('string')
    source['WeekStart'] = pd.to_datetime(source.WeekStart, errors='raise')
    source[TARGET] = pd.to_numeric(source[TARGET], errors='raise').astype('float64')
    if source[KEYS].isna().any().any() or source.SKU_ID.str.strip().eq('').any():
        raise ValueError('Missing history keys')
    if source.duplicated(KEYS).any():
        raise ValueError('Duplicate SKU-week history')
    if source.WeekStart.dt.dayofweek.ne(0).any():
        raise ValueError('History weeks must be Monday')
    if (source[TARGET].dropna().lt(0).any() or not np.isfinite(source[TARGET].dropna()).all()):
        raise ValueError('History quantities must be nonnegative finite or unknown')
    source = source.loc[source.WeekStart.le(end)]
    base = cached.loc[cached.WeekStart.le(end), KEYS + [TARGET]].copy()
    base['SKU_ID'] = base.SKU_ID.astype('string')
    base[TARGET] = base[TARGET].astype('float64')
    zero = source.loc[source[TARGET].eq(0)].merge(base,on=KEYS,how='left',suffixes=('_upload','_cached'))
    if len(zero) and not zero[f'{TARGET}_cached'].eq(0).all():
        raise ValueError('Unverified new zero labels require reviewed evidence and a new training release')
    check = source.loc[source.WeekStart.le(fitted)].merge(
        base, on=KEYS, how='left', suffixes=('_upload', '_fitted'), indicator=True, validate='one_to_one')
    if len(check) and (check['_merge'].ne('both').any() or not np.allclose(
            check[f'{TARGET}_upload'], check[f'{TARGET}_fitted'], equal_nan=True)):
        raise ValueError('Changed fitted targets or new fitted-prefix SKU: retrain required')
    merged = pd.concat([base, source], ignore_index=True).drop_duplicates(KEYS, keep='last')
    if merged.empty:
        raise ValueError('No closed history')
    skus = sorted(set(map(str, sku_universe)) | set(merged.SKU_ID))
    index = pd.MultiIndex.from_product([skus, pd.date_range(base.WeekStart.min(), end, freq='W-MON')], names=KEYS)
    result = merged.set_index(KEYS).reindex(index).reset_index()
    result['label_status'] = np.select([result[TARGET].gt(0), result[TARGET].eq(0)],
        ['observed_positive', 'verified_zero'], default='unverified_no_sale')
    validate_panel(result)
    return result


def frozen_repair(frame, recovery, method, training_cache):
    result = frame.copy()
    prefix = frame.WeekStart.le(recovery.fit_through)
    estimates = pd.Series(np.nan, index=frame.index, dtype=float)
    mapped = frame[KEYS].merge(training_cache[KEYS + ['history_estimate']], on=KEYS,
                               how='left', validate='one_to_one')
    estimates.loc[prefix] = mapped.loc[prefix, 'history_estimate'].to_numpy()
    later = ~prefix
    if later.any():
        estimates.loc[later] = recovery.predict(frame.loc[later], method)
    repaired = frame[TARGET].isna() & frame.has_prior_observed.eq(1) & estimates.notna()
    result['history_estimate'] = frame[TARGET].where(~repaired, estimates)
    result['history_was_repaired'] = repaired
    group = result.groupby('SKU_ID', sort=False)
    for lag in (1, 2, 3, 4):
        result[f'recovered_lag_{lag}'] = group.history_estimate.shift(lag)
    result['recovered_mean_8'] = group.history_estimate.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    result['recovered_std_8'] = group.history_estimate.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std(ddof=0))
    result['repaired_fraction_13'] = group.history_was_repaired.transform(lambda s: s.astype(float).shift(1).rolling(13, min_periods=1).mean())
    return result


def prepare_research(history, metadata, inventory, transforms, config, training_cache, closed_week):
    target = pd.Timestamp(closed_week) + pd.Timedelta(weeks=1)
    future = pd.DataFrame({'SKU_ID': sorted(history.SKU_ID.unique()), 'WeekStart': target,
                           TARGET: np.nan, 'label_status': 'future_unknown'})
    panel = pd.concat([history.loc[history.WeekStart.le(closed_week)], future], ignore_index=True)
    frame = build_context(panel, config, metadata, inventory)
    frame = transforms['baseline_enricher'].transform(frame)
    frame = transforms['catalog_encoder'].transform(frame)
    frame = frozen_repair(frame, transforms['recovery'], transforms['recovery_method'], training_cache)
    frame = transforms['gap_cluster'].transform(frame)
    frame.loc[frame.WeekStart.eq(target), 'split'] = 'future'
    return frame


def source_context(raw_dir, panel, closed_week, output):
    """Cut movement EVENTS at origin; snapshot end balances are diagnostic only."""
    raw_dir,output=Path(raw_dir).resolve(),Path(output).resolve()
    if raw_dir==output or raw_dir.is_relative_to(output) or output.is_relative_to(raw_dir):
        raise ValueError('Source and context output must be separate and non-nested')
    output.mkdir(parents=True, exist_ok=True)
    metadata = catalog(raw_dir)
    moves = pd.read_csv(raw_dir / 'InventoryMovements.csv', dtype='string')
    quantities=pd.to_numeric(moves.Quantity,errors='coerce')
    if quantities.isna().any() or not np.isfinite(quantities.astype(float)).all() or quantities.lt(0).any():
        raise ValueError('Inventory quantities must be finite and nonnegative')
    dates = pd.to_datetime(moves.MovementDateTime, errors='coerce')
    if dates.isna().any():
        raise ValueError('Invalid inventory timestamp')
    limit = pd.Timestamp(closed_week) + pd.Timedelta(days=7)
    retained = moves.loc[dates.lt(limit)]
    if retained.empty:
        raise ValueError('Inventory movement history unavailable at origin')
    csv_write(retained, output / 'InventoryMovements.csv')
    balances = pd.read_csv(raw_dir / 'InventoryBalances.csv', dtype='string')
    csv_write(balances, output / 'InventoryBalances.csv')
    inventory, status = inventory_ledger(output, panel, output)
    if status['negative_timestamp_levels']:
        raise ValueError('Negative inventory ledger: provide complete movement prefix and opening balances')
    status.update(origin_event_cutoff_exclusive=str(limit), excluded_future_movements=int(dates.ge(limit).sum()),
                  balance_comparison='diagnostic only; balance snapshot is not dated and never a feature')
    json_write(output / 'origin_inventory_audit.json', status)
    return metadata, inventory


def check_serving_integrity(package,manifest):
    package=Path(package)
    hashes={str(name).replace('\\','/'):digest for name,digest in manifest.get('output_hashes',{}).items()}
    critical=['models/RECOVERED.joblib','context/history.parquet','context/training_recovery.parquet','context/validation_predictions.parquet']
    for name in critical:
        path=package/name
        if not path.is_file() or hashes.get(name)!=sha256(path):
            raise ValueError(f'Packaged model/context checksum mismatch: {name}')
    return True


def predict_research(package, raw_dir, closed_week, output, history=None, *, _building=False):
    import joblib
    from datetime import datetime,timezone
    package, raw_dir, output = Path(package).resolve(), Path(raw_dir).resolve(), Path(output).resolve()
    if raw_dir==output or raw_dir.is_relative_to(output) or output.is_relative_to(raw_dir):
        raise ValueError('Raw source and output must be separate and non-nested')
    manifest=__import__('json').loads((package/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']=='completed' and (output==package or output.is_relative_to(package) or package.is_relative_to(output)):
        raise ValueError('Cannot write requests inside or over a sealed package')
    if manifest['status']=='completed':
        check_serving_integrity(package,manifest)
    elif not (_building and manifest['status']=='running' and output==package/'live_demo'):
        raise ValueError('Serving requires a completed verified package')
    received_at=datetime.now(timezone.utc).isoformat()
    source_hashes={p.name:sha256(p) for p in raw_dir.glob('*.csv')}
    history_override=history is not None
    bundle = joblib.load(package / 'models/RECOVERED.joblib')
    cache = pd.read_parquet(package / 'context/history.parquet')
    training = pd.read_parquet(package / 'context/training_recovery.parquet')
    output.mkdir(parents=True, exist_ok=True)
    context = output / 'context'
    context.mkdir(exist_ok=True)
    if history is None:
        from src.data.clean_transactions import load_csv
        history, excluded, cleaning = history_from_transactions(
            load_csv(raw_dir / 'SalesOrders.csv'), load_csv(raw_dir / 'SalesOrderLines.csv'),
            start_week=bundle['config']['start_week'], end_week=closed_week,
            sku_universe=bundle['sku_universe'])
        csv_write(excluded, output / 'excluded.csv'); csv_write(cleaning, output / 'cleaning.csv')
    csv_write(history[KEYS+[TARGET]],output/'history_input.csv')
    merged = merge_history(history, cache, closed_week, bundle['fit_through'], bundle['sku_universe'])
    metadata, inventory = source_context(raw_dir, merged, closed_week, context)
    if set(merged.SKU_ID) - set(metadata.SKU_ID):
        raise ValueError('New SKU requires catalog metadata before research prediction')
    frame = prepare_research(merged, metadata, inventory, bundle['transforms'], bundle['config'], training, closed_week)
    selected = frame.loc[frame.split.eq('future')].copy()
    selected['prediction'] = np.nan
    valid = selected.eligible
    selected['MA4'] = selected['MA4'].astype(float)
    for family,model in bundle['models'].items():
        selected[family] = np.nan
        if valid.any():
            selected.loc[valid, family] = np.maximum(0, model.predict(selected.loc[valid, bundle['features']]))
    selected['prediction'] = selected[bundle['selected_family']]
    selected['model'] = bundle['name']
    selected['reason'] = np.where(valid, 'predicted', 'no_known_quantity_in_prior_13_weeks')
    result = selected[KEYS + ['OriginWeek', 'prediction', 'model', 'reason','MA4','RF','HGB','TabM']]
    csv_write(result, output / 'forecast.csv')
    selected[KEYS + bundle['features']].to_parquet(output / 'inference_features.parquet', index=False)
    # Original pre-refit Validation predictions remain the performance reference;
    # never compare current errors against in-sample refit Validation predictions.
    from src.workflow.business import business_reference
    from src.workflow.operations import group_monitoring
    reference=business_reference(cache,bundle['config']['train_end'],manifest['policy'])
    historical=frame[KEYS+[TARGET,'split']].copy()
    family=bundle['selected_family'];historical[family]=np.nan
    validation=pd.read_parquet(package/'context/validation_predictions.parquet')
    mapped=frame[KEYS].merge(validation[KEYS+[family]],on=KEYS,how='left',validate='one_to_one')
    vm=frame.split.eq('validation');historical.loc[vm,family]=mapped.loc[vm,family].to_numpy()
    test=frame.split.eq('test') & frame.eligible
    if test.any():historical.loc[test,family]=np.maximum(0,bundle['model'].predict(frame.loc[test,bundle['features']]))
    groups,decisions=group_monitoring(frame,historical,reference,manifest['policy'],family)
    monitor=output/'monitoring';monitor.mkdir(exist_ok=True)
    csv_write(groups,monitor/'group_monitoring.csv');csv_write(decisions,monitor/'retraining_decisions.csv')
    csv_write(historical.loc[frame.split.eq('test'),KEYS+[TARGET,family]].rename(columns={family:'prediction'}),monitor/'historical_predictions.csv')
    beyond=frame.WeekStart.gt(cache.WeekStart.max()) & frame.WeekStart.le(pd.Timestamp(closed_week))
    json_write(monitor/'status.json',{'closed_week':str(closed_week),'source_release':str(package),
        'reference_snapshot_end':str(cache.WeekStart.max().date()),'new_labeled_rows':int((beyond & frame[TARGET].notna()).sum()),
        'processed_at_utc':datetime.now(timezone.utc).isoformat(),'performance_reference':'sealed pre-refit Validation predictions'})
    if source_hashes!={p.name:sha256(p) for p in raw_dir.glob('*.csv')}:
        raise ValueError('Sources changed during request; retry from a stable snapshot')
    json_write(output / 'request.json', {'closed_week':closed_week, 'model':bundle['name'],
        'request_received_at_utc':received_at,'request_processed_at_utc':datetime.now(timezone.utc).isoformat(),
        'history_mode':'uploaded_override' if history_override else 'raw_aggregation',
        'history_sha256':sha256(output/'history_input.csv'),
        'raw_source_hashes':source_hashes,
        'model_sha256':sha256(package / 'models/RECOVERED.joblib'),
        'historical_arrival_truth':'not inferred from file modification time', 'target_imputed':False})
    return result
