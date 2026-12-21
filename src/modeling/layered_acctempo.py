"""Pre-model AccTEMPO adaptation for one-step retail sales forecasting.

This is deliberately separate from the six conventional DQ dimensions and
from the production model ranking. It measures whether Bronze/Silver/Gold
history supports a small, fixed forecasting probe before the main pipeline.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.workflow.features import KEYS, TARGET
from src.workflow.io import csv_write, json_write
from src.workflow.contracts import fingerprint


def build_layer_histories(snapshot, baseline_run, four_run, config, options):
    """Build common-label Bronze/Silver/Gold SKU-week panels and lag inputs."""
    from deltalake import DeltaTable
    snapshot, base, four = Path(snapshot), Path(baseline_run), Path(four_run)
    silver = DeltaTable(str(base / 'lakehouse/silver/sku_week')).to_pandas()
    lines = pd.read_csv(snapshot / 'SalesOrderLines.csv', dtype='string')
    orders = pd.read_csv(snapshot / 'SalesOrders.csv', dtype='string')
    raw = lines.merge(orders[['SalesOrderID', 'OrderDate']], on='SalesOrderID', how='inner')
    raw['SKU_ID'] = raw.SKU_ID.astype('string')
    raw['WeekStart'] = pd.to_datetime(raw.OrderDate, errors='coerce', format='mixed').dt.to_period('W-SUN').dt.start_time
    raw['Quantity'] = pd.to_numeric(raw.Quantity, errors='coerce')
    raw = raw.loc[raw.WeekStart.between(pd.Timestamp(config['start_week']), pd.Timestamp(config['end_week'])) &
                  raw.Quantity.gt(0) & np.isfinite(raw.Quantity)].copy()
    bronze = raw.groupby(KEYS, as_index=False).Quantity.sum().rename(columns={'Quantity': TARGET})
    gold = pd.read_parquet(four / 'RESEARCH_RECOVERED/shared_features.parquet')
    if 'history_estimate' not in gold:
        raise ValueError('Gold recovery history estimate is missing')
    gold = gold[KEYS + [TARGET, 'history_estimate']].copy()
    gold['layer_quantity'] = gold[TARGET].where(gold[TARGET].notna(), gold.history_estimate)
    silver = silver[KEYS + [TARGET]].copy()
    calendar = pd.date_range(pd.Timestamp(config['start_week']), pd.Timestamp(config['end_week']), freq='W-MON')
    skus = sorted(silver.SKU_ID.astype('string').unique())
    grid = pd.MultiIndex.from_product([skus, calendar], names=KEYS).to_frame(index=False)
    panels = {}
    for name, source, value in [('BRONZE', bronze, TARGET), ('SILVER', silver, TARGET), ('GOLD', gold, 'layer_quantity')]:
        panel = grid.merge(source[KEYS + [value]], on=KEYS, how='left', validate='one_to_one')
        panel = panel.rename(columns={value: 'layer_quantity'})
        panel = panel.merge(silver, on=KEYS, how='left', validate='one_to_one', suffixes=('', '_target'))
        panel[TARGET] = panel[TARGET].astype(float)
        panels[name] = panel
    for name, panel in panels.items():
        np.testing.assert_allclose(panel[TARGET], panels['SILVER'][TARGET], equal_nan=True)

    n_history = max(max(1, int(np.floor(int(options['history_weeks']) * float(v))))
                    for v in options['phases'].values())
    cohort = panels['SILVER'][KEYS + [TARGET]].copy()
    cohort['calendar_index'] = cohort.groupby('SKU_ID').cumcount()
    cohort = cohort.loc[cohort[TARGET].notna() & cohort.calendar_index.ge(n_history), KEYS]
    result = {}
    for name, panel in panels.items():
        group = panel.groupby('SKU_ID', sort=False).layer_quantity
        for lag in range(n_history, 0, -1):
            panel[f'history_lag_{lag}'] = group.shift(lag)
        result[name] = panel.merge(cohort, on=KEYS, how='inner', validate='one_to_one')
    return result


def _scores(y, pred):
    y, pred = np.asarray(y, float), np.maximum(np.asarray(pred, float), 0.)
    mae = float(np.mean(np.abs(y - pred)))
    return {'mae': mae, 'rmse': float(np.sqrt(np.mean((y - pred) ** 2))),
            'wape_pct': float(100 * np.abs(y - pred).sum() / max(y.sum(), 1e-12)),
            'bias': float(np.mean(pred - y)), 'n': int(len(y))}


def run_layered_acctempo(layer_panels, config, policy, output):
    """Run fixed Ridge and recent-mean probes on common Bronze/Silver/Gold labels.

    The regression adaptation uses M3 = 1 - MAE(probe)/MAE(Silver recent-mean
    reference) on the same phase/split/cohort. M2 equally averages the two
    fixed probes. M1 averages phase M2 scores with configured early-phase
    weights. Positive values beat the reference; zero ties; negative is worse.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'models').mkdir(exist_ok=True)
    options = policy['auxiliary']
    phase_lengths = {str(k): max(1, int(np.floor(int(options['history_weeks']) * float(v))))
                     for k, v in options['phases'].items()}
    phase_weights = options['phase_weights']
    if set(phase_lengths) != set(phase_weights) or not np.isclose(sum(phase_weights.values()), 1):
        raise ValueError('AccTEMPO phase weights must cover all phases and sum to one')
    reference = layer_panels['SILVER'].sort_values(KEYS).reset_index(drop=True)
    base = reference[KEYS + [TARGET]].copy()
    base['split'] = np.select(
        [base.WeekStart.le(pd.Timestamp(config['train_end'])), base.WeekStart.le(pd.Timestamp(config['validation_end']))],
        ['train', 'validation'], default='test')
    contract = {
        'method': 'AccTEMPO-R retail adaptation; pre-main-pipeline forecast fitness probe',
        'original_method_scope': 'Original AccTEMPO is multiclass; this regression score is an explicitly named project adaptation.',
        'task': 'one-week-ahead SKU sales regression from history available at each phase',
        'labels': 'fixed Silver observed labels; unknown labels excluded and never changed to zero',
        'probes': ['RECENT_MEAN', 'RIDGE_ALPHA_10'],
        'reference': 'Silver RECENT_MEAN forecast on the identical phase, split and scored keys',
        'M3': '1 - MAE(layer/probe) / MAE(Silver RECENT_MEAN); positive beats reference, zero ties, negative is worse',
        'M2': 'unweighted mean M3 over RECENT_MEAN and RIDGE_ALPHA_10',
        'M1': 'weighted mean M2 across P1-P4 using configured phase weights',
        'fit_policy': 'Ridge imputer/scaler/model fit on Train only; alpha=10 fixed; no tuning; Validation/Test report-only',
        'phase_lengths': phase_lengths, 'phase_weights': phase_weights,
        'cohorts': {}, 'layers': {}, 'results_scope': 'diagnostic only; does not select main champion'
    }
    masks = {s: base.split.eq(s).to_numpy() for s in ('train', 'validation', 'test')}
    for split, mask in masks.items():
        contract['cohorts'][split] = {'n': int(mask.sum()), 'keys_sha256': fingerprint(base.loc[mask], KEYS)}
    for name, panel in layer_panels.items():
        panel = panel.sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(panel[KEYS + [TARGET]], base[KEYS + [TARGET]], check_dtype=False)
        history_values = panel.filter(regex='^history_lag_').to_numpy(float)
        contract['layers'][name] = {'known_history_fraction': float(np.isfinite(history_values).mean()),
                                    'cohort_sha256': fingerprint(panel, KEYS)}

    records, predictions = [], []
    for phase, length in phase_lengths.items():
        # Each phase sees only the latest `length` completed weeks before target t.
        cols = [f'history_lag_{lag}' for lag in range(length, 0, -1)]
        train = masks['train']
        phase_inputs = {layer: layer_panels[layer].sort_values(KEYS).reset_index(drop=True)[cols].to_numpy(float)
                        for layer in layer_panels}
        train_y = masks['train'] & np.isfinite(base[TARGET].to_numpy(float))
        fallback = float(np.mean(base.loc[train_y, TARGET]))

        def recent_mean(values):
            out = np.empty(len(values), dtype=float)
            for i, row in enumerate(values):
                finite = row[np.isfinite(row)]
                out[i] = float(np.mean(finite[-min(4, length):])) if len(finite) else fallback
            return out

        reference_recent = recent_mean(phase_inputs['SILVER'])
        for layer, panel in layer_panels.items():
            panel = panel.sort_values(KEYS).reset_index(drop=True)
            x = phase_inputs[layer]
            y = base[TARGET].to_numpy(float)
            recent = recent_mean(x)
            ridge = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.0))
            ridge.fit(x[train_y], y[train_y])
            ridge_pred = np.maximum(ridge.predict(x), 0.)
            import joblib
            joblib.dump(ridge, output / 'models' / f'{layer}_{phase}_ridge.joblib')
            for split in ('validation', 'test'):
                mask = masks[split] & np.isfinite(y)
                reference_mae = _scores(y[mask], reference_recent[mask])['mae']
                if reference_mae <= 0:
                    raise ValueError(f'Invalid Silver recent-mean reference for {phase}/{split}')
                for probe, pred in [('RECENT_MEAN', recent), ('RIDGE_ALPHA_10', ridge_pred)]:
                    metric = _scores(y[mask], pred[mask])
                    m3 = 1.0 - metric['mae'] / reference_mae
                    records.append({'layer': layer, 'phase': phase, 'probe': probe, 'split': split,
                                    **metric, 'reference_mae': reference_mae, 'AccTEMPO_R_M3': m3})
                    part = base.loc[mask, KEYS + [TARGET]].copy()
                    part['layer'], part['phase'], part['probe'], part['split'] = layer, phase, probe, split
                    part['prediction'] = pred[mask]
                    predictions.append(part)
    evidence = pd.DataFrame(records)
    csv_write(evidence, output / 'measured_evidence.csv')
    pd.concat(predictions, ignore_index=True).to_parquet(output / 'forecast_probe_predictions.parquet', index=False)
    csv_write(evidence.loc[evidence.probe.eq('RECENT_MEAN')], output / 'reference_recent_mean_metrics.csv')
    m2 = evidence.groupby(['layer', 'phase', 'split'], as_index=False).AccTEMPO_R_M3.mean().rename(columns={'AccTEMPO_R_M3': 'AccTEMPO_R_M2'})
    m2['phase_weight'] = m2.phase.map(phase_weights)
    m2['weighted_M2'] = m2.AccTEMPO_R_M2 * m2.phase_weight
    m1 = m2.groupby(['layer', 'split'], as_index=False).weighted_M2.sum().rename(columns={'weighted_M2': 'AccTEMPO_R_M1'})
    csv_write(m2.drop(columns='weighted_M2'), output / 'phase_summary_M2.csv')
    csv_write(m1, output / 'layer_summary_M1.csv')
    contract['formula_note'] = 'M1/M2/M3 structure borrows the aggregation levels; regression score is a transparent project adaptation, not the original multiclass AccTEMPO formula.'
    json_write(output / 'layer_contract.json', contract)
    return evidence, m1, contract
