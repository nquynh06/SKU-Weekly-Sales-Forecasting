"""Rule-level six-dimensional measurements with explicit denominators and evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd


def measure(frame, *, layer, table, keys, required, date_col=None, valid=None,
            consistent=None, accuracy=None, accuracy_note="No independent reference truth", reference_end=None):
    rows = []
    def add(dimension, rule, passed, total, note="", status="MEASURED"):
        rows.append({"layer": layer, "table": table, "dimension": dimension, "rule": rule,
                     "passed": passed, "denominator": total,
                     "score": passed / total if passed is not None and total else None,
                     "status": status, "note": note})
    present = frame[required].notna() & frame[required].astype("string").apply(lambda s: s.str.strip().ne(""))
    add("completeness", "required_cells_present", int(present.sum().sum()), frame.shape[0] * len(required))
    add("uniqueness", "unique_key_surplus", len(frame) - int(frame.duplicated(keys).sum()), len(frame),
        "1 - surplus duplicate keys / rows; exclusions are exported separately")
    add("validity", "domain_rules", int(valid.fillna(False).sum()) if valid is not None else None,
        len(frame), status="MEASURED" if valid is not None else "UNAVAILABLE")
    add("consistency", "cross_field_or_foreign_key_rules",
        int(consistent.fillna(False).sum()) if consistent is not None else None, len(frame),
        status="MEASURED" if consistent is not None else "UNAVAILABLE")
    add("accuracy", "reference_reconciliation", int(accuracy.fillna(False).sum()) if accuracy is not None else None,
        len(frame), accuracy_note, status="PROXY" if accuracy is not None else "UNAVAILABLE")
    # No ingestion timestamps in these source CSVs: event dates cannot prove arrival SLA.
    add("timeliness", "arrival_within_weekly_sla", None, len(frame),
        "Source has no event ingestion/availability timestamps; cannot measure arrival delay", "UNAVAILABLE")
    if date_col and reference_end is not None:
        dates = pd.to_datetime(frame[date_col], errors="coerce", format="mixed")
        add("timeliness", "event_date_within_snapshot_proxy", int(dates.le(pd.Timestamp(reference_end)).sum()),
            len(frame), "Historical snapshot date bound; not an arrival SLA", "PROXY")
    return rows


def panel_quality(panel, reference, layer, enriched_columns=()):
    qty = panel.WeeklyQuantity
    status = panel.label_status
    expected = np.select([qty.gt(0), qty.eq(0)], ["observed_positive", "verified_zero"], default="unverified_no_sale")
    consistent = status.eq(expected)
    ref = reference.set_index(["SKU_ID", "WeekStart"]).WeeklyQuantity
    check = ref.reindex(pd.MultiIndex.from_frame(panel[["SKU_ID", "WeekStart"]])).to_numpy(dtype=float)
    accuracy = pd.Series(np.isclose(qty.astype(float), check, equal_nan=False), index=panel.index)
    rows = measure(panel, layer=layer, table="sku_week", keys=["SKU_ID", "WeekStart"],
                   required=["SKU_ID", "WeekStart", "WeeklyQuantity"],
                   valid=(qty.isna() | (qty.ge(0) & np.isfinite(qty))) & panel.WeekStart.dt.dayofweek.eq(0),
                   consistent=consistent, accuracy=accuracy,
                   accuracy_note="Known quantities agree with cleaned source aggregation. Unknowns unverified; not external truth.")
    if enriched_columns:
        count = int(panel[list(enriched_columns)].notna().sum().sum())
        rows.append({"layer": layer, "table": "sku_week_features", "dimension": "completeness",
                     "rule": "feature_cells_present", "passed": count,
                     "denominator": len(panel) * len(enriched_columns),
                     "score": count / (len(panel) * len(enriched_columns)), "status": "MEASURED",
                     "note": "Past quantities may be missing; imputation is fit on training only"})
    return rows


def weekly_quality(frame, layer):
    return frame.groupby("WeekStart", as_index=False).agg(
        rows=("SKU_ID", "size"), known_targets=("WeeklyQuantity", "count"),
        observed_units=("WeeklyQuantity", lambda s: s.sum(min_count=1))).assign(layer=layer)


def weekly_dimension_quality(frame, layer, source):
    """Measure six quality dimensions by SKU-week; never infer arrival SLA or external truth."""
    keys = ["SKU_ID", "WeekStart"]
    required = set(keys + ["WeeklyQuantity", "label_status"])
    if required - set(frame.columns):
        raise ValueError(f"Missing panel columns: {sorted(required - set(frame.columns))}")
    if set(keys + ["Quantity"]) - set(source.columns):
        raise ValueError("Source must contain SKU_ID, WeekStart, and Quantity")

    reference = source.groupby(keys).Quantity.sum()
    result = []
    for week, rows in frame.groupby("WeekStart", sort=True, dropna=False):
        quantity = pd.to_numeric(rows.WeeklyQuantity, errors="coerce")
        n_rows = len(rows)

        def append(dimension, passed, denominator, status="MEASURED", note=""):
            result.append({
                "WeekStart": week,
                "layer": layer,
                "dimension": dimension,
                "passed": passed,
                "denominator": denominator,
                "score": passed / denominator if passed is not None and denominator else None,
                "status": status if denominator else "UNAVAILABLE",
                "note": note,
            })

        complete_keys = rows[keys].notna().all(axis=1)
        append("completeness", int(complete_keys.sum()), n_rows,
               note="SKU and week keys present; unknown target labels are reported separately.")
        unique_rows = n_rows - int(rows.duplicated(keys).sum())
        append("uniqueness", unique_rows, n_rows,
               note="1 - duplicate SKU-week rows / rows.")

        known = quantity.notna()
        valid = known & np.isfinite(quantity) & quantity.ge(0)
        monday = pd.to_datetime(rows.WeekStart, errors="coerce").dt.dayofweek.eq(0)
        valid &= monday.to_numpy()
        append("validity", int(valid.sum()), int(known.sum()),
               note="Known targets are finite, nonnegative, and assigned to Monday-start weeks.")

        expected_status = np.select(
            [quantity.gt(0), quantity.eq(0)],
            ["observed_positive", "verified_zero"],
            default="unverified_no_sale",
        )
        consistent = rows.label_status.fillna("").astype(str).to_numpy() == expected_status
        append("consistency", int(consistent.sum()), n_rows,
               note="label_status agrees with observed-positive, verified-zero, or unverified-NA quantity.")

        positive = quantity.gt(0)
        indexed_rows = pd.MultiIndex.from_frame(rows.loc[positive, keys])
        expected_quantity = reference.reindex(indexed_rows).to_numpy(dtype=float)
        actual_quantity = quantity.loc[positive].to_numpy(dtype=float)
        reconciled = np.isfinite(expected_quantity) & np.isclose(actual_quantity, expected_quantity)
        append("accuracy", int(reconciled.sum()), int(positive.sum()),
               status="PROXY",
               note="Positive known labels reconcile to this run's cleaned sales aggregate; this is not independent truth.")
        append("timeliness", None, 0, status="UNAVAILABLE",
               note="Source has no ingestion/availability timestamps; weekly arrival SLA cannot be measured.")
    return pd.DataFrame(result)


def acc_tempo(evidence: pd.DataFrame,phase_weights=None,model_weights=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Original M3/M2/M1 equations, for supplied multiclass evidence only.

    Sanity factors must already be measured according to the cited methodology.
    No regression error is relabeled as a classification score.
    """
    sanity = ["s_nan", "s_maj_jsd", "s_ent", "s_drift", "s_eff", "s_leak"]
    perf = ["macro_f1", "balanced_accuracy", "mcc", "kappa"]
    keys = ["variant", "model", "phase"]
    if evidence.empty or evidence[keys].isna().any().any() or evidence.duplicated(keys).any():
        raise ValueError("Need unique nonempty variant/model/phase evidence")
    x = evidence.copy()
    for c in sanity + perf:
        low = -1 if c in ("mcc", "kappa") else 0
        if not np.isfinite(x[c]).all() or not x[c].between(low, 1).all():
            raise ValueError(f"Invalid measured factor: {c}")
    committees = x.groupby("variant").apply(lambda d: set(zip(d.model, d.phase)), include_groups=False)
    first = committees.iloc[0]
    if any(c != first for c in committees) or len(first) != x.model.nunique() * x.phase.nunique():
        raise ValueError("Each variant needs the same complete model x phase committee")
    x["S_perf"] = (x.macro_f1 * x.balanced_accuracy * (x.mcc + 1) / 2 * (x.kappa + 1) / 2) ** .25
    x["S_san"] = x[sanity].prod(axis=1) ** (1 / 6)
    x["AccTEMPO_M3"] = x.S_perf ** .6 * x.S_san ** .4
    def weights(mapping,values):
        w={value:1/len(values) for value in values} if mapping is None else mapping
        if set(w)!=set(values) or any(not np.isfinite(v) or v<0 for v in w.values()) or not np.isclose(sum(w.values()),1):
            raise ValueError('Weights must cover the complete committee and sum to one')
        return w
    models=weights(model_weights,x.model.unique());phases=weights(phase_weights,x.phase.unique())
    x['weighted_M3']=x.AccTEMPO_M3*x.model.map(models)
    m2=x.groupby(['variant','phase'],as_index=False).weighted_M3.sum().rename(columns={'weighted_M3':'AccTEMPO_M2'})
    m2['weighted_M2']=m2.AccTEMPO_M2*m2.phase.map(phases)
    m1=m2.groupby('variant',as_index=False).weighted_M2.sum().rename(columns={'weighted_M2':'AccTEMPO_M1'})
    x=x.drop(columns='weighted_M3');m2=m2.drop(columns='weighted_M2')
    return x, m2, m1
