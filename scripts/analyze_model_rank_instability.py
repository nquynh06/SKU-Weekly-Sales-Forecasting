"""Diagnose validation/test rank changes without refitting or tuning on Test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/four_models/20261214T200105032439Z/RESEARCH_RECOVERED"
OUT = ROOT / "artifacts/model_rank_diagnostics/20261215"


def metric(actual, pred):
    err = np.asarray(pred) - np.asarray(actual)
    return {"n": len(err), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "bias": float(err.mean()), "wape_pct": float(100 * np.abs(err).sum() / np.abs(actual).sum())}


def paired_week_bootstrap(block, reps=20000, seed=714):
    weekly = block.assign(delta=np.abs(block.TabM - block.WeeklyQuantity) - np.abs(block.HGB - block.WeeklyQuantity))
    agg = weekly.groupby("WeekStart").delta.agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(agg), size=(reps, len(agg)))
    values = agg["sum"].to_numpy()[samples].sum(axis=1) / agg["count"].to_numpy()[samples].sum(axis=1)
    return {"mean_delta_mae_tabm_minus_hgb": float(weekly.delta.mean()),
            "ci95_low": float(np.quantile(values, .025)), "ci95_high": float(np.quantile(values, .975)),
            "weeks_resampled_as_blocks": len(agg), "bootstrap_reps": reps,
            "sign_interpretation": "positive means HGB has lower MAE"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(RUN / "shared_features.parquet")
    pred = pd.read_csv(RUN / "predictions.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    data = frame.merge(pred[["SKU_ID", "WeekStart", "RF", "HGB", "TabM"]], on=["SKU_ID", "WeekStart"], validate="one_to_one")
    y = "WeeklyQuantity"
    rows, week_rows = [], []
    for split in ("validation", "test"):
        base = data.split.eq(split) & data[y].notna()
        common = base & data[["RF", "HGB", "TabM"]].notna().all(axis=1)
        cohort = data.loc[common].copy()
        for model in ("RF", "HGB", "TabM"):
            rows.append({"split": split, "model": model, **metric(cohort[y].to_numpy(), cohort[model].to_numpy())})
        rows.append({"split": split, "model": "LABEL_PROFILE", "n": int(base.sum()),
            "positive_share": float(data.loc[base, y].gt(0).mean()), "mean": float(data.loc[base,y].mean()),
            "median": float(data.loc[base,y].median()), "p90": float(data.loc[base,y].quantile(.9)),
            "p99": float(data.loc[base,y].quantile(.99)), "sd": float(data.loc[base,y].std())})
        for week, group in cohort.groupby("WeekStart"):
            for model in ("RF", "HGB", "TabM"):
                score = metric(group[y].to_numpy(), group[model].to_numpy())
                week_rows.append({"split": split, "WeekStart": week, "model": model, **score,
                    "actual_mean": float(group[y].mean()), "positive_share": float(group[y].gt(0).mean()),
                    "scored_skus": int(group.SKU_ID.nunique())})

    weekly = pd.DataFrame(week_rows)
    weekly.to_csv(OUT / "weekly_model_metrics.csv", index=False)
    monthly_rows = []
    test_mask = data.split.eq("test") & data[y].notna() & data[["HGB", "TabM"]].notna().all(axis=1)
    test_data = data.loc[test_mask].copy()
    test_data["month"] = test_data.WeekStart.dt.to_period("M").astype(str)
    for month, group in test_data.groupby("month"):
        for model in ("HGB", "TabM"):
            monthly_rows.append({"month": month, "model": model, **metric(group[y].to_numpy(), group[model].to_numpy()),
                "actual_mean": float(group[y].mean()), "sku_weeks": len(group), "weeks": int(group.WeekStart.nunique())})
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(OUT / "test_month_metrics.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "split_metrics_and_target_profile.csv", index=False)
    bootstrap = {}
    for split in ("validation", "test"):
        common = data.loc[data.split.eq(split) & data[y].notna() & data[["HGB","TabM"]].notna().all(axis=1),
                          ["WeekStart", "SKU_ID", y, "HGB", "TabM"]]
        bootstrap[split] = paired_week_bootstrap(common, seed=714 + (split == "test"))
        perweek = weekly.query("split == @split").pivot(index="WeekStart", columns="model", values="mae")
        bootstrap[split]["hgb_better_weeks"] = int((perweek.HGB < perweek.TabM).sum())
        bootstrap[split]["tabm_better_weeks"] = int((perweek.TabM < perweek.HGB).sum())
        bootstrap[split]["tie_weeks"] = int((perweek.TabM == perweek.HGB).sum())

    # Distribution drift audit. All bins are defined from the Train distribution.
    num = ["lag_1", "mean_8", "mean_13", "known_13", "zero_fraction_8", "weeks_since_positive",
           "coverage_13", "positive_mean_13", "ledger_available_end_1", "ledger_receipts_1"]
    drift = []
    train = data.loc[data.split.eq("train")]
    for col in num:
        source = pd.to_numeric(train[col], errors="coerce")
        finite = source[np.isfinite(source)]
        if finite.nunique() < 2:
            continue
        edges = np.unique(np.quantile(finite, np.linspace(0,1,11)))
        if len(edges) < 3:
            edges = np.linspace(finite.min(), finite.max(), 11)
        edges[0], edges[-1] = -np.inf, np.inf
        expected = pd.cut(source, edges, include_lowest=True).value_counts(normalize=True, sort=False).to_numpy()
        for split in ("validation", "test"):
            vals = pd.to_numeric(data.loc[data.split.eq(split), col], errors="coerce")
            valid = vals[np.isfinite(vals)]
            actual = pd.cut(valid, edges, include_lowest=True).value_counts(normalize=True, sort=False).to_numpy()
            eps = 1e-6
            psi = float(np.sum((actual - expected) * np.log((actual + eps) / (expected + eps))))
            ks = float(ks_2samp(finite, valid).statistic) if len(valid) else np.nan
            drift.append({"feature": col, "comparison": f"{split}_vs_train", "train_n": len(finite),
                "comparison_n": len(valid), "missing_train": float(source.isna().mean()),
                "missing_comparison": float(vals.isna().mean()), "psi_train_decile_bins": psi, "ks_statistic": ks})
    drift_df = pd.DataFrame(drift).sort_values(["comparison", "psi_train_decile_bins"], ascending=[True,False])
    drift_df.to_csv(OUT / "feature_drift.csv", index=False)

    report = {"source_run": str(RUN), "common_cohort_sizes": {s:int(((data.split.eq(s)) & data[y].notna() & data[["RF","HGB","TabM"]].notna().all(axis=1)).sum()) for s in ("validation","test")},
        "target_profile": pd.DataFrame(rows).query("model == 'LABEL_PROFILE'").to_dict(orient="records"),
        "paired_week_bootstrap_tabm_minus_hgb": bootstrap,
        "drift_top_features": {s: drift_df.query("comparison == @key").head(5).to_dict(orient="records") for s,key in (("validation","validation_vs_train"),("test","test_vs_train"))},
        "notes": ["This is diagnosis only; it does not retune on Test.", "PSI bins are deciles from Train and are descriptive screening, not a formal hypothesis test.", "Weekly bootstrap treats WeekStart as the resampling block; with 19/20 weeks uncertainty remains coarse."]}
    (OUT / "diagnostics.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md = ["# Diagnosing the HGB–TabM validation/test rank change", "",
        "This report uses the original strict-label `RESEARCH_RECOVERED` run. Models are scored on the exact common learned-model cohort in each split. No model is tuned on Test.", "",
        "## Split-level target and model metrics", "", "See `split_metrics_and_target_profile.csv` and `weekly_model_metrics.csv`.", "",
        "## Paired uncertainty", "", "The interval resamples whole weeks, retaining the cross-SKU grouping within each week. A positive `TabM − HGB` MAE difference favors HGB. Only 19 validation and 20 test week blocks are available, so intervals are coarse.", "",
        "```json", json.dumps(bootstrap, indent=2), "```", "",
        "## Feature drift", "", "`feature_drift.csv` reports train-decile PSI and KS statistics for selected demand, gap, and inventory features. These statistics indicate which signals shifted; they do not by themselves prove a data defect or causal explanation. `test_month_metrics.csv` splits the test-window errors by calendar month to show whether a few regimes dominate the aggregate.", "",
        "## Interpretation limits", "", "With a single fixed validation window and a single later test window, a difference in winners can reflect true temporal regime change, sample noise, hyperparameter overfit to one validation interval, or label-selection bias (unknown no-sale weeks). It cannot by itself identify which cause dominates. Multiple pre-test rolling-origin folds and a final untouched test are needed before claiming a robust champion.", ""]
    (OUT / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(OUT)
    print(json.dumps(bootstrap, indent=2))
    print(drift_df.groupby("comparison").head(5).to_string(index=False))


if __name__ == "__main__":
    main()
