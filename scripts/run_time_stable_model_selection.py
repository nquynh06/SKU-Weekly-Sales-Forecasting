"""Nested time-ordered model selection on the full RECOVERED feature pipeline.

Selection windows tune model candidates; the immediately following window is
scored with the locked choice. Every origin refits feature transforms on that
origin's past only. Test is scored once after the selection protocol is locked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.enrich.augmentation import SALES_SCALE_POLICY

# Expanding, quarterly 13-week origins entirely before the official Test.
# First origin selects; each of the following six origins is scored with a
# configuration chosen at the immediately preceding origin.
ORIGINS = [
    ("select_1", "2024-01-01", "2024-04-01"),
    ("score_2_select_2", "2024-04-01", "2024-07-01"),
    ("score_3_select_3", "2024-07-01", "2024-09-30"),
    ("score_4_select_4", "2024-09-30", "2024-12-30"),
    ("score_5_select_5", "2024-12-30", "2025-03-31"),
    ("score_6_select_6", "2025-03-31", "2025-06-30"),
    ("score_7_final", "2025-06-30", "2025-08-04"),
]
FINAL_TRAIN_END = "2025-08-04"
FINAL_TEST_START = "2025-08-11"
FINAL_TEST_END = "2025-12-22"
SEED = 317
THREADS = 2

RF_GRID = [
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5, "max_features": 0.8},
    {"n_estimators": 160, "max_depth": 14, "min_samples_leaf": 10, "max_features": 0.8},
    {"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 20, "max_features": 1.0},
    {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 10, "max_features": 0.6},
]
HGB_GRID = [
    {"max_iter": 120, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 1.0,
     "loss": "squared_error"},
    {"max_iter": 220, "max_leaf_nodes": 31, "learning_rate": 0.03, "l2_regularization": 10.0,
     "loss": "squared_error"},
    {"max_iter": 180, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 5.0,
     "loss": "poisson"},
    {"max_iter": 180, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 5.0,
     "loss": "squared_error", "recency_half_life_weeks": 52},
]
TABM_GRID = [
    {"k": 8, "width": 64, "blocks": 2, "dropout": 0.1, "lr": 0.0015, "weight_decay": 0.001,
     "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "log1p", "loss": "smooth_l1"},
    {"k": 16, "width": 64, "blocks": 2, "dropout": 0.15, "lr": 0.001, "weight_decay": 0.001,
     "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "log1p", "loss": "smooth_l1"},
    {"k": 8, "width": 96, "blocks": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 0.001,
     "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "identity", "loss": "mae"},
    {"k": 8, "width": 64, "blocks": 2, "dropout": 0.1, "lr": 0.0015, "weight_decay": 0.001,
     "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "log1p", "loss": "mse"},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def score(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.maximum(0, np.asarray(pred, dtype=float))
    err = pred - y
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "wape_pct": float(100 * np.abs(err).sum() / np.abs(y).sum()),
            "bias": float(err.mean())}


def prepare_origin(panel, metadata, inventory, origin_name, train_end, valid_end, output):
    from src.workflow.features import HISTORY, KEYS, RAW, TARGET
    from src.workflow.research_features import (GAP, INVENTORY, PEER, CatalogEncoder,
        build_context)
    from src.workflow.enrichment import Enricher
    from src.workflow.experiments import GapCluster

    cfg = {"train_end": train_end, "validation_end": valid_end, "seed": SEED,
           "threads": THREADS, "outlier_contamination": 0.03,
           "cluster_candidates": [2, 3, 4, 5],
           "recovery_hgb": {"max_iter": 100, "max_leaf_nodes": 15,
                            "learning_rate": 0.05, "l2_regularization": 5.0}}
    frame = build_context(panel, cfg, metadata, inventory)
    fit = frame.WeekStart.le(pd.Timestamp(train_end)) & frame.eligible & frame[TARGET].notna()
    valid = frame.WeekStart.gt(pd.Timestamp(train_end)) & frame.WeekStart.le(pd.Timestamp(valid_end)) & frame.eligible & frame[TARGET].notna()

    # Fit every learned feature transform using only the current origin's past.
    enricher = Enricher(seed=SEED, candidates=(2, 3, 4), contamination=0.03).fit(frame.loc[fit])
    frame = enricher.transform(frame)
    encoder = CatalogEncoder().fit(frame.loc[fit])
    frame = encoder.transform(frame)

    # Fixed, causal rolling13 repair is chosen before the folds. It only supplies
    # lag inputs; labels are never filled or added to the supervised fit set.
    group = frame.groupby("SKU_ID", sort=False)
    estimate = frame[TARGET].where(frame[TARGET].notna(), frame["mean_13"])
    repaired_flag = frame[TARGET].isna() & frame["has_prior_observed"].eq(1) & estimate.notna()
    estimate = estimate.where(frame[TARGET].notna() | repaired_flag)
    frame["history_estimate"] = estimate
    frame["history_was_repaired"] = repaired_flag
    repaired_group = frame.groupby("SKU_ID", sort=False)["history_estimate"]
    for lag in (1, 2, 3, 4):
        frame[f"recovered_lag_{lag}"] = repaired_group.shift(lag)
    frame["recovered_mean_8"] = repaired_group.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    frame["recovered_std_8"] = repaired_group.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std(ddof=0))
    frame["repaired_fraction_13"] = frame.groupby("SKU_ID", sort=False)["history_was_repaired"].transform(
        lambda s: s.astype(float).shift(1).rolling(13, min_periods=1).mean())
    pd.testing.assert_series_equal(frame[TARGET], panel.sort_values(KEYS).reset_index(drop=True)[TARGET], check_names=False)

    gap_cluster = GapCluster().fit(frame.loc[fit], SEED)
    frame = gap_cluster.transform(frame)
    base = list(dict.fromkeys(RAW + enricher.columns))
    features = list(dict.fromkeys(base + GAP + PEER + encoder.columns + INVENTORY +
                                  [f"recovered_lag_{i}" for i in (1, 2, 3, 4)] +
                                  ["recovered_mean_8", "recovered_std_8", "repaired_fraction_13"] +
                                  gap_cluster.columns))
    if len(features) < 150:
        raise ValueError(f"Expected the full enriched feature contract, got {len(features)} columns")
    return frame, features, fit, valid, {"enricher": enricher, "catalog_encoder": encoder,
        "gap_cluster": gap_cluster, "recovery_method": "fixed causal rolling13 history-only"}


def fit_candidate(family, params, frame, features, fit_mask, valid_mask, *, validation=True, epochs=None, seed=SEED):
    from src.workflow.modeling import estimator
    from src.enrich.augmentation import augment_sales_training
    cfg = {"seed": seed, "threads": THREADS, "tabm": {"enabled": True, "device": "cpu",
            "predict_batch_size": 2048}}
    fit_frame = frame.loc[fit_mask]
    fit_x, fit_y = augment_sales_training(fit_frame, features, target="WeeklyQuantity", seed=seed)
    if family == "TabM":
        model = estimator("TabM", params, cfg)
        if validation:
            model.fit(fit_x, fit_y,
                      validation_frame=frame.loc[valid_mask, features],
                      validation_y=frame.loc[valid_mask, "WeeklyQuantity"])
        else:
            model.fit(fit_x, fit_y,
                      epochs=int(epochs or params["max_epochs"]))
        return model

    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    if family == "HGB":
        model_params = {k: v for k, v in params.items() if k != "recency_half_life_weeks"}
        estimator_obj = HistGradientBoostingRegressor(**model_params, random_state=seed, early_stopping=False)
    else:
        estimator_obj = RandomForestRegressor(**params, random_state=seed, n_jobs=THREADS)
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), estimator_obj)
    y = frame.loc[fit_mask, "WeeklyQuantity"]
    if family == "HGB" and params.get("recency_half_life_weeks"):
        age = (frame.loc[fit_mask, "WeekStart"].max() - frame.loc[fit_mask, "WeekStart"]).dt.days / 7
        weight = np.power(0.5, age.to_numpy(dtype=float) / params["recency_half_life_weeks"])
        weight = weight / weight.mean()
        model.fit(fit_x, fit_y,
                  histgradientboostingregressor__sample_weight=np.concatenate([weight, weight]))
    else:
        model.fit(fit_x, fit_y)
    return model


def candidates():
    return {"RF": RF_GRID, "HGB": HGB_GRID, "TabM": TABM_GRID}


def main():
    from src.workflow.features import KEYS, TARGET
    from src.workflow.research_features import catalog, inventory_ledger
    from src.workflow.io import json_write
    from src.workflow.modeling import metrics

    parser=argparse.ArgumentParser(description="Select a stable SKU-week forecast family using rolling origins")
    parser.add_argument("--baseline-run",type=Path)
    parser.add_argument("--research-run",type=Path)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts/model_stability_selection")
    args=parser.parse_args()
    base = args.baseline_run or Path(json.loads((ROOT / "artifacts/end_to_end/latest.json").read_text(encoding="utf-8"))["run_dir"])
    missing = args.research_run or Path(json.loads((ROOT / "artifacts/missing_weeks/latest.json").read_text(encoding="utf-8"))["run_dir"])
    base,missing,output_base=base.resolve(),missing.resolve(),args.output_dir.resolve()
    panel = pd.read_csv(base / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    panel = panel.sort_values(KEYS).reset_index(drop=True)
    inventory_path = missing / "inventory_weekly_features.csv"
    inventory = pd.read_csv(inventory_path, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    metadata = catalog(base / "source_snapshot")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_base / run_id
    output.mkdir(parents=True, exist_ok=False)
    grid = candidates()
    tuning_records, scored_records, schema_records = [], [], []
    selected_by_origin = {}
    prediction_records = []
    started = time.perf_counter()

    def tune(frame, features, fit_mask, valid_mask, origin):
        selected = {}
        for family, configs in grid.items():
            trial_predictions = []
            for candidate_id, params in enumerate(configs):
                fit_started = time.perf_counter()
                model = fit_candidate(family, params, frame, features, fit_mask, valid_mask)
                pred = model.predict(frame.loc[valid_mask, features])
                result = score(frame.loc[valid_mask, TARGET], pred)
                best_epoch = getattr(model, "best_epoch_", None)
                tuning_records.append({"origin": origin, "family": family, "candidate": candidate_id,
                    "params": params, "features": len(features), "best_epoch": best_epoch,
                    "fit_seconds": time.perf_counter() - fit_started, **result})
                trial_predictions.append((result["mae"], candidate_id, params, best_epoch))
                print(f"[{origin}] {family} candidate {candidate_id}: MAE={result['mae']:.5f}", flush=True)
            _, candidate_id, params, best_epoch = min(trial_predictions, key=lambda item: (item[0], item[1]))
            selected[family] = {"candidate": candidate_id, "params": params, "best_epoch": best_epoch}
        return selected

    for index, (origin, train_end, valid_end) in enumerate(ORIGINS):
        print(f"\n=== {origin}: fit through {train_end}, validate through {valid_end} ===", flush=True)
        origin_dir = output / "origins" / origin
        origin_dir.mkdir(parents=True, exist_ok=True)
        frame, features, fit_mask, valid_mask, transforms = prepare_origin(
            panel, metadata, inventory, origin, train_end, valid_end, origin_dir)
        if not fit_mask.any() or not valid_mask.any():
            raise ValueError(f"Empty train/validation cohort at {origin}")
        # All learned families share the same known-label eligible cohort.
        common_valid = valid_mask
        schema_records.append({"origin": origin, "train_end": train_end, "validation_end": valid_end,
            "feature_count": len(features), "features": features, "train_rows": int(fit_mask.sum()),
            "validation_rows": int(common_valid.sum()),
            "validation_weeks": int(frame.loc[common_valid, "WeekStart"].nunique()),
            "feature_fit_policy": "All learned transforms fit on current-origin train rows only; rolling13 history estimates use prior observations only"})

        if index > 0:
            locked_origin = ORIGINS[index - 1][0]
            locked = selected_by_origin[locked_origin]
            for family, config in locked.items():
                params = config["params"]
                model = fit_candidate(family, params, frame, features, fit_mask, valid_mask,
                    validation=False, epochs=config["best_epoch"], seed=SEED)
                pred = np.maximum(0, model.predict(frame.loc[common_valid, features]))
                result = score(frame.loc[common_valid, TARGET], pred)
                scored_records.append({"scored_origin": origin, "selected_at_origin": locked_origin,
                    "family": family, "candidate": config["candidate"], "params": params,
                    "train_end": train_end, "validation_end": valid_end,
                    "validation_weeks": int(frame.loc[common_valid, "WeekStart"].nunique()),
                    "features": len(features), **result})
                part = frame.loc[common_valid, KEYS + [TARGET]].copy()
                part["origin"] = origin
                part["model"] = family
                part["prediction"] = pred
                prediction_records.append(part)
                print(f"[{origin}] locked {family}: MAE={result['mae']:.5f}", flush=True)

        # This origin is now historical. Its validation period may select the
        # next origin's candidate but is not reused as that next score.
        if index < len(ORIGINS) - 1:
            selected_by_origin[origin] = tune(frame, features, fit_mask, common_valid, origin)
        # Write durable checkpoints after each origin instead of waiting for
        # the complete experiment to finish and materialize Parquet in memory.
        pd.DataFrame(tuning_records).to_json(output / "candidate_search_checkpoint.json", orient="records", indent=2)
        pd.DataFrame(scored_records).to_csv(output / "prequential_scores_checkpoint.csv", index=False)
        pd.DataFrame(schema_records).to_json(output / "origin_feature_contracts_checkpoint.json", orient="records", indent=2)
        if prediction_records:
            pd.concat(prediction_records, ignore_index=True).to_parquet(
                output / "prequential_predictions_checkpoint.parquet", index=False)
        selected_checkpoint = [{"origin": k, "family": family, **value}
            for k, families in selected_by_origin.items() for family, value in families.items()]
        pd.DataFrame(selected_checkpoint).to_json(output / "selected_configurations_checkpoint.json",
                                                   orient="records", indent=2)

    scores = pd.DataFrame(scored_records)
    scores.to_csv(output / "prequential_scores.csv", index=False)
    pd.DataFrame(tuning_records).to_json(output / "candidate_search.json", orient="records", indent=2)
    pd.DataFrame(schema_records).to_json(output / "origin_feature_contracts.json", orient="records", indent=2)
    pd.concat(prediction_records, ignore_index=True).to_parquet(output / "prequential_predictions.parquet", index=False)
    selected_table = pd.DataFrame([{"origin": origin, "family": family, **selection}
        for origin, families in selected_by_origin.items() for family, selection in families.items()])
    selected_table.to_json(output / "selected_configurations.json", orient="records", indent=2)

    # Family decision is fixed from six pre-Test, prequential outer windows.
    summary_rows = []
    for family, block in scores.groupby("family"):
        per_origin_best = scores.groupby("scored_origin").mae.min()
        wins = int(block.set_index("scored_origin").mae.le(per_origin_best).sum())
        summary_rows.append({"family": family, "scored_origins": int(block.scored_origin.nunique()),
            "mean_origin_mae": float(block.mae.mean()), "sd_origin_mae": float(block.mae.std(ddof=0)),
            "worst_origin_mae": float(block.mae.max()), "pooled_mae": float(np.average(block.mae, weights=block.n)),
            "mean_wape_pct": float(block.wape_pct.mean()), "mean_bias": float(block.bias.mean()),
            "best_origin_wins": wins})
    summary = pd.DataFrame(summary_rows).sort_values(["mean_origin_mae", "sd_origin_mae", "family"])
    summary.to_csv(output / "family_stability_summary.csv", index=False)
    champion_family = str(summary.iloc[0].family)

    # Rebuild final feature transforms through the last fully observed
    # pre-Test week, then refit the outer-selected family with its latest
    # prequentially selected configuration. The official Test is only scored.
    final_frame, final_features, final_fit, _, final_transforms = prepare_origin(
        panel, metadata, inventory, "final_refit", FINAL_TRAIN_END, FINAL_TEST_START, output / "final_refit")
    final_fit = final_frame.WeekStart.le(pd.Timestamp(FINAL_TRAIN_END)) & final_frame.eligible & final_frame[TARGET].notna()
    final_valid_cfg = selected_by_origin[ORIGINS[-2][0]][champion_family]
    final_model = fit_candidate(champion_family, final_valid_cfg["params"], final_frame, final_features,
                                final_fit, final_frame.WeekStart.gt(pd.Timestamp(FINAL_TRAIN_END)),
                                validation=False, epochs=final_valid_cfg["best_epoch"], seed=SEED)
    test_mask = final_frame.WeekStart.between(pd.Timestamp(FINAL_TEST_START), pd.Timestamp(FINAL_TEST_END)) & \
                final_frame.eligible & final_frame[TARGET].notna()
    test_prediction = np.maximum(0, final_model.predict(final_frame.loc[test_mask, final_features]))
    test_metrics = score(final_frame.loc[test_mask, TARGET], test_prediction)
    test_out = final_frame.loc[test_mask, KEYS + [TARGET, "label_status"]].copy()
    test_out["prediction"] = test_prediction
    test_out.to_csv(output / "final_test_predictions.csv", index=False)
    joblib.dump({"model": final_model, "family": champion_family, "features": final_features,
        "transforms": final_transforms, "fit_through": FINAL_TRAIN_END,
        "selected_config": final_valid_cfg, "selection_metric": "mean prequential origin MAE",
        "training_augmentation": SALES_SCALE_POLICY,
        "test_used_for_selection": False, "feature_contract": "fold-refit full RECOVERED-style features; fixed causal rolling13 history repair"},
        output / "final_model.joblib")

    # Paired weekly bootstrap on all prequential score windows; weeks are the
    # resampling unit to preserve dependence among SKU rows in each week.
    predictions = pd.concat(prediction_records, ignore_index=True)
    wide = predictions.pivot(index=["origin", *KEYS, TARGET], columns="model", values="prediction").reset_index()
    week_delta = []
    rng = np.random.default_rng(SEED)
    model_names = [name for name in ["MA4", "RF", "HGB", "TabM"] if name in wide]
    for left in model_names:
        errors = wide[["origin", "WeekStart", TARGET]].copy()
        errors["candidate_error"] = abs(wide[left] - wide[TARGET])
        for right in model_names:
            if left == right:
                continue
            errors["delta"] = errors.candidate_error - abs(wide[right] - wide[TARGET])
            per_week = errors.groupby(["origin", "WeekStart"]).delta.agg(["sum", "count"]).reset_index()
            # Bootstrap weeks within each window, vectorized over 5,000 draws.
            numerators = np.zeros(5000, dtype=float)
            denominators = np.zeros(5000, dtype=float)
            for _, fold in per_week.groupby("origin", sort=False):
                values = fold["sum"].to_numpy()
                counts = fold["count"].to_numpy()
                ix = rng.integers(0, len(fold), size=(5000, len(fold)))
                numerators += values[ix].sum(axis=1)
                denominators += counts[ix].sum(axis=1)
            bootstrap = numerators / denominators
            week_delta.append({"candidate": left, "reference": right,
                "pooled_mae_delta": float(errors.delta.mean()),
                "ci95_low": float(np.quantile(bootstrap, .025)), "ci95_high": float(np.quantile(bootstrap, .975)),
                "negative_favors_candidate": True})
    pd.DataFrame(week_delta).to_csv(output / "paired_week_bootstrap.csv", index=False)

    summary_doc = ["# Time-stable model selection on the main RECOVERED pipeline", "",
        f"Run: `{run_id}`. Model selection uses six pre-Test rolling origins. The final test window is scored only after the family and configuration protocol are locked.", "",
        "## Outer prequential results", "",
        "| Family | Origins | Mean origin MAE | SD across origins | Worst origin MAE | Pooled MAE | Mean WAPE % | Mean bias | Wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        summary_doc.append(f"| {row.family} | {row.scored_origins} | {row.mean_origin_mae:.4f} | {row.sd_origin_mae:.4f} | {row.worst_origin_mae:.4f} | {row.pooled_mae:.4f} | {row.mean_wape_pct:.2f} | {row.mean_bias:+.4f} | {row.best_origin_wins} |")
    summary_doc += ["", f"Family selected by the predeclared primary criterion, lowest mean outer-origin MAE: **{champion_family}**.",
        f"Final historical Test score ({FINAL_TEST_START}–{FINAL_TEST_END}), selected family/configuration fixed before scoring: MAE {test_metrics['mae']:.4f}, RMSE {test_metrics['rmse']:.4f}, WAPE {test_metrics['wape_pct']:.2f}%, bias {test_metrics['bias']:+.4f}, n={test_metrics['n']:,}.", "",
        "## Protocol and limitations", "",
        "- Every fold rebuilds the baseline history cluster, catalog encoder, gap cluster and inventory/peer features from the same source snapshot. Learned transforms fit only on the fold's training rows.",
        "- RF, HGB and TabM receive the same fold-specific full RECOVERED-style feature columns and the same known-label eligible rows. Each has four candidate configurations. MA4 remains a fixed comparator in the original pipeline, not a tuned learned family in this experiment.",
        "- The final pre-Test validation window is five weeks, shorter than the six 13-week windows; it only scores the final outer period with settings selected earlier. The six outer scored origins are the primary stability evidence.",
        "- History repair is fixed to causal rolling13 and used only to make lag features. Unknown labels remain NULL and are never added to supervised fitting or scoring.",
        "- The source snapshot contains only 130 weekly dates and current verified labels; results establish performance for this observed-label cohort, not latent demand during unknown weeks.",
        "- The historical test has been viewed in prior analyses. Treat its result as retrospective evidence, not a new blind confirmation.", "",
        "## Files", "", "- `prequential_scores.csv`: fold-level scored model results.", "- `candidate_search.json`: every candidate and tuning score.",
        "- `origin_feature_contracts.json`: fold size and exact feature list.", "- `selected_configurations.json`: locked family configurations by origin.",
        "- `prequential_predictions.parquet`: paired predictions for each scored SKU-week.", "- `paired_week_bootstrap.csv`: uncertainty on paired model differences.",
        "- `final_model.joblib` and `final_test_predictions.csv`: selected historical refit and its retrospective test predictions.", ""]
    (output / "REPORT.md").write_text("\n".join(summary_doc), encoding="utf-8")

    manifest = {"run_id": run_id, "status": "completed", "baseline_run": str(base),
        "feature_sources": {"ground_truth": sha256(base / "splits/ground_truth.csv"),
            "inventory_features": sha256(inventory_path)}, "selection": "lowest mean MAE across six prequential origins; tie-break SD then model name",
        "outer_origins": [{"name": n, "train_end": tr, "validation_end": va} for n, tr, va in ORIGINS[1:]],
        "candidate_counts": {k: len(v) for k, v in grid.items()}, "selected_family": champion_family,
        "final_test_metrics_retrospective": test_metrics, "elapsed_seconds": time.perf_counter() - started,
        "test_used_for_selection": False, "test_used_before_this_run_elsewhere": True,
        "prequential_predictions_saved": True, "paired_week_bootstrap_saved": True,
        "prequential_scored_origins": int(scores.scored_origin.nunique()),
        "feature_count": int(schema_records[-1]["feature_count"]),
        "seed": SEED, "threads": THREADS, "training_augmentation": SALES_SCALE_POLICY}
    manifest["output_hashes"]={str(path.relative_to(output)):sha256(path) for path in output.rglob("*")
        if path.is_file() and path.name!="manifest.json"}
    json_write(output / "manifest.json", manifest)
    (output_base / "latest.json").write_text(
        json.dumps({"run_id": run_id, "run_dir": str(output.resolve())}, indent=2), encoding="utf-8")
    print(f"\nCompleted: {output}\nSelected family: {champion_family}\n", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("Test (retrospective):", test_metrics, flush=True)


if __name__ == "__main__":
    main()

