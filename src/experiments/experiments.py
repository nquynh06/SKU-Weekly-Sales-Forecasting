"""Reproducible missing-week experiments, distinct from certified ground truth."""
from __future__ import annotations

import json
import platform
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, f1_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.workflow.features import HISTORY, KEYS, RAW, TARGET
from src.workflow.intermittent import OccurrenceSize, intermittent_forecast
from src.workflow.io import csv_write, json_write, sha256
from src.workflow.modeling import estimator, metrics
from src.enrich.augmentation import augment_sales_training, SALES_SCALE_POLICY
from src.workflow.pipeline import Tee
from src.workflow.recovery import REPAIRED, recovery_benchmark, repair_history
from src.workflow.research_features import CATEGORIES, GAP, INVENTORY, PEER, CatalogEncoder, build_context, catalog, inventory_ledger


class GapCluster:
    inputs = HISTORY + GAP + PEER + INVENTORY

    def fit(self, train, seed=317):
        self.preprocessor = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        x = self.preprocessor.fit_transform(train[self.inputs])
        sample = np.random.default_rng(seed).choice(len(x), min(1500, len(x)), replace=False)
        self.search, models = [], {}
        for k in (2, 3, 4, 5):
            if k >= len(x):
                continue
            model = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=2048).fit(x)
            labels = model.predict(x[sample])
            score = silhouette_score(x[sample], labels) if 1 < len(np.unique(labels)) < len(sample) else -1
            self.search.append({"k": k, "silhouette": score, "fit_split": "train"})
            models[k] = model
        best = max(self.search, key=lambda row: (row["silhouette"], -row["k"]))
        self.cluster = models[best["k"]]
        self.anomaly = IsolationForest(n_estimators=100, contamination=.03, random_state=seed, n_jobs=2).fit(x)
        self.columns = [*[f"gap_cluster_{i}" for i in range(best["k"])], "gap_anomaly_score", "gap_outlier_flag"]
        return self

    def transform(self, frame):
        result = frame.copy()
        x = self.preprocessor.transform(frame[self.inputs])
        labels = self.cluster.predict(x)
        for i in range(self.cluster.n_clusters):
            result[f"gap_cluster_{i}"] = (labels == i).astype(float)
        result["gap_anomaly_score"] = -self.anomaly.score_samples(x)
        result["gap_outlier_flag"] = (self.anomaly.predict(x) == -1).astype(float)
        return result


def paired_effects(frame, predictions, names, reference, output, seed=317):
    mask = frame.split.eq("test") & frame[TARGET].notna() & predictions[names].notna().all(axis=1)
    block = frame.loc[mask, KEYS + [TARGET, "missing_streak"]].copy()
    rows = []
    rng = np.random.default_rng(seed)
    for name in names:
        if name == reference:
            continue
        block["delta"] = abs(predictions.loc[mask, name] - block[TARGET]) - abs(predictions.loc[mask, reference] - block[TARGET])
        weekly = block.groupby("WeekStart").delta.agg(["sum", "count"])
        picks = rng.integers(0, len(weekly), (2000, len(weekly)))
        boot = weekly["sum"].to_numpy()[picks].sum(axis=1) / weekly["count"].to_numpy()[picks].sum(axis=1)
        rows.append({"model": name, "reference": reference, "n": len(block), "delta_mae": block.delta.mean(),
                     "ci95_low": np.quantile(boot, .025), "ci95_high": np.quantile(boot, .975),
                     "interpretation": "negative favors candidate; paired weekly bootstrap; descriptive historical evidence"})
    table = pd.DataFrame(rows)
    csv_write(table, output)
    return table


def comparison_tables(frame, predictions, names, output):
    rows, strata, weekly = [], [], []
    for split in ("validation", "test"):
        labeled = frame.split.eq(split) & frame[TARGET].notna()
        learned = [n for n in names if n != "MA4"]
        masks = {"common_with_ma4": labeled & predictions[names].notna().all(axis=1),
                 "common_learned": labeled & predictions[learned].notna().all(axis=1)}
        for name in names:
            own = labeled & predictions[name].notna()
            for cohort, mask in [("own", own), *masks.items()]:
                if name == "MA4" and cohort == "common_learned":
                    continue
                rows.append({"split": split, "cohort": cohort, "model": name,
                    "labeled_rows": int(labeled.sum()), "prediction_coverage": own.sum() / labeled.sum(),
                    **metrics(frame.loc[mask, TARGET], predictions.loc[mask, name])})
        if split == "test":
            common = masks["common_learned"]
            group = pd.cut(frame.missing_streak, [-1, 0, 3, np.inf], labels=["no_recent_gap", "gap_1_to_3", "gap_4_plus"])
            for key in group.dropna().unique():
                mask = common & group.eq(key)
                for name in learned:
                    strata.append({"gap_group": key, "model": name, **metrics(frame.loc[mask, TARGET], predictions.loc[mask, name])})
            for week in frame.loc[common, "WeekStart"].unique():
                mask = common & frame.WeekStart.eq(week)
                for name in learned:
                    weekly.append({"WeekStart": week, "model": name, **metrics(frame.loc[mask, TARGET], predictions.loc[mask, name])})
    table = pd.DataFrame(rows)
    csv_write(table, output / "comparison.csv")
    csv_write(pd.DataFrame(strata), output / "metrics_by_gap.csv")
    csv_write(pd.DataFrame(weekly), output / "metrics_by_week.csv")
    return table


def train_main(frame, baseline, columns, config, output, transforms):
    output.mkdir(parents=True, exist_ok=True)
    fitting = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
    validation = frame.split.eq("validation") & frame.eligible & frame[TARGET].notna()
    predictions = frame[KEYS + [TARGET, "split", "eligible", "MA4"]].copy()
    old = pd.read_csv(baseline / "models/predictions.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    for family in ("RF", "HGB"):
        name = f"BASE_{family}"
        mapped = frame[KEYS].merge(old[KEYS + [f"{family}_ENRICHED"]], on=KEYS, how="left", validate="one_to_one")
        predictions[name] = mapped[f"{family}_ENRICHED"].to_numpy()
        future = frame.split.eq("future") & frame.eligible
        bundle = joblib.load(baseline / "models" / f"{family}_ENRICHED.joblib")
        predictions.loc[future, name] = np.maximum(0, bundle["model"].predict(frame.loc[future, bundle["features"]]))
    search, locked = [], {}
    for variant in config["variants"]:
        features = columns[variant]
        for family in ("RF", "HGB"):
            name = f"{family}_{variant}"
            candidates = config[f"{family.lower()}_candidates"]
            choices = []
            for i, params in enumerate(candidates):
                start = time.perf_counter()
                model = estimator(family, params, config)
                fit_x, fit_y = augment_sales_training(frame.loc[fitting], features, target=TARGET,
                    seed=config["seed"])
                model.fit(fit_x, fit_y)
                pred = np.maximum(0, model.predict(frame.loc[validation, features]))
                score = metrics(frame.loc[validation, TARGET], pred)
                row = {"model": name, "candidate": i, "params": params, "features": len(features),
                       "augmentation": SALES_SCALE_POLICY["name"],
                       "seconds": time.perf_counter() - start, **score}
                search.append(row)
                choices.append((row["mae"], i, pred))
                json_write(output / "validation_search.json", search)
                print(f"  {name} {i}: Validation MAE={row['mae']:.5f}", flush=True)
            _, i, pred = min(choices, key=lambda item: (item[0], item[1]))
            locked[name] = {"params": candidates[i], "features": features}
            predictions[name] = np.nan
            predictions.loc[validation, name] = pred
    validation_scores = {name: metrics(frame.loc[validation, TARGET], predictions.loc[validation, name])["mae"] for name in locked}
    champion = min(validation_scores, key=lambda name: (validation_scores[name], name))
    baseline_validation = {name: metrics(frame.loc[validation, TARGET], predictions.loc[validation, name])["mae"]
                           for name in ("BASE_RF", "BASE_HGB")}
    all_scores = {**baseline_validation, **validation_scores}
    json_write(output / "locked_selection.json", {"models": locked, "champion": champion,
        "validation_mae": validation_scores, "selection": "validation MAE; original eligible known-label cohort",
        "baseline_validation_mae": baseline_validation,
        "preferred_on_validation": min(all_scores, key=lambda name: (all_scores[name], name)),
        "training_augmentation": SALES_SCALE_POLICY,
        "test_used_for_selection": False, "history_estimates_used_as_labels": False})
    refit = frame.split.isin(["train", "validation"]) & frame.eligible & frame[TARGET].notna()
    inference = frame.split.isin(["test", "future"]) & frame.eligible
    for name, spec in locked.items():
        model = estimator(name.split("_")[0], spec["params"], config)
        fit_x, fit_y = augment_sales_training(frame.loc[refit], spec["features"], target=TARGET,
            seed=config["seed"])
        model.fit(fit_x, fit_y)
        predictions.loc[inference, name] = np.maximum(0, model.predict(frame.loc[inference, spec["features"]]))
        bundle = {"model": model, "name": name, "features": spec["features"], "config": config,
                  "transforms": transforms, "fit_through": str(frame.loc[refit, "WeekStart"].max().date()),
                  "input_contract": "prepared research feature frame; requires metadata and dated inventory",
                  "target": "gross_completed_sales_quantity; observed labels only",
                  "training_augmentation": SALES_SCALE_POLICY}
        joblib.dump(bundle, output / f"{name}.joblib")
        loaded = joblib.load(output / f"{name}.joblib")
        np.testing.assert_allclose(predictions.loc[inference, name],
            np.maximum(0, loaded["model"].predict(frame.loc[inference, spec["features"]])), atol=1e-10)
    names = ["MA4", "BASE_RF", "BASE_HGB", *locked]
    comparison = comparison_tables(frame, predictions, names, output)
    effects = paired_effects(frame, predictions, [n for n in names if n != "MA4"], "BASE_HGB", output / "paired_effects.csv", config["seed"])
    csv_write(predictions.loc[~predictions.split.eq("train")], output / "predictions.csv")
    csv_write(predictions.loc[predictions.split.eq("future"), KEYS + [champion, "BASE_HGB"]], output / "next_week_forecast.csv")
    json_write(output / "champion.json", {"name": champion, "path": f"{champion}.joblib", "selected_on": "validation"})
    # Only the validation-selected candidate is repeated; seeds never choose a winner on Test.
    stability = []
    base = joblib.load(baseline / "models/HGB_ENRICHED.joblib")
    spec = locked[champion]
    test = frame.split.eq("test") & frame.eligible & frame[TARGET].notna()
    for seed in config["stability_seeds"]:
        for name, family, features, params in [("BASE_HGB", "HGB", base["features"], base["model"].steps[-1][1].get_params()),
                                               (champion, champion.split("_")[0], spec["features"], spec["params"])]:
            if name == "BASE_HGB":
                # Build the same pipeline, changing only the explicitly recorded seed.
                from sklearn.base import clone
                model = clone(base["model"])
                model.steps[-1][1].set_params(random_state=seed)
            else:
                model = estimator(family, params, {**config, "seed": seed})
            fit_x, fit_y = augment_sales_training(frame.loc[refit], features, target=TARGET, seed=seed)
            model.fit(fit_x, fit_y)
            pred = np.maximum(0, model.predict(frame.loc[test, features]))
            stability.append({"model": name, "seed": seed, "transform_seed": config["seed"],
                              "scope": "supervised estimator seed; transforms frozen", **metrics(frame.loc[test, TARGET], pred)})
    csv_write(pd.DataFrame(stability), output / "seed_stability.csv")
    return champion, comparison, effects


def zero_sensitivity(panel, config, metadata, inventory, output):
    """An explicit after-first-sale complete-feed assumption, never verified labels."""
    output.mkdir(parents=True, exist_ok=True)
    source = panel.copy().sort_values(KEYS).reset_index(drop=True)
    past_positive = source.groupby("SKU_ID")[TARGET].transform(lambda s: s.gt(0).cummax().shift(1, fill_value=False))
    assumed = source[TARGET].isna() & past_positive
    source.loc[assumed, TARGET] = 0.
    source.loc[assumed, "label_status"] = "ASSUMED_ZERO_NOT_VERIFIED"
    csv_write(source, output / "assumption_ground_truth_NOT_VERIFIED.csv")
    frame = build_context(source, config, metadata, inventory)
    fit = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
    val = frame.split.eq("validation") & frame.eligible & frame[TARGET].notna()
    refit = frame.split.isin(["train", "validation"]) & frame.eligible & frame[TARGET].notna()
    test = frame.split.eq("test") & frame.eligible & frame[TARGET].notna()
    features = RAW + HISTORY + GAP + PEER + INVENTORY
    predictions = frame[KEYS + [TARGET, "label_status", "split", "MA4"]].copy()
    choices, search = {}, []
    for family in ("HGB", "RF", "OCCURRENCE_SIZE"):
        candidates = config["rf_candidates"] if family == "RF" else config["hgb_candidates"]
        trial = []
        for i, params in enumerate(candidates):
            model = OccurrenceSize(params, config["seed"]) if family == "OCCURRENCE_SIZE" else estimator(family, params, config)
            model.fit(frame.loc[fit, features], frame.loc[fit, TARGET])
            pred = np.maximum(0, model.predict(frame.loc[val, features]))
            score = metrics(frame.loc[val, TARGET], pred)
            search.append({"model": family, "candidate": i, "params": params, **score})
            trial.append((score["mae"], i, pred))
        _, i, pred = min(trial, key=lambda item: (item[0], item[1]))
        choices[family] = {"params": candidates[i], "features": features}
        predictions[family] = np.nan
        predictions.loc[val, family] = pred
    classical = {}
    for method in ("Croston", "SBA", "TSB"):
        trial = []
        for alpha in config["smoothing_alphas"]:
            values = frame.groupby("SKU_ID", sort=False)[TARGET].transform(
                lambda s: intermittent_forecast(s.to_numpy(dtype=float), method, alpha))
            score = metrics(frame.loc[val, TARGET], values.loc[val])
            trial.append((score["mae"], alpha, values))
            search.append({"model": method, "alpha": alpha, **score})
        _, alpha, values = min(trial, key=lambda item: (item[0], item[1]))
        classical[method] = {"alpha": alpha}
        predictions[method] = values
    # Validation-locked convex hybrid; an adaptation, not a reproduction of IMAPA+CatBoost.
    hybrid = []
    for weight in config["blend_weights"]:
        pred = weight * predictions.loc[val, "HGB"] + (1 - weight) * predictions.loc[val, "TSB"]
        score = metrics(frame.loc[val, TARGET], pred)
        hybrid.append((score["mae"], weight))
    _, weight = min(hybrid)
    json_write(output / "locked_selection.json", {"models": choices, "classical": classical, "hybrid_hgb_weight": weight,
        "scenario": config["scenario"], "assumed_zero_rows": int(assumed.sum()), "verified_zero_rows_added": 0,
        "test_used_for_selection": False, "warning": "All zero-label metrics are conditional on an unverified complete-feed/continued-activity assumption."})
    json_write(output / "validation_search.json", search)
    occurrence_metrics = []
    for family, spec in choices.items():
        model = OccurrenceSize(spec["params"], config["seed"]) if family == "OCCURRENCE_SIZE" else estimator(family, spec["params"], config)
        model.fit(frame.loc[refit, features], frame.loc[refit, TARGET])
        predictions.loc[test, family] = np.maximum(0, model.predict(frame.loc[test, features]))
        joblib.dump({"model": model, "features": features, "scenario": config["scenario"], "verified": False}, output / f"{family}.joblib")
        if family == "OCCURRENCE_SIZE":
            probability, _ = model.predict_components(frame.loc[test, features])
            actual = frame.loc[test, TARGET].gt(0).astype(int)
            occurrence_metrics.append({"model": family, "n": len(actual), "f1_at_0_5": f1_score(actual, probability >= .5),
                                       "brier": brier_score_loss(actual, probability), "labels": "positive vs ASSUMED zero"})
    predictions["HGB_TSB_BLEND"] = weight * predictions.HGB + (1 - weight) * predictions.TSB
    names = ["MA4", *choices, *classical, "HGB_TSB_BLEND"]
    rows = []
    common = test & predictions[names].notna().all(axis=1)
    for name in names:
        for group, mask in [("all_scenario_labels", common), ("original_positive", common & frame.label_status.ne("ASSUMED_ZERO_NOT_VERIFIED")),
                            ("assumed_zero", common & frame.label_status.eq("ASSUMED_ZERO_NOT_VERIFIED"))]:
            rows.append({"model": name, "cohort": group, "verified": False,
                         **metrics(frame.loc[mask, TARGET], predictions.loc[mask, name])})
    table = pd.DataFrame(rows)
    csv_write(table, output / "comparison_ASSUMPTION_ONLY.csv")
    csv_write(pd.DataFrame(occurrence_metrics), output / "occurrence_ASSUMPTION_ONLY.csv")
    csv_write(predictions.loc[~frame.split.eq("train")], output / "predictions_ASSUMPTION_ONLY.csv")
    return table


def experiment_figures(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    comparison = pd.read_csv(output / "main/comparison.csv")
    values = comparison.query("split == 'test' and cohort == 'common_learned'").set_index("model").mae
    plt.figure(figsize=(12, 5)); values.plot.bar(); plt.ylabel("MAE, observed labels only")
    plt.title("Same test SKU-week cohort; baseline and ablations"); plt.tight_layout()
    plt.savefig(figures / "01_forecast_comparison.png", dpi=140); plt.close()
    recovery = pd.read_csv(output / "recovery/summary.csv")
    for pattern in ("points", "blocks", "censored"):
        block = recovery.loc[recovery.split.eq("test") & recovery.pattern.eq(pattern)].set_index("method")
        plt.figure(figsize=(10, 4)); block.mean_mae.plot.bar(yerr=block.sd_mae)
        plt.title(f"Synthetic {pattern}: recovery of originally observed labels"); plt.ylabel("MAE")
        plt.tight_layout(); plt.savefig(figures / f"02_recovery_{pattern}.png", dpi=140); plt.close()
    sensitivity = pd.read_csv(output / "zero_sensitivity/comparison_ASSUMPTION_ONLY.csv")
    plt.figure(figsize=(10, 4))
    sensitivity.loc[sensitivity.cohort.eq("all_scenario_labels")].set_index("model").mae.plot.bar()
    plt.title("ASSUMPTION ONLY: complete feed after first observed sale"); plt.ylabel("Scenario MAE")
    plt.tight_layout(); plt.savefig(figures / "03_zero_assumption.png", dpi=140); plt.close()


def verify_experiments(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Experiment has not completed")
    for name, expected in manifest["output_hashes"].items():
        if sha256(output / name) != expected:
            raise AssertionError(f"Modified experiment output: {name}")
    baseline = Path(manifest["baseline_run"])
    for name, expected in manifest["baseline_label_hashes"].items():
        if sha256(baseline / name) != expected:
            raise AssertionError("Original ground truth/splits changed")
    locked = json.loads((output / "main/locked_selection.json").read_text(encoding="utf-8"))
    if locked["test_used_for_selection"] or locked["history_estimates_used_as_labels"]:
        raise AssertionError("Invalid selection/label contract")
    folds = json.loads((output / "recovery/forward_crossfit_folds.json").read_text(encoding="utf-8"))
    for fold in folds:
        if fold["fit_through"] and not pd.Timestamp(fold["fit_through"]) < pd.Timestamp(fold["start"]):
            raise AssertionError("Non-causal recovery fold")
    source = pd.read_csv(baseline / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    saved = pd.read_parquet(output / "research_features.parquet")
    saved = saved.loc[~saved.split.eq("future")]
    joined = source.merge(saved[KEYS + [TARGET]], on=KEYS, validate="one_to_one", suffixes=("_source", "_experiment"))
    if len(joined) != len(source) or not np.allclose(joined[f"{TARGET}_source"], joined[f"{TARGET}_experiment"], equal_nan=True):
        raise AssertionError("Main experiment changed labels")
    comparison = pd.read_csv(output / "main/comparison.csv")
    main = comparison.query("split == 'test' and cohort == 'common_learned'")
    if main.n.nunique() != 1 or main.n.iloc[0] <= 0:
        raise AssertionError("Different/no evaluation cohorts")
    assumptions = pd.read_csv(output / "zero_sensitivity/assumption_ground_truth_NOT_VERIFIED.csv")
    if not assumptions.loc[assumptions.label_status.eq("ASSUMED_ZERO_NOT_VERIFIED"), TARGET].eq(0).all():
        raise AssertionError("Malformed zero-assumption scenario")
    return {"status": "passed", "hashed_outputs": len(manifest["output_hashes"]),
            "baseline_labels_unchanged": True, "main_labels_unchanged": True,
            "forward_crossfit_causal": True, "test_common_learned_rows": int(main.n.iloc[0]),
            "natural_stockout_ground_truth_available": False}


def write_report(output, manifest, main, effects, recovery, sensitivity):
    def md_table(table):
        # Avoid an optional tabulate dependency for report generation.
        table = table.copy().map(lambda x: f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x))
        return "| " + " | ".join(table.columns) + " |\n|" + "|".join(["---"] * len(table.columns)) + "|\n" + "\n".join("| " + " | ".join(row) + " |" for row in table.to_numpy())
    selected = main.query("split == 'test' and cohort == 'common_learned'")[["model", "n", "mae", "rmse", "wape_pct"]]
    selected = selected.sort_values("mae")
    report = ["# Missing-week experiments", "", f"Run: `{manifest['run_id']}`; baseline: `{Path(manifest['baseline_run']).name}`.", "",
        "## Main experiment: original observed ground truth", "",
        "All original targets and time splits are unchanged. Rows with unknown labels are never scored or used as pseudo-labels. Validation selects hyperparameters and the challenger before Test is scored. Historical Test was previously examined, so this is not a blind prospective holdout.", "",
        md_table(selected), "", "## Paired improvement relative to BASE_HGB", "",
        md_table(effects[["model", "n", "delta_mae", "ci95_low", "ci95_high"]]), "",
        "Negative delta MAE favors the candidate. Confidence intervals resample whole test weeks; they are descriptive, do not account for searching many variants, and do not validate naturally missing labels.", "",
        "## Masked and censored observations", "",
        md_table(recovery.loc[recovery.split.eq("test"), ["pattern", "method", "mean_mae", "sd_mae", "mean_rmse", "total_scored"]]), "",
        "Masks remove originally observed labels at isolated points or four-calendar-week blocks. Three fixed seeds are used. Partial censoring is simulated and supplies a lower bound; it is not an annotation of actual stockouts. Because this snapshot has only positive verified targets, these recovery tests measure positive-label reconstruction only.", "",
        "## Unverified zero sensitivity scenario", "",
        md_table(sensitivity.loc[sensitivity.cohort.eq("all_scenario_labels"), ["model", "n", "mae", "rmse", "wape_pct"]]), "",
        "These zeros assume a complete feed and continued SKU activity after its first observed sale. They are labeled ASSUMED_ZERO_NOT_VERIFIED, live in separate files, and never alter the main ground truth. Scores here must not be ranked against main-experiment scores. Occurrence-size, Croston, SBA, TSB and an HGB/TSB hybrid are tested in this conditional scenario only; supervised occurrence cannot be validated from the original positive-only labels.", "",
        "## Inventory and methodology", "",
        "Inventory is reconstructed from dated opening balances and available-condition inflows/outflows. The initial state before an SKU's first movement is assumed zero. Features use only the previous closed week. End-balance reconciliation is diagnostic, not independent proof of log completeness. The target remains completed sales, not latent unconstrained demand.", "",
        "Research adaptations: [Svetunkov & Sroginis (2025)](https://arxiv.org/html/2504.05894v2), [FreshRetailNet-50K (2025, revised 2026)](https://arxiv.org/html/2505.16319v6), [Kislinskii & Hameed (2026 preprint)](https://arxiv.org/html/2609.14718v1). This implements causal gap features, peer information, a ledger, recovery experiments, occurrence-size and classical/hybrid baselines; it does not claim to reproduce AID model selection or the exact FreshRetailNet neural architecture.", "",
        "Inspect validation_search.json, locked_selection.json, inventory_audit.json, forward_crossfit_folds.json, seed_stability.csv, metrics_by_gap.csv, and manifest.json for full evidence.", ""]
    (output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


def run_experiments(baseline, output_base, overrides, quick=False):
    from src.workflow.verify import verify
    verify(baseline)
    baseline_manifest = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    config = {**baseline_manifest["config"], **overrides}
    if quick:
        config.update(mask_seeds=config["mask_seeds"][:1], stability_seeds=config["stability_seeds"][:1],
                      variants=["GAP", "INVENTORY", "RECOVERED", "RECLUSTERED"])
        config["rf_candidates"] = [{"n_estimators": 20, "max_depth": 8, "min_samples_leaf": 10}]
        config["hgb_candidates"] = [{"max_iter": 30, "max_leaf_nodes": 15}]
        config["recovery_hgb"] = {"max_iter": 30, "max_leaf_nodes": 15}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_base / run_id
    output.mkdir(parents=True, exist_ok=False)
    hashes = {str(p): sha256(p) for p in Path("src").rglob("*.py")}
    label_hashes = {f"splits/{name}.csv": sha256(baseline / f"splits/{name}.csv") for name in ("ground_truth", "train", "validation", "test")}
    manifest = {"run_id": run_id, "status": "running", "mode": "smoke" if quick else "full",
                "baseline_run": str(baseline.resolve()), "baseline_manifest_sha256": sha256(baseline / "manifest.json"),
                "baseline_label_hashes": label_hashes, "config": config, "python": platform.python_version(),
                "command": sys.argv, "code_hashes": hashes, "natural_stockout_ground_truth_available": False}
    json_write(output / "manifest.json", manifest)
    start = time.perf_counter()
    with (output / "run.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                print(f"Experiment: {output}\n[1/6] Verify snapshot and reconstruct inventory", flush=True)
                snapshot = baseline / "source_snapshot"
                inventory_manifest = pd.read_csv(baseline / "reports/source_inventory.csv")
                for row in inventory_manifest.itertuples():
                    if sha256(snapshot / f"{row.table}.csv") != row.sha256:
                        raise AssertionError(f"Changed source snapshot: {row.table}")
                panel = pd.read_csv(baseline / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
                panel = panel.sort_values(KEYS).reset_index(drop=True)
                metadata = catalog(snapshot)
                audit = output / "audit"; audit.mkdir()
                inventory, inventory_status = inventory_ledger(snapshot, panel, audit)
                original = build_context(panel, config, metadata, inventory)
                csv_write(inventory, output / "inventory_weekly_features.csv")
                print(f"  ending balances reconcile: {inventory_status['reconciled_skus']}/{inventory_status['total_skus_reconciled']} SKUs", flush=True)
                json_write(audit / "main_occurrence_status.json", {"verified_zeros": int(panel[TARGET].eq(0).sum()),
                    "status": "SKIPPED_NO_VERIFIED_ZERO_CLASS" if not panel[TARGET].eq(0).any() else "AVAILABLE",
                    "action": "Classical/hurdle zero methods evaluated in a separate assumption scenario"})
                print("[2/6] Point/block masking and synthetic censoring, method locked on Validation", flush=True)
                selected, recovery_model, recovery_summary = recovery_benchmark(original, config, metadata, inventory, output / "recovery")
                print(f"  selected recovery: {selected['method']}", flush=True)
                print("[3/6] Causal gaps, peers, inventory, forward-crossfit repair and clustering", flush=True)
                next_rows = pd.DataFrame({"SKU_ID": sorted(panel.SKU_ID.unique()),
                    "WeekStart": panel.WeekStart.max() + pd.Timedelta(weeks=1), TARGET: np.nan, "label_status": "future_unknown"})
                extended = pd.concat([panel, next_rows], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
                frame = build_context(extended, config, metadata, inventory)
                frame.loc[frame.WeekStart.gt(panel.WeekStart.max()), "split"] = "future"
                old_bundle = joblib.load(baseline / "models/HGB_ENRICHED.joblib")
                frame = old_bundle["enricher"].transform(frame)
                fit = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
                encoder = CatalogEncoder().fit(frame.loc[fit])
                frame = encoder.transform(frame)
                frame, recovery_model = repair_history(frame, selected["method"], config, output / "recovery")
                cluster = GapCluster().fit(frame.loc[fit], config["seed"])
                frame = cluster.transform(frame)
                csv_write(pd.DataFrame(cluster.search), output / "audit/gap_clustering_search.csv")
                base_columns = old_bundle["features"]
                columns = {"GAP": list(dict.fromkeys(base_columns + GAP))}
                columns["PEER"] = columns["GAP"] + PEER + encoder.columns
                columns["INVENTORY"] = columns["PEER"] + INVENTORY
                columns["RECOVERED"] = columns["INVENTORY"] + REPAIRED
                columns["RECLUSTERED"] = columns["RECOVERED"] + cluster.columns
                frame.to_parquet(output / "research_features.parquet", index=False)
                json_write(output / "feature_sets.json", columns)
                print("[4/6] Main observed-label ablations: RF/HGB validation search then locked Test", flush=True)
                transforms = {"baseline_enricher": old_bundle["enricher"], "catalog_encoder": encoder,
                              "gap_cluster": cluster, "recovery": recovery_model, "recovery_method": selected["method"]}
                champion, comparison, effects = train_main(frame, baseline, columns, config, output / "main", transforms)
                print("[5/6] Separate zero-assumption sensitivity: occurrence-size, Croston/SBA/TSB, hybrid", flush=True)
                sensitivity = zero_sensitivity(panel, config, metadata, inventory, output / "zero_sensitivity")
                print("[6/6] Save plots, report, hashes and verification", flush=True)
                experiment_figures(output)
                manifest.update(status="completed", elapsed_seconds=time.perf_counter() - start,
                                selected_recovery=selected["method"], validation_selected_challenger=champion,
                                inventory_audit=inventory_status, original_label_count=int(panel[TARGET].notna().sum()),
                                original_unknown_count=int(panel[TARGET].isna().sum()))
                if hashes != {str(p): sha256(p) for p in Path("src").rglob("*.py")}:
                    raise RuntimeError("Research implementation changed during execution; rerun with stable source")
                write_report(output, manifest, comparison, effects, recovery_summary, sensitivity)
                manifest["output_hashes"] = {str(p.relative_to(output)): sha256(p) for p in output.rglob("*")
                    if p.is_file() and p.name not in ("manifest.json", "run.log")}
                json_write(output / "manifest.json", manifest)
                verification = verify_experiments(output)
                json_write(output / "verification.json", verification)
                json_write(output_base / "latest.json", {"run_id": run_id, "run_dir": str(output.resolve())})
                print(f"Completed {output}; validation-selected challenger: {champion}", flush=True)
                print(comparison.query("split == 'test' and cohort == 'common_learned'")[["model", "n", "mae", "wape_pct"]].to_string(index=False), flush=True)
                return output
            except Exception as exc:
                manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - start)
                json_write(output / "manifest.json", manifest)
                raise
