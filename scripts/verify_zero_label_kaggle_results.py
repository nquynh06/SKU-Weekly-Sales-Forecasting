"""Recheck a trusted zero-label export without loading models or retraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_zero_label_experiment import bootstrap, metrics
from scripts.run_time_stable_model_selection import ORIGINS
from src.process.features import KEYS, TARGET, build_features


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(run, status_file, bundle, baseline, labels_file, inventory_file):
    reports = run / "reports"
    status = json.loads(status_file.read_text())
    manifest = json.loads((reports / "ranking_manifest.json").read_text())
    if not (status["ranking_completed"] and status["exit_code"] == 0
            and not status["time_budget_reached"] and manifest["status"] == "completed"
            and not status["pipeline_promoted"] and not manifest["pipeline_promotion"]):
        raise ValueError("Incomplete run or pipeline promotion detected")
    for name, digest in manifest["report_hashes"].items():
        if sha256(reports / name) != digest:
            raise ValueError(f"Report hash mismatch: {name}")
    with zipfile.ZipFile(bundle) as archive:
        provenance = json.loads(archive.read("bundle-manifest.json"))
        for name, digest in provenance["sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Input bundle hash mismatch: {name}")
        code_hash = hashlib.sha256(archive.read("scripts/run_zero_label_experiment.py")).hexdigest()
        if code_hash != manifest["script_sha256"]:
            raise ValueError("Executed script differs from uploaded script")
        for cloud_path, digest in {**manifest["input_hashes"], **manifest["protected_input_hashes"]}.items():
            name = cloud_path.removeprefix("/kaggle/working/zero-label-project/")
            if provenance["sha256"].get(name) != digest:
                raise ValueError(f"Cloud lineage differs from uploaded input: {name}")
    for name in ("ground_truth", "train", "validation", "test"):
        if sha256(baseline / "splits" / f"{name}.csv") != provenance["sha256"][f"baseline/splits/{name}.csv"]:
            raise ValueError(f"Local strict split changed: {name}")
    if sha256(labels_file) != provenance["sha256"]["run/label_panel.parquet"]:
        raise ValueError("Label panel changed")
    if sha256(inventory_file) != provenance["sha256"]["research/inventory_weekly_features.csv"]:
        raise ValueError("Inventory features changed")
    labels = pd.read_parquet(labels_file)
    truth = pd.read_csv(baseline / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    truth = truth.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(labels[truth.columns], truth)
    if len(truth) != 117260 or labels.zero_rule_tier.eq("A").sum() != 1136 or truth[TARGET].eq(0).any():
        raise ValueError("Unexpected strict/scenario label counts")

    predictions = pd.read_parquet(run / "paired_predictions.parquet")
    key = ["origin", "branch", "model", *KEYS]
    if predictions[key].isna().any().any() or predictions.duplicated(key).any():
        raise ValueError("Missing/duplicate prediction keys")
    if not np.isfinite(predictions.prediction).all() or predictions.prediction.lt(0).any():
        raise ValueError("Invalid predictions")
    joined = predictions.merge(labels[KEYS + [TARGET, "zero_rule_tier"]], on=KEYS, how="left",
                               suffixes=("", "_source"), validate="many_to_one", indicator=True)
    if joined._merge.ne("both").any():
        raise ValueError("Prediction keys absent from truth")
    np.testing.assert_allclose(joined[TARGET], joined[f"{TARGET}_source"], equal_nan=True, rtol=0, atol=0)
    np.testing.assert_allclose(joined.scored_quantity, joined[TARGET].fillna(0), rtol=0, atol=0)
    if (~joined.loc[joined[TARGET].isna(), "zero_rule_tier"].eq("A")).any():
        raise ValueError("Scored an unknown week outside Tier A")
    for (origin, model, cohort), block in predictions.groupby(["origin", "model", "cohort"]):
        strict = block.loc[block.branch.eq("strict")].sort_values(KEYS).reset_index(drop=True)
        scenario = block.loc[block.branch.eq("scenario")].sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(strict[KEYS + [TARGET, "scored_quantity"]], scenario[KEYS + [TARGET, "scored_quantity"]])
    for origin, block in predictions.loc[predictions.cohort.eq("strict_known") & predictions.branch.eq("strict")].groupby("origin"):
        reference = block.loc[block.model.eq("HGB"), KEYS].sort_values(KEYS).reset_index(drop=True)
        for model in ("RF", "TabM"):
            pd.testing.assert_frame_equal(reference, block.loc[block.model.eq(model), KEYS].sort_values(KEYS).reset_index(drop=True))

    scores = pd.read_csv(reports / "origin_scores.csv")
    contracts = {row["origin"]: row for row in json.loads((reports / "feature_contracts.json").read_text())}
    frames = {}
    for origin, contract in contracts.items():
        if len(set(contract["features"])) != contract["feature_count"]:
            raise ValueError(f"Invalid feature contract: {origin}")
        frames[origin] = build_features(truth, contract["train_end"], min(contract["validation_end"], "2025-08-11"))
    for row in scores.itertuples():
        part = predictions.loc[predictions.origin.eq(row.origin) & predictions.branch.eq(row.branch)
                               & predictions.model.eq(row.model)]
        if row.cohort != "scenario_all_labeled_NOT_VERIFIED":
            part = part.loc[part.cohort.eq(row.cohort)]
        result = metrics(part.scored_quantity, part.prediction)
        for name in ("n", "mae", "rmse", "wape_pct", "bias"):
            expected = result[name] if result[name] is not None else np.nan
            np.testing.assert_allclose(getattr(row, name), expected, rtol=1e-10, atol=1e-10, equal_nan=True)
        if row.model != "MA4":
            frame = frames[row.origin]
            past = frame.WeekStart.le(contracts[row.origin]["train_end"]) & frame.eligible
            added = past & labels.zero_rule_tier.eq("A")
            expected_added = int(added.sum()) if row.branch == "scenario" else 0
            if row.train_assumed_zero_rows != expected_added or row.train_rows != int((past & truth[TARGET].notna()).sum()) + expected_added:
                raise ValueError(f"Training cohort mismatch: {row.origin}/{row.branch}/{row.model}")
    scored_origins = [row[0] for row in ORIGINS[1:]]
    primary = scores.loc[scores.cohort.eq("strict_known") & scores.origin.isin(scored_origins)]
    if len(primary) != 36 or not primary.groupby(["branch", "model"]).origin.nunique().eq(6).all():
        raise ValueError("Expected six scored origins for both branches and all three models")
    ranking = primary.groupby(["branch", "model"]).agg(origins=("origin", "nunique"),
        mean_origin_mae=("mae", "mean"), sd_origin_mae=("mae", lambda x: x.std(ddof=0)), worst_origin_mae=("mae", "max"))
    ranking = ranking.reset_index().sort_values(["branch", "mean_origin_mae", "sd_origin_mae", "model"])
    ranking["rank"] = ranking.groupby("branch").cumcount() + 1
    saved = pd.read_csv(reports / "stability_ranking.csv")
    pd.testing.assert_frame_equal(ranking.reset_index(drop=True), saved, check_dtype=False, atol=1e-10, rtol=1e-10)
    selection = json.loads((reports / "selection_before_test.json").read_text())
    if selection["test_used_for_selection"]:
        raise ValueError("Test used for selection")
    pd.testing.assert_frame_equal(pd.DataFrame(selection["ranking"]), saved, check_dtype=False)
    search = pd.DataFrame(json.loads((reports / "candidate_search.json").read_text()))
    if len(search) != 168 or not search.groupby(["origin", "branch", "model"]).candidate.nunique().eq(4).all():
        raise ValueError("Candidate budget changed")
    locked = json.loads((reports / "locked_configurations.json").read_text())
    for (origin, branch, model), block in search.groupby(["origin", "branch", "model"]):
        best = block.sort_values(["mae", "candidate"]).iloc[0]
        choice = locked[branch][origin][model]
        if choice["candidate"] != best.candidate or choice["params"] != best.params:
            raise ValueError(f"Incorrect validation selection: {origin}/{branch}/{model}")
    for origin, contract in contracts.items():
        scored = predictions.loc[predictions.origin.eq(origin)]
        if not (scored.WeekStart.gt(contract["train_end"]) & scored.WeekStart.le(contract["validation_end"])).all():
            raise ValueError(f"Prediction outside origin dates: {origin}")
    boot = pd.read_csv(reports / "paired_week_bootstrap.csv")
    if len(boot) != 27 or boot.duplicated(["origin", "model"]).any():
        raise ValueError("Missing/duplicate bootstrap comparisons")
    wide = predictions.loc[predictions.cohort.eq("strict_known")].pivot(
        index=["origin", "model", *KEYS, TARGET], columns="branch", values="prediction").reset_index()
    for row in boot.itertuples():
        part = wide.loc[wide.model.eq(row.model) & (wide.origin.isin(scored_origins) if row.origin == "six_origin_pooled" else wide.origin.eq(row.origin))]
        for name, value in bootstrap(part).items():
            np.testing.assert_allclose(getattr(row, name), value, atol=1e-10, rtol=1e-10)
        if row.n != len(part):
            raise ValueError("Bootstrap sample count mismatch")
    four = pd.read_csv(reports / "four_model_common_metrics.csv")
    if len(four) != 64 or not four.groupby(["origin", "branch"]).model.nunique().eq(4).all():
        raise ValueError("Incomplete four-model comparison")
    for (origin, branch), block in four.groupby(["origin", "branch"]):
        part = predictions.loc[predictions.origin.eq(origin) & predictions.branch.eq(branch) & predictions[TARGET].notna()]
        common = part.pivot(index=[*KEYS, TARGET], columns="model", values="prediction").dropna()
        for row in block.itertuples():
            for name, value in metrics(common.index.get_level_values(TARGET), common[row.model]).items():
                np.testing.assert_allclose(getattr(row, name), value, atol=1e-10, rtol=1e-10)
    return {"status": "passed", "prediction_rows": len(predictions), "report_hashes_checked": len(manifest["report_hashes"]),
            "six_scored_origins": 6, "candidate_trials_checked": len(search), "paired_metrics_recomputed": True,
            "paired_bootstrap_recomputed": True, "four_model_common_metrics_recomputed": True,
            "strict_labels_and_splits_unchanged": True, "pipeline_promoted": False,
            "export_sha256": sha256(run.parent / "zero-label-results.zip"),
            "limitations": ["Resumed local checkpoint/candidate cache; not a wholly fresh hosted fit.",
                "Hosted Python 3.13 versus local Python 3.11; CPU libraries pinned, not bit-identical environments.",
                "One model seed, retrospective Test, assumed zeros not independently certified."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run, args.status, args.bundle, args.baseline, args.labels, args.inventory)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()