"""Four-model sensitivity to assigning 1,136 screened no-sale SKU-weeks to zero.

Strict ground truth is never modified. All generated labels and scores are
scenario-only and explicitly marked unverified.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.workflow.experiments import GapCluster
from src.workflow.features import KEYS, TARGET
from src.workflow.four_models import case_comparison, add_tabm
from src.workflow.io import csv_write, json_write, sha256
from src.workflow.modeling import estimator, metrics
from src.workflow.recovery import repair_history
from src.workflow.research_features import CatalogEncoder, build_context, catalog, inventory_ledger

BASELINE = ROOT / "artifacts/end_to_end/20261214T193839853759Z"
RESEARCH = ROOT / "artifacts/missing_weeks/20261214T194633599912Z"
STRICT_FOUR = ROOT / "artifacts/four_models/20261214T200105032439Z"
CANDIDATES = ROOT / "artifacts/zero_week_review/current/cross_table/priority_zero_review_candidates.csv"
OUT_BASE = ROOT / "artifacts/zero_week_model_sensitivity"
STATUS = "ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED"


def main():
    manifest0 = json.loads((STRICT_FOUR / "manifest.json").read_text(encoding="utf-8"))
    config = manifest0["config"]
    research_manifest = json.loads((RESEARCH / "manifest.json").read_text(encoding="utf-8"))
    config.update({k: research_manifest["config"][k] for k in (
        "prefix_warmup_weeks", "prefix_block_weeks", "recovery_hgb")})
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = OUT_BASE / run_id
    output.mkdir(parents=True, exist_ok=False)

    strict = pd.read_csv(BASELINE / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    scenario = strict.copy()
    candidates = pd.read_csv(CANDIDATES, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    candidate_keys = candidates[KEYS].drop_duplicates()
    if len(candidate_keys) != 1136 or candidates.duplicated(KEYS).any():
        raise ValueError(f"Expected exactly 1,136 unique candidates, got {len(candidate_keys)}")
    check = scenario[KEYS + [TARGET]].merge(candidate_keys.assign(candidate=True), on=KEYS, how="right", validate="one_to_one")
    if len(check) != 1136 or check[TARGET].notna().any():
        raise ValueError("Candidate list includes non-null labels or keys absent from strict Gold")
    index = pd.MultiIndex.from_frame(scenario[KEYS])
    cand_idx = pd.MultiIndex.from_frame(candidate_keys[KEYS])
    mask = index.isin(cand_idx)
    scenario.loc[mask, TARGET] = 0.0
    scenario.loc[mask, "label_status"] = STATUS
    scenario["scenario_label_status"] = np.where(mask, STATUS, scenario.label_status)
    csv_write(scenario.loc[mask, KEYS + [TARGET, "label_status", "scenario_label_status"]], output / "assumed_zero_labels_NOT_VERIFIED.csv")

    snapshot = BASELINE / "source_snapshot"
    # Use the audited weekly inventory features from the same lineage to avoid a
    # second, potentially divergent event reconstruction.
    inventory = pd.read_csv(RESEARCH / "inventory_weekly_features.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    metadata = catalog(snapshot)
    frame = build_context(scenario[KEYS + [TARGET, "label_status"]], config, metadata, inventory)
    transforms = joblib.load(RESEARCH / "main/HGB_RECOVERED.joblib")["transforms"]
    frame = transforms["baseline_enricher"].transform(frame)
    encoder = transforms["catalog_encoder"]
    frame = encoder.transform(frame)
    (output / "recovery").mkdir()
    frame, _scenario_recovery = repair_history(frame, transforms["recovery_method"], config, output / "recovery")
    frame = transforms["gap_cluster"].transform(frame)
    features = json.loads((RESEARCH / "feature_sets.json").read_text(encoding="utf-8"))["RECOVERED"]
    if len(features) != 190 or len(set(features)) != len(features):
        raise ValueError(f"Unexpected shared feature schema: {len(features)} columns")

    # Persist a fully separate scenario feature grid for reproducibility.
    frame["scenario_label_status"] = np.where(frame[KEYS].apply(tuple, axis=1).isin(set(map(tuple, candidate_keys[KEYS].to_numpy()))), STATUS, frame.label_status)
    frame.to_parquet(output / "scenario_features.parquet", index=False)

    # All four models use the exact same feature matrix, row eligibility and split.
    predictions = frame[KEYS + [TARGET, "label_status", "scenario_label_status", "split", "eligible", "MA4"]].copy()
    fam_results = []
    search_rows = []
    for family, candidates_cfg in (("RF", config["rf_candidates"]), ("HGB", config["hgb_candidates"])):
        fit = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
        valid = frame.split.eq("validation") & frame.eligible & frame[TARGET].notna()
        records, val_predictions = [], []
        for i, params in enumerate(candidates_cfg):
            model = estimator(family, params, config)
            model.fit(frame.loc[fit, features], frame.loc[fit, TARGET])
            pred = np.maximum(0, model.predict(frame.loc[valid, features]))
            score = metrics(frame.loc[valid, TARGET], pred)
            records.append({"family": family, "candidate": i, "params": params, **score})
            val_predictions.append(pred)
        chosen = min(records, key=lambda x: (x["mae"], x["candidate"]))
        selection = {"candidate": chosen["candidate"], "params": chosen["params"], "validation_mae": chosen["mae"], "test_used_for_selection": False}
        json_write(output / f"locked_{family.lower()}.json", selection)
        predictions[family] = np.nan
        predictions.loc[valid, family] = val_predictions[chosen["candidate"]]
        refit = frame.split.isin(["train", "validation"]) & frame.eligible & frame[TARGET].notna()
        infer = frame.split.eq("test") & frame.eligible
        model = estimator(family, chosen["params"], config)
        model.fit(frame.loc[refit, features], frame.loc[refit, TARGET])
        predictions.loc[infer, family] = np.maximum(0, model.predict(frame.loc[infer, features]))
        joblib.dump({"model": model, "features": features, "config": config, "scenario": STATUS}, output / f"{family}.joblib")
        fam_results.extend(records)

    tabm_pred, tabm_model, chosen = add_tabm(frame, features, config, output)
    predictions["TabM"] = tabm_pred
    joblib.dump({"model": tabm_model, "features": features, "config": config, "scenario": STATUS}, output / "TabM.joblib")
    search_rows.extend(fam_results)
    csv_write(pd.DataFrame(search_rows), output / "tree_validation_search.csv")
    csv_write(predictions, output / "predictions_scenario.csv")

    comparison = case_comparison(frame, predictions)
    csv_write(comparison, output / "comparison_scenario_all_labeled.csv")
    winner = comparison.query("split == 'validation' and cohort == 'common_learned'").sort_values(["mae", "model"]).iloc[0].model
    json_write(output / "selection.json", {"preferred_on_validation": winner, "test_used_for_selection": False,
        "scenario": STATUS, "same_feature_matrix": True, "features": len(features)})

    # Compare predictions on strict known labels: this isolates the impact of
    # changing training labels while scoring only observed ground-truth outcomes.
    strict_pred = pd.read_csv(STRICT_FOUR / "RESEARCH_RECOVERED/predictions.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    compare = predictions.merge(strict_pred[KEYS + [TARGET, "MA4", "RF", "HGB", "TabM"]], on=KEYS, suffixes=("_scenario", "_strict"), validate="one_to_one")
    strict_y = compare[f"{TARGET}_strict"]
    assumed = compare.scenario_label_status.eq(STATUS)
    rows = []
    for split in ("validation", "test"):
        base = compare.split.eq(split)
        for cohort, m in (("strict_known_truth", base & strict_y.notna()),
                          ("scenario_all_labeled_assumption_dependent", base & compare[f"{TARGET}_scenario"].notna())):
            for family in ("MA4", "RF", "HGB", "TabM"):
                y = strict_y if cohort == "strict_known_truth" else compare[f"{TARGET}_scenario"]
                valid = m & compare[family].notna()
                rows.append({"split": split, "cohort": cohort, "model": family,
                    "scenario_assumed_zero_rows": int((valid & assumed).sum()),
                    "score_target": "strict original labels" if cohort == "strict_known_truth" else "scenario labels including assumed zeros",
                    **metrics(y[valid], compare.loc[valid, family])})
                if cohort == "strict_known_truth":
                    valid_strict = m & compare[f"{family}_strict"].notna()
                    rows.append({"split": split, "cohort": cohort, "model": f"{family}_strict_reference",
                        "scenario_assumed_zero_rows": 0, "score_target": "strict original labels",
                        **metrics(strict_y[valid_strict], compare.loc[valid_strict, f"{family}_strict"])})
    sensitivity = pd.DataFrame(rows)
    csv_write(sensitivity, output / "strict_vs_assumed_zero_metrics.csv")

    strict_lookup = frame[KEYS].merge(strict[KEYS + [TARGET]], on=KEYS, how="left", validate="one_to_one")
    original_known = strict_lookup[TARGET].notna()
    manifest = {"run_id": run_id, "status": "completed", "scenario": STATUS,
        "strict_gold_modified": False, "candidate_count": 1136, "candidate_skus": int(candidate_keys.SKU_ID.nunique()),
        "split_boundaries": {"train_end": config["train_end"], "validation_end": config["validation_end"]},
        "shared_features": features, "feature_count": len(features),
        "baseline_run": str(BASELINE.resolve()), "strict_four_model_run": str(STRICT_FOUR.resolve()),
        "research_feature_lineage": str(RESEARCH.resolve()), "validation_selected_winner": winner,
        "model_hyperparameter_selection": "Validation MAE only; Test not used for tuning or winner selection",
        "test_interpretation": "Strict-known cohort estimates label-training sensitivity; scenario-all cohort is assumption-dependent and is not verified accuracy.",
        "input_hashes": {str(p.resolve()): sha256(p) for p in (CANDIDATES, BASELINE / "splits/ground_truth.csv", STRICT_FOUR / "RESEARCH_RECOVERED/predictions.csv", RESEARCH / "inventory_weekly_features.csv")},
        "counts_by_split": {s: {"assumed_zero": int((frame.split.eq(s) & frame.scenario_label_status.eq(STATUS)).sum()),
            "strict_known": int((frame.split.eq(s) & original_known).sum()),
            "scenario_labeled_eligible": int((frame.split.eq(s) & frame.eligible & frame[TARGET].notna()).sum())} for s in ("train", "validation", "test")}}
    json_write(output / "manifest.json", manifest)
    json_write(OUT_BASE / "latest.json", {"run_id": run_id, "run_dir": str(output.resolve())})
    print("RESULTS", output)
    print("VALIDATION WINNER", winner)
    print(sensitivity.query("split == 'test' and cohort == 'strict_known_truth'")[["model", "n", "mae", "wape_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
