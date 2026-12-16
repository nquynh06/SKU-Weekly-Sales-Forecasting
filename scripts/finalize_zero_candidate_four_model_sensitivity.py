"""Finalize metrics/manifest from a completed zero-sensitivity model run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.workflow.io import sha256
OUT_BASE = ROOT / "artifacts/zero_week_model_sensitivity"
RUN = Path(json.loads((OUT_BASE / "latest.json").read_text(encoding="utf-8"))["run_dir"])
STRICT_FOUR = ROOT / "artifacts/four_models/20261214T200105032439Z"
BASELINE = ROOT / "artifacts/end_to_end/20261214T193839853759Z"
STATUS = "ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED"


def score(y, prediction):
    from src.workflow.modeling import metrics
    return metrics(y, prediction)


def main():
    scenario = pd.read_csv(RUN / "predictions_scenario.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    strict_pred = pd.read_csv(STRICT_FOUR / "RESEARCH_RECOVERED/predictions.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    strict_truth = pd.read_csv(BASELINE / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    strict_four_manifest = json.loads((STRICT_FOUR / "manifest.json").read_text(encoding="utf-8"))
    expected_truth_hash = next((digest for path, digest in strict_four_manifest["input_hashes"].items()
                                if Path(path).as_posix().endswith("splits/ground_truth.csv")), None)
    if expected_truth_hash is None or sha256(BASELINE / "splits/ground_truth.csv") != expected_truth_hash:
        raise AssertionError("Strict Gold source hash differs from the recorded four-model lineage")
    candidate_rows = pd.read_csv(RUN / "assumed_zero_labels_NOT_VERIFIED.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    if len(candidate_rows) != 1136 or candidate_rows.duplicated(["SKU_ID", "WeekStart"]).any():
        raise AssertionError("Scenario does not contain exactly 1,136 unique candidate keys")
    if not candidate_rows.WeeklyQuantity.eq(0).all() or not candidate_rows.label_status.eq(STATUS).all():
        raise AssertionError("Assumed-zero labels/status are not correctly flagged")
    strict_candidate_check = candidate_rows[["SKU_ID", "WeekStart"]].merge(
        strict_truth[["SKU_ID", "WeekStart", "WeeklyQuantity"]], on=["SKU_ID", "WeekStart"], how="left", validate="one_to_one")
    if len(strict_candidate_check) != 1136 or strict_candidate_check.WeeklyQuantity.notna().any():
        raise AssertionError("At least one candidate was already labeled in strict Gold")
    prediction_scope = scenario.eligible.astype(str).str.lower().eq("true") & (
        (scenario.split.eq("validation") & scenario.WeeklyQuantity.notna()) | scenario.split.eq("test"))
    missing_model_predictions = scenario.loc[prediction_scope, ["RF", "HGB", "TabM"]].isna().sum().to_dict()
    if scenario.duplicated(["SKU_ID", "WeekStart"]).any() or any(missing_model_predictions.values()):
        raise AssertionError(f"Prediction grid has duplicate keys or eligible validation/test rows without model predictions: {missing_model_predictions}")
    model_features = [joblib.load(RUN / f"{family}.joblib")["features"] for family in ("RF", "HGB", "TabM")]
    if not (model_features[0] == model_features[1] == model_features[2]) or len(model_features[0]) != 190:
        raise AssertionError("Four-model scenario did not preserve the common 190-feature schema")
    compare = scenario.merge(strict_pred[["SKU_ID", "WeekStart", "WeeklyQuantity", "MA4", "RF", "HGB", "TabM"]],
                             on=["SKU_ID", "WeekStart"], suffixes=("_scenario", "_strict"), validate="one_to_one")
    strict_y = compare["WeeklyQuantity_strict"]
    assumed = compare.scenario_label_status.eq(STATUS)
    rows = []
    for split in ("validation", "test"):
        base = compare.split.eq(split)
        learned = ["RF", "HGB", "TabM"]
        paired_known = base & strict_y.notna() & compare[[f"{m}_strict" for m in learned] + [f"{m}_scenario" for m in learned]].notna().all(axis=1)
        scenario_all = base & compare.WeeklyQuantity_scenario.notna() & compare[[f"{m}_scenario" for m in learned]].notna().all(axis=1)
        for cohort, mask, y_col, label in (
            ("strict_known_common_learned", paired_known, "WeeklyQuantity_strict", "strict original labels; common strict+scenario learned predictions"),
            ("scenario_all_labeled_common_learned", scenario_all, "WeeklyQuantity_scenario", "scenario targets incl assumed zeros; common learned predictions")):
            for family in learned:
                valid = mask
                rows.append({"split": split, "cohort": cohort, "model": family,
                    "scenario_assumed_zero_rows": int((valid & assumed).sum()), "score_target": label,
                    **score(compare.loc[valid, y_col], compare.loc[valid, f"{family}_scenario"])})
                if cohort == "strict_known_common_learned":
                    rows.append({"split": split, "cohort": cohort, "model": f"{family}_strict_reference",
                        "scenario_assumed_zero_rows": 0, "score_target": label,
                        **score(compare.loc[valid, y_col], compare.loc[valid, f"{family}_strict"])})
        paired_ma4 = base & strict_y.notna() & compare.MA4_scenario.notna() & compare.MA4_strict.notna()
        scenario_four = base & compare.WeeklyQuantity_scenario.notna() & compare[["MA4_scenario", *[f"{m}_scenario" for m in learned]]].notna().all(axis=1)
        for cohort, mask, y_col, label in (
            ("strict_known_common_with_ma4", paired_ma4, "WeeklyQuantity_strict", "strict original labels; common strict+scenario MA4 predictions"),
            ("scenario_all_labeled_common_with_ma4", scenario_four, "WeeklyQuantity_scenario", "scenario targets incl assumed zeros; common MA4+learned predictions")):
            for family in ["MA4", *learned]:
                valid = mask
                rows.append({"split": split, "cohort": cohort, "model": family,
                    "scenario_assumed_zero_rows": int((valid & assumed).sum()), "score_target": label,
                    **score(compare.loc[valid, y_col], compare.loc[valid, f"{family}_scenario"])})
                if cohort == "strict_known_common_with_ma4":
                    rows.append({"split": split, "cohort": cohort, "model": f"{family}_strict_reference",
                        "scenario_assumed_zero_rows": 0, "score_target": label,
                        **score(compare.loc[valid, y_col], compare.loc[valid, f"{family}_strict"])})
    metrics_table = pd.DataFrame(rows)
    metrics_table.to_csv(RUN / "strict_vs_assumed_zero_metrics.csv", index=False)
    candidate_counts = {s: int((scenario.split.eq(s) & scenario.scenario_label_status.eq(STATUS)).sum()) for s in ("train", "validation", "test")}
    val = metrics_table.query("split == 'validation' and cohort == 'strict_known_common_learned' and model in ['RF','HGB','TabM']")
    scenario_val = metrics_table.query("split == 'validation' and cohort == 'scenario_all_labeled_common_learned' and model in ['RF','HGB','TabM']")
    winner_known = val.sort_values(["mae", "model"]).iloc[0].model
    winner_scenario = scenario_val.sort_values(["mae", "model"]).iloc[0].model
    test_scenario_learned = metrics_table.query("split == 'test' and cohort == 'scenario_all_labeled_common_learned'")
    test_assumed_count = int(test_scenario_learned.scenario_assumed_zero_rows.iloc[0])
    summary = ["# Zero-label sensitivity experiment (unverified scenario)", "",
        f"Run: `{RUN.name}`", "", "Strict Gold labels remain untouched. The scenario sets exactly 1,136 cross-table candidates to zero with status `ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED`. This is a sensitivity scenario, not a verification claim.", "",
        f"Candidate split: {candidate_counts['train']} train, {candidate_counts['validation']} validation, {candidate_counts['test']} test. The common eligible model cohorts scored {int(scenario_val.loc[scenario_val.model.eq('TabM'),'scenario_assumed_zero_rows'].iloc[0])} assumed zeros on validation and {test_assumed_count} on test.", "",
        "## Selection and interpretation", "",
        f"- Scenario validation winner (including assumed-zero targets): **{winner_scenario}**.",
        f"- Validation winner scored only on rows with original strict labels: **{winner_known}**.",
        "- Test results on `strict_known_common_learned` use the original non-null Gold outcomes on the exact common rows produced by all learned models in both runs.",
        "- `scenario_all_labeled_common_learned` includes assumed zeros in validation/test scoring; treat these metrics as conditional on the zero assumption.",
        "- RF, HGB and TabM share the same temporal split, 190-feature `RESEARCH_RECOVERED` input contract, train/validation selection procedure and eligible-row policy. MA4 is the fixed rolling-average comparator on those splits.", "",
        "## Test comparison on original known labels", "",
        "| Model | Strict Gold MAE | Assumed-zero-trained MAE | Strict Gold WAPE | Assumed-zero-trained WAPE | n |",
        "|---|---:|---:|---:|---:|---:|"]
    test = metrics_table.query("split == 'test' and cohort == 'strict_known_common_learned'")
    for model in ("RF", "HGB", "TabM", "MA4"):
        source = "strict_known_common_with_ma4" if model == "MA4" else "strict_known_common_learned"
        subset = metrics_table.query("split == 'test' and cohort == @source")
        new = subset.loc[subset.model.eq(model)].iloc[0]
        old = subset.loc[subset.model.eq(f"{model}_strict_reference")].iloc[0]
        summary.append(f"| {model} | {old.mae:.4f} | {new.mae:.4f} | {old.wape_pct:.2f}% | {new.wape_pct:.2f}% | {new.n} |")
    summary += ["", "Full split/cohort metrics are in `strict_vs_assumed_zero_metrics.csv`; candidate labels are in `assumed_zero_labels_NOT_VERIFIED.csv`; scenario features/predictions and fitted models are stored beside this report.", ""]
    scenario_test = metrics_table.query("split == 'test' and cohort == 'scenario_all_labeled_common_learned'").set_index("model")
    summary += ["## Finding", "",
        f"On validation, TabM remains ahead of HGB under both the original-label cohort ({val.loc[val.model.eq('TabM'),'mae'].iloc[0]:.4f} vs {val.loc[val.model.eq('HGB'),'mae'].iloc[0]:.4f}) and the scenario cohort including {int(scenario_val.loc[scenario_val.model.eq('TabM'),'scenario_assumed_zero_rows'].iloc[0])} assumed-zero validation rows ({scenario_val.loc[scenario_val.model.eq('TabM'),'mae'].iloc[0]:.4f} vs {scenario_val.loc[scenario_val.model.eq('HGB'),'mae'].iloc[0]:.4f}). On Test, HGB still leads TabM on strict-known outcomes after retraining ({test.loc[test.model.eq('HGB'),'mae'].iloc[0]:.4f} vs {test.loc[test.model.eq('TabM'),'mae'].iloc[0]:.4f}); including {int(scenario_test.loc['HGB','scenario_assumed_zero_rows'])} assumed-zero Test rows also leaves HGB ahead ({scenario_test.loc['HGB','mae']:.4f} vs {scenario_test.loc['TabM','mae']:.4f}).",
        "Therefore this assumed-zero treatment modestly changes errors but does not remove the TabM-versus-HGB validation/test ranking difference. It does not establish whether any candidate SKU-week was truly zero.", ""]
    (RUN / "RESULTS.md").write_text("\n".join(summary), encoding="utf-8")
    manifest = {"run_id": RUN.name, "status": "completed", "scenario": STATUS, "strict_gold_modified": False,
        "candidate_count": 1136, "candidate_skus": int(scenario.loc[scenario.scenario_label_status.eq(STATUS), "SKU_ID"].nunique()),
        "split_boundaries": {"train_end": "2025-03-24", "validation_end": "2025-08-04"},
        "feature_count": 190, "shared_feature_set": "RESEARCH_RECOVERED", "validation_winner_scenario_labels": winner_scenario,
        "validation_winner_strict_labeled_cohort": winner_known,
        "candidate_counts_by_split": candidate_counts,
        "selection_protocol": "RF/HGB/TabM hyperparameter selection on validation MAE only; Test not used for selection.",
        "test_interpretation": "Known-label cohort is ground-truth scoring; scenario-labeled cohort is assumption-dependent.",
        "outputs": ["assumed_zero_labels_NOT_VERIFIED.csv", "scenario_features.parquet", "predictions_scenario.csv", "strict_vs_assumed_zero_metrics.csv", "RESULTS.md"]}
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (RUN / "verification.json").write_text(json.dumps({"status": "passed", "candidate_rows": len(candidate_rows),
        "candidate_keys_unique": True, "all_candidate_targets_zero_and_flagged": True,
        "candidate_labels_were_null_in_strict_gold": True, "strict_gold_source_unchanged": True,
        "strict_gold_sha256_matches_recorded_lineage": expected_truth_hash,
        "model_feature_schemas_equal": True, "shared_feature_count": len(model_features[0]),
        "prediction_keys_unique": True, "eligible_validation_test_predictions_complete": True,
        "four_model_metrics_on_paired_common_cohorts": True}, indent=2), encoding="utf-8")
    (RUN.parent / "latest.json").write_text(json.dumps({"run_id": RUN.name, "run_dir": str(RUN.resolve())}, indent=2), encoding="utf-8")
    print((RUN / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
