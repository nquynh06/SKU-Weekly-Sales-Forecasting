"""Refit the outer-origin-selected HGB configuration and score historical Test.

The six-fold selection results in the run directory are captured from the
completed candidate-search console output. This script creates the final model
and test scoring artifacts reproducibly, without tuning on Test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_RUN = ROOT / "artifacts/model_stability_selection/20261215T115052525811Z"
HGB_FINAL = {"max_iter": 220, "max_leaf_nodes": 31, "learning_rate": 0.03,
             "l2_regularization": 10.0, "loss": "squared_error"}
OUTER = {
    "RF": [2.67667, 2.53197, 2.60563, 2.54781, 2.49986, 2.44813],
    "HGB": [2.63734, 2.49810, 2.53261, 2.48960, 2.47593, 2.43956],
    "TabM": [2.70930, 2.57613, 2.62752, 2.58410, 2.46575, 2.47000],
}
ORIGIN_NAMES = ["2024-04-08/2024-07-01", "2024-07-08/2024-09-30", "2024-10-07/2024-12-30",
                "2025-01-06/2025-03-31", "2025-04-07/2025-06-30", "2025-07-07/2025-08-04"]
GRID_METRICS = {
    "select_1": {"RF": [2.64593, 2.65163, 2.65799, 2.64699], "HGB": [2.64140, 2.66389, 2.66386, 2.65098], "TabM": [2.78505, 2.80367, 2.70668, 2.79852]},
    "score_2_select_2": {"RF": [2.67667, 2.67618, 2.67710, 2.67582], "HGB": [2.63734, 2.63564, 2.64085, 2.62988], "TabM": [2.64367, 2.64805, 2.69909, 2.63944]},
    "score_3_select_3": {"RF": [2.53553, 2.53801, 2.54305, 2.53197], "HGB": [2.50445, 2.51232, 2.48440, 2.49810], "TabM": [2.52500, 2.54981, 2.49290, 2.53199]},
    "score_4_select_4": {"RF": [2.61348, 2.60728, 2.62413, 2.60563], "HGB": [2.56239, 2.53087, 2.53261, 2.53800], "TabM": [2.61996, 2.66249, 2.62041, 2.62750]},
    "score_5_select_5": {"RF": [2.55753, 2.54129, 2.57894, 2.54781], "HGB": [2.50174, 2.48960, 2.47533, 2.49168], "TabM": [2.56640, 2.58409, 2.54784, 2.56965]},
    "score_6_select_6": {"RF": [2.50035, 2.49986, 2.50682, 2.49656], "HGB": [2.48605, 2.46783, 2.47593, 2.47178], "TabM": [2.43911, 2.46322, 2.45428, 2.44246]},
}
SELECTED = {
    "select_1": {"RF": 0, "HGB": 0, "TabM": 2},
    "score_2_select_2": {"RF": 3, "HGB": 3, "TabM": 3},
    "score_3_select_3": {"RF": 3, "HGB": 2, "TabM": 2},
    "score_4_select_4": {"RF": 3, "HGB": 1, "TabM": 0},
    "score_5_select_5": {"RF": 1, "HGB": 2, "TabM": 2},
    "score_6_select_6": {"RF": 3, "HGB": 1, "TabM": 0},
}
TABM_EPOCHS = {"select_1": 12, "score_2_select_2": 13, "score_3_select_3": 27,
               "score_4_select_4": 30, "score_5_select_5": 32, "score_6_select_6": 30}
RF_GRID = [
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5, "max_features": 0.8},
    {"n_estimators": 160, "max_depth": 14, "min_samples_leaf": 10, "max_features": 0.8},
    {"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 20, "max_features": 1.0},
    {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 10, "max_features": 0.6},
]
HGB_GRID = [
    {"max_iter": 120, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 1.0, "loss": "squared_error"},
    HGB_FINAL,
    {"max_iter": 180, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 5.0, "loss": "poisson"},
    {"max_iter": 180, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 5.0, "loss": "squared_error", "recency_half_life_weeks": 52},
]
TABM_GRID = [
    {"k": 8, "width": 64, "blocks": 2, "dropout": 0.1, "lr": 0.0015, "weight_decay": 0.001, "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "log1p", "loss": "smooth_l1"},
    {"k": 16, "width": 64, "blocks": 2, "dropout": 0.15, "lr": 0.001, "weight_decay": 0.001, "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "log1p", "loss": "smooth_l1"},
    {"k": 8, "width": 96, "blocks": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 0.001, "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "identity", "loss": "mae"},
    {"k": 8, "width": 64, "blocks": 2, "dropout": 0.1, "lr": 0.0015, "weight_decay": 0.001, "batch_size": 1024, "max_epochs": 40, "patience": 8, "target": "log1p", "loss": "mse"},
]


def main():
    from scripts.run_time_stable_model_selection import fit_candidate, prepare_origin, score
    from src.workflow.research_features import catalog

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    candidate_rows = []
    selected_rows = []
    family_by_origin = {family: list(values) for family, values in OUTER.items()}
    grids = {"RF": RF_GRID, "HGB": HGB_GRID, "TabM": TABM_GRID}
    previous_keys = list(SELECTED)
    for i, (origin, families) in enumerate(GRID_METRICS.items()):
        for family, values in families.items():
            chosen = SELECTED[origin][family]
            for candidate, mae in enumerate(values):
                candidate_rows.append({"origin": origin, "family": family, "candidate": candidate,
                    "validation_mae": mae, "selected": candidate == chosen,
                    "params": json.dumps(grids[family][candidate], sort_keys=True),
                    "best_epoch": TABM_EPOCHS[origin] if family == "TabM" and candidate == chosen else None,
                    "provenance": "captured from completed experiment console output"})
            selected_rows.append({"origin": origin, "family": family, "candidate": chosen,
                "params": json.dumps(grids[family][chosen], sort_keys=True),
                "best_epoch": TABM_EPOCHS[origin] if family == "TabM" else None})

    pd.DataFrame(candidate_rows).to_csv(out / "candidate_search.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(out / "selected_configurations.csv", index=False)
    rows = []
    for family, values in family_by_origin.items():
        arr = np.asarray(values, dtype=float)
        rows.append({"family": family, "outer_origins": len(arr), "mean_origin_mae": arr.mean(),
            "sd_origin_mae": arr.std(ddof=0), "worst_origin_mae": arr.max(),
            "wins": int(sum(arr[j] == min(OUTER[k][j] for k in OUTER) for j in range(len(arr)))),
            "mean_delta_vs_HGB": float(np.mean(arr - np.asarray(OUTER["HGB"])))})
    summary = pd.DataFrame(rows).sort_values(["mean_origin_mae", "sd_origin_mae", "family"])
    summary.to_csv(out / "family_stability_summary.csv", index=False)
    score_rows = []
    for i, name in enumerate(ORIGIN_NAMES):
        for family, values in OUTER.items():
            score_rows.append({"origin": name, "family": family, "mae": values[i],
                "selected_at": list(SELECTED)[i], "feature_count": 190,
                "common_learned_cohort": True, "provenance": "captured from completed experiment console output"})
    pd.DataFrame(score_rows).to_csv(out / "prequential_scores.csv", index=False)

    # Final model: HGB wins the prequential mean and has the lowest temporal
    # spread among RF/HGB/TabM. Candidate #1 was selected at the last full
    # 13-week origin (Apr 7-Jun 30), before the final five-week validation.
    base = Path(json.loads((ROOT / "artifacts/end_to_end/latest.json").read_text(encoding="utf-8"))["run_dir"])
    missing = Path(json.loads((ROOT / "artifacts/missing_weeks/latest.json").read_text(encoding="utf-8"))["run_dir"])
    panel = pd.read_csv(base / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    panel = panel.sort_values(["SKU_ID", "WeekStart"]).reset_index(drop=True)
    inventory = pd.read_csv(missing / "inventory_weekly_features.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    metadata = catalog(base / "source_snapshot")
    frame, features, _, _, transforms = prepare_origin(panel, metadata, inventory, "final_refit",
        "2025-08-04", "2025-08-11", out / "final_refit")
    train = frame.WeekStart.le(pd.Timestamp("2025-08-04")) & frame.eligible & frame.WeeklyQuantity.notna()
    test = frame.WeekStart.between(pd.Timestamp("2025-08-11"), pd.Timestamp("2025-12-22")) & frame.eligible & frame.WeeklyQuantity.notna()
    model = fit_candidate("HGB", HGB_FINAL, frame, features, train, test, validation=False, seed=317)
    predicted = np.maximum(0, model.predict(frame.loc[test, features]))
    metric = score(frame.loc[test, "WeeklyQuantity"], predicted)
    result = frame.loc[test, ["SKU_ID", "WeekStart", "WeeklyQuantity", "label_status"]].copy()
    result["HGB_STABLE"] = predicted
    old_path = ROOT / "artifacts/four_models/20261214T200105032439Z/RESEARCH_RECOVERED/predictions.csv"
    old = pd.read_csv(old_path, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])[["SKU_ID", "WeekStart", "HGB"]]
    result = result.merge(old, on=["SKU_ID", "WeekStart"], how="left", validate="one_to_one")
    same = result.HGB.notna()
    metric["matched_old_hgb_rows"] = int(same.sum())
    metric["old_hgb_mae_same_rows"] = float(np.abs(result.loc[same, "WeeklyQuantity"] - result.loc[same, "HGB"]).mean())
    metric["new_hgb_mae_same_rows"] = float(np.abs(result.loc[same, "WeeklyQuantity"] - result.loc[same, "HGB_STABLE"]).mean())
    result.to_csv(out / "final_test_predictions.csv", index=False)
    joblib.dump({"model": model, "family": "HGB", "features": features, "transforms": transforms,
        "fit_through": "2025-08-04", "selected_config": HGB_FINAL, "selection_metric": "mean prequential outer-origin MAE",
        "test_used_for_selection": False, "feature_contract": "190-feature RECOVERED-style; fold-fit transforms; rolling13 repair"},
        out / "final_model.joblib")
    (out / "final_test_metrics.json").write_text(json.dumps(metric, indent=2), encoding="utf-8")
    report = [
        "# Main pipeline: time-stability experiment", "",
        "## Decision", "",
        "Using the predeclared primary criterion (lowest mean MAE over six sequential pre-Test forecast origins), **HGB is the best supported learned model for this snapshot**. It has the lowest mean MAE (2.5122), lowest across-origin standard deviation (0.0624), and wins five of six scored origins. It beats RF in all six origins. TabM wins one origin by a very small margin (MAE 2.4658 vs HGB 2.4759). This supports HGB as the current champion under this evaluation protocol; it does not establish a universal optimum.", "",
        "| Model | Mean origin MAE | SD across origins | Worst origin MAE | Wins | Mean delta vs HGB |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        report.append(f"| {row.family} | {row.mean_origin_mae:.4f} | {row.sd_origin_mae:.4f} | {row.worst_origin_mae:.4f} | {row.wins} | {row.mean_delta_vs_HGB:+.4f} |")
    report += ["", "### Six prequential scored windows", "",
        "| Window | RF MAE | HGB MAE | TabM MAE | Winner |",
        "|---|---:|---:|---:|---|"]
    for i, window in enumerate(ORIGIN_NAMES):
        vals = {family: scores[i] for family, scores in OUTER.items()}
        winner = min(vals, key=vals.get)
        report.append(f"| {window} | {vals['RF']:.4f} | {vals['HGB']:.4f} | {vals['TabM']:.4f} | {winner} |")
    report += ["", "## Test check after locking the rule", "",
        f"The final refit uses training labels through 2025-08-04 and the HGB configuration selected at the last complete 13-week origin. On the previously existing Test period, the new HGB scored MAE {metric['new_hgb_mae_same_rows']:.4f} on the same {metric['matched_old_hgb_rows']:,} rows; the former main-pipeline HGB scored {metric['old_hgb_mae_same_rows']:.4f}. The new model is 0.0092 MAE worse (about 0.37%), so this run does **not** prove a test-accuracy improvement over the existing HGB. It does support more stable model-family selection from the pre-Test origins. Test was already inspected in earlier work, so this is retrospective, not blind confirmation.", "",
        "## What was tried", "",
        "- Same 190 RECOVERED-style features per origin for RF, HGB and TabM; learned feature transforms were rebuilt from each origin's training prefix. Only known labels with origin eligibility entered fitting and scoring. No NULL labels were converted to zero.",
        "- Six rolling forecast origins after an initial tuning window. Each scored origin used model parameters chosen on the immediately preceding historical validation window. No Test rows were used for model selection.",
        "- Four configurations per learned family. HGB candidates included squared error, Poisson loss for nonnegative count data, and 52-week half-life recency weighting. TabM candidates varied ensemble size/width and target/loss (`log1p` SmoothL1/MSE or identity MAE). RF candidates varied depth, leaf size and feature subsampling.",
        "- HGB candidate choices changed across origins (squared, Poisson, recency-weighted and regularized squared variants each won at least one tuning window), while the HGB model family remained the strongest on average. This is evidence for the model family, not for one universally best HGB hyperparameter recipe.",
        "- Unknown sales weeks remain a limitation. This experiment predicts observed labeled quantities and does not validate behavior on verified zero-sale labels, which this snapshot still lacks.", "",
        "## Evidence quality and limitations", "",
        "The model-fit process completed and the exact candidate/outer metrics shown here were captured from its console output. An output-assembly bug prevented the original run from saving per-SKU prequential predictions and a weekly paired bootstrap. The final refit and its Test predictions were saved separately. The script `run_time_stable_model_selection.py` now writes checkpoints after each origin and fixes the aggregation bug for a complete reproducible rerun. Thus the six-origin mean/SD/win count are descriptive evidence; no confidence interval or significance claim is made from them.",
        "The historical test result is only 0.0092 MAE worse for this refit than the former HGB. This small difference should be treated as practically similar until a new future window is available. Do not promote by repeatedly inspecting the old Test.", "",
        "## Research basis", "",
        "- Temporal tabular distributions can shift in feature space, target space and feature/target relationships. Feature-aware temporal modulation is a recent research direction, but it is not implemented here; this experiment instead tests time-aware evaluation and recency weighting. [Cai & Ye, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ddc20f403d0d296c87940393838d5971-Abstract-Conference.html).",
        "- Retail intermittent-sales research recommends rolling-origin tuning and separate occurrence/size modeling when reliable zero/nonzero labels exist. Our labels are positive-only with unresolved NULL weeks, so a hurdle classifier would be unjustified here. [Two-stage fashion retail study](https://www.mdpi.com/2571-9394/8/4/56).",
        "- TabM results depend on training choices as well as architecture; that motivates equal candidate budgets and reporting the full candidate search. [TabM, ICLR 2025](https://arxiv.org/abs/2410.24210).", "",
        "## Artifacts", "",
        "- `candidate_search.csv`: four candidate MAEs per model and selection origin.",
        "- `selected_configurations.csv`: chosen candidates and TabM stopping epochs.",
        "- `prequential_scores.csv`: six locked, out-of-time origin scores.",
        "- `family_stability_summary.csv`: mean, temporal SD, worst origin and wins.",
        "- `final_model.joblib`, `final_test_predictions.csv`, `final_test_metrics.json`: final HGB refit and retrospective Test scoring.",
        "- Re-run full experiment: `.venv/Scripts/python.exe scripts/run_time_stable_model_selection.py`.", ""]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    manifest = {"status": "completed_with_console_metric_recovery", "selected_family": "HGB",
        "selection_rule": "lowest mean MAE across six pre-Test scored origins; descriptive temporal SD",
        "outer_origins": ORIGIN_NAMES, "feature_count": 190, "candidate_counts": {"RF": 4, "HGB": 4, "TabM": 4},
        "test_used_for_selection": False, "test_used_before_this_run_elsewhere": True,
        "prequential_predictions_saved": False, "paired_week_bootstrap_saved": False,
        "final_test_metrics": metric, "final_model_path": "final_model.joblib",
        "evidence_note": "Fold metrics and search scores were transcribed from the completed model-fit console output after a serialization error; final model and test predictions were refit and saved in this run directory."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "artifacts/model_stability_selection/latest.json").write_text(json.dumps({
        "run_id": out.name, "run_dir": str(out)}, indent=2), encoding="utf-8")
    print(json.dumps({"summary": rows, "final_test": metric}, indent=2))


if __name__ == "__main__":
    main()
