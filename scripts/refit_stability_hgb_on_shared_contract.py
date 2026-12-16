"""Refit the stability-selected HGB configuration on the sealed shared 190-feature matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.enrich.augmentation import augment_sales_training


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {"n": int(len(e)), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "wape_pct": float(100 * np.abs(e).sum() / np.abs(y).sum()),
            "bias": float(e.mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--four-model-run", type=Path, required=True)
    parser.add_argument("--stability-run", type=Path, required=True)
    parser.add_argument("--canonical-hgb", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, default=Path("artifacts/stability_champions"))
    args = parser.parse_args()
    four, stability, canonical = args.four_model_run.resolve(), args.stability_run.resolve(), args.canonical_hgb.resolve()
    sm = json.loads((stability / "manifest.json").read_text(encoding="utf-8"))
    if sm.get("status") != "completed" or sm.get("selected_family") != "HGB" or sm.get("test_used_for_selection") is not False:
        raise ValueError("A completed pre-Test HGB stability selection is required")
    stability_model = joblib.load(stability / "final_model.joblib")
    params = stability_model["selected_config"]["params"]
    if params.get("loss") != "squared_error":
        raise ValueError("Unexpected selected HGB loss; review refit semantics before promotion")
    contract = json.loads((four / "RESEARCH_RECOVERED/shared_input_contract.json").read_text(encoding="utf-8"))
    features = contract["variants"]["RESEARCH_RECOVERED"]["features"]
    if len(features) != 190:
        raise ValueError(f"Expected the sealed 190-feature RECOVERED contract, got {len(features)}")
    frame = pd.read_parquet(four / "RESEARCH_RECOVERED/shared_features.parquet")
    required = features + ["WeeklyQuantity", "eligible", "split", "WeekStart"]
    if not set(required).issubset(frame.columns):
        raise ValueError("Shared feature matrix is missing required fit/evaluation columns")
    fit = frame.split.isin(["train", "validation"]) & frame.eligible & frame.WeeklyQuantity.notna()
    if frame.loc[fit, "WeekStart"].max() != pd.Timestamp("2025-08-04"):
        raise ValueError("Refit data cutoff differs from the sealed validation end")
    artifact = joblib.load(canonical)
    if artifact.get("features") != features:
        raise ValueError("Canonical HGB model does not match the shared feature list")
    model = clone(artifact["model"])
    model.set_params(**{f"histgradientboostingregressor__{k}": v for k, v in params.items()})
    fit_x, fit_y = augment_sales_training(frame.loc[fit], features, target="WeeklyQuantity",
        seed=artifact["config"]["seed"])
    model.fit(fit_x, fit_y)
    report = {
        "family": "HGB", "selected_config": params,
        "config_source": str((stability / "final_model.joblib").resolve()),
        "selection_run": str(stability), "selection_rule": sm["selection"],
        "feature_contract": "RESEARCH_RECOVERED shared 190-feature contract",
        "train_only_augmentation": {"method": "one SKU-coherent scale copy", "range": [0.75, 1.25],
                                    "scaled_target_and_magnitude_history_only": True,
                                    "missing_targets_filled": False},
        "features": features, "fit_through": "2025-08-04",
        "fit_rows": int(fit.sum()), "model_fit_rows": int(len(fit_x)),
        "synthetic_fit_rows": int(len(fit_x) - fit.sum()), "feature_count": len(features),
        "retrospective_test_used_for_fit_or_selection": False,
        "source_hashes": {"four_model_manifest": digest(four / "manifest.json"),
                          "shared_input_contract": digest(four / "RESEARCH_RECOVERED/shared_input_contract.json"),
                          "shared_features": digest(four / "RESEARCH_RECOVERED/shared_features.parquet"),
                          "stability_manifest": digest(stability / "manifest.json"),
                          "stability_final_model": digest(stability / "final_model.joblib"),
                          "canonical_hgb": digest(canonical)},
    }
    # Validation is in-sample after the final refit; Test is historical and descriptive only.
    for split in ("validation", "test"):
        mask = (frame.split.eq(split) & frame.eligible & frame.WeeklyQuantity.notna())
        pred = np.maximum(0, model.predict(frame.loc[mask, features]))
        report[f"{split}_metrics_after_refit"] = metrics(frame.loc[mask, "WeeklyQuantity"].to_numpy(), pred)
        report[f"{split}_metric_note"] = "retrospective diagnostic; not used for configuration or family selection"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output_base / run_id
    out.mkdir(parents=True, exist_ok=False)
    payload = {**report, "model": model, "transforms": artifact["transforms"],
               "name": "HGB_RECOVERED_STABILITY_REFIT"}
    joblib.dump(payload, out / "champion.joblib")
    report["artifact_sha256"] = digest(out / "champion.joblib")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_base / "latest.json").write_text(json.dumps({"run_id": run_id, "run_dir": str(out.resolve())}, indent=2), encoding="utf-8")
    print(json.dumps({"run_dir": str(out.resolve()), "fit_rows": report["fit_rows"],
                      "features": report["feature_count"], "params": params,
                      "validation_refit_diagnostic": report["validation_metrics_after_refit"],
                      "test_retrospective_diagnostic": report["test_metrics_after_refit"]}, indent=2))


if __name__ == "__main__":
    main()
