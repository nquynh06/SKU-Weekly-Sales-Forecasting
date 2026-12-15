"""Re-fit locked estimators across seeds on verified shared full-run inputs."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.workflow.features import KEYS, TARGET
from src.workflow.four_models import verify_four_models
from src.workflow.io import json_write, sha256
from src.workflow.modeling import metrics
from src.workflow.tabm_adapter import OfficialTabMRegressor


def source_model_path(manifest, case, family):
    if case == "RESEARCH_RECOVERED":
        return Path(manifest["research_run"]) / "main" / f"{family}_RECOVERED.joblib"
    return Path(manifest["baseline_run"]) / "models" / f"{family}_{case}.joblib"


def seeded_sklearn_model(template, seed):
    model = clone(template)
    if not model.steps:
        raise ValueError("Expected an sklearn pipeline with a seeded final estimator")
    final_name, final_estimator = model.steps[-1]
    if "random_state" not in final_estimator.get_params(deep=False):
        raise ValueError(f"{final_name} does not expose random_state")
    model.set_params(**{f"{final_name}__random_state": seed})
    return model


def run_stability(run_dir: Path, output_base: Path, seeds: list[int]) -> Path:
    verification = verify_four_models(run_dir)
    if verification["status"] != "passed":
        raise ValueError("Four-model source run did not pass verification")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["mode"] != "full":
        raise ValueError("Seed stability requires a full four-model run")
    if len(set(seeds)) < 2 or manifest["config"]["seed"] not in seeds:
        raise ValueError("Use at least two unique seeds, including the original training seed")

    rows = []
    input_hashes = {str(run_dir / "manifest.json"): sha256(run_dir / "manifest.json")}
    names = ["MA4", "RF", "HGB", "TabM"]

    for case in manifest["cases"]:
        folder = run_dir / case
        frame = pd.read_parquet(folder / "shared_features.parquet")
        saved = pd.read_csv(folder / "predictions.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
        frame_keys = frame[KEYS].copy()
        saved_keys = saved[KEYS].copy()
        frame_keys["SKU_ID"] = frame_keys.SKU_ID.astype("string")
        saved_keys["SKU_ID"] = saved_keys.SKU_ID.astype("string")
        if not frame_keys.reset_index(drop=True).equals(saved_keys.reset_index(drop=True)):
            raise ValueError(f"Shared feature and prediction keys differ for {case}")
        common = (
            frame.split.eq("test")
            & frame[TARGET].notna()
            & frame.eligible
            & saved[names].notna().all(axis=1)
        )
        if not common.any():
            raise ValueError(f"No common four-family Test cohort for {case}")
        fit = (
            frame.split.isin(["train", "validation"])
            & frame[TARGET].notna()
            & frame.eligible
        )
        x_fit, y_fit = frame.loc[fit], frame.loc[fit, TARGET]
        x_test = frame.loc[common]
        y_test = frame.loc[common, TARGET]
        expected_n = int(common.sum())
        input_path = folder / "shared_features.parquet"
        input_hashes[str(input_path)] = sha256(input_path)

        rows.append({
            "case": case,
            "model": "MA4",
            "seed": "deterministic",
            "n": expected_n,
            **metrics(y_test, saved.loc[common, "MA4"]),
            "fit_seconds": 0.0,
            "scope": "Fixed baseline; no stochastic fit",
        })

        for family in ("RF", "HGB", "TabM"):
            model_path = folder / "TabM.joblib" if family == "TabM" else source_model_path(manifest, case, family)
            bundle = joblib.load(model_path)
            columns = bundle["features"]
            if list(columns) != list(json.loads((folder / "shared_input_contract.json").read_text(encoding="utf-8"))["variants"][case]["features"]):
                raise ValueError(f"Feature schema differs for {case}/{family}")
            input_hashes[str(model_path)] = sha256(model_path)

            for seed in seeds:
                start = time.perf_counter()
                if family == "TabM":
                    template = bundle["model"]
                    model = OfficialTabMRegressor(
                        template.params,
                        seed=seed,
                        threads=template.threads,
                        device=template.device,
                        predict_batch_size=template.predict_batch_size,
                    )
                    model.fit(x_fit[columns], y_fit, epochs=template.best_epoch_)
                else:
                    model = seeded_sklearn_model(bundle["model"], seed)
                    model.fit(x_fit[columns], y_fit)
                prediction = np.maximum(0, model.predict(x_test[columns]))
                if len(prediction) != expected_n or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid {case}/{family} predictions for seed {seed}")
                rows.append({
                    "case": case,
                    "model": family,
                    "seed": seed,
                    "n": expected_n,
                    **metrics(y_test, prediction),
                    "fit_seconds": time.perf_counter() - start,
                    "scope": "Locked hyperparameters; transforms fit on Train+Validation; common historical Test",
                })
                print(f"{case}/{family} seed={seed}: MAE={rows[-1]['mae']:.6f}", flush=True)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_base / run_id
    output.mkdir(parents=True, exist_ok=False)
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["case", "model"], as_index=False).agg(
        seeds=("seed", "nunique"),
        n=("n", "first"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        mae_min=("mae", "min"),
        mae_max=("mae", "max"),
        wape_mean=("wape_pct", "mean"),
        wape_std=("wape_pct", "std"),
    )
    detail.to_csv(output / "seed_metrics.csv", index=False)
    summary.to_csv(output / "seed_summary.csv", index=False)
    json_write(output / "manifest.json", {
        "status": "completed",
        "run_id": run_id,
        "four_model_run": str(run_dir.resolve()),
        "seeds": seeds,
        "test_used_for_selection": False,
        "transforms": "Frozen shared features; estimator preprocessing re-fit on Train+Validation",
        "input_hashes": input_hashes,
        "detail_sha256": sha256(output / "seed_metrics.csv"),
        "summary_sha256": sha256(output / "seed_summary.csv"),
        "note": "Descriptive seed stability on a historical Test already examined in the project; not prospective validation.",
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Verified full four-model run directory")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/four_models_stability"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[317, 318, 319])
    args = parser.parse_args()
    output = run_stability(args.run_dir.resolve(), args.output_dir.resolve(), args.seeds)
    print(f"Seed stability report: {output}")


if __name__ == "__main__":
    main()
