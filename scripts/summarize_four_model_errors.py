"""Export comparable error cases and weekly metrics from a verified four-model run."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.workflow.features import KEYS, TARGET
from src.workflow.four_models import verify_four_models
from src.workflow.io import json_write, sha256
from src.workflow.modeling import metrics


def summarize_errors(run_dir: Path, output_base: Path, top_n: int) -> Path:
    verification = verify_four_models(run_dir)
    if verification["status"] != "passed":
        raise ValueError("Four-model source run did not pass verification")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["mode"] != "full":
        raise ValueError("Error analysis requires a full four-model run")
    if top_n <= 0:
        raise ValueError("top_n must be positive")

    errors, weekly = [], []
    model_names = ["MA4", "RF", "HGB", "TabM"]
    input_hashes = {str(run_dir / "manifest.json"): sha256(run_dir / "manifest.json")}
    for case in manifest["cases"]:
        folder = run_dir / case
        frame = pd.read_parquet(folder / "shared_features.parquet")
        prediction = pd.read_csv(
            folder / "predictions.csv",
            dtype={"SKU_ID": "string"},
            parse_dates=["WeekStart"],
        )
        frame_keys = frame[KEYS].copy()
        prediction_keys = prediction[KEYS].copy()
        frame_keys["SKU_ID"] = frame_keys.SKU_ID.astype("string")
        prediction_keys["SKU_ID"] = prediction_keys.SKU_ID.astype("string")
        if not frame_keys.reset_index(drop=True).equals(prediction_keys.reset_index(drop=True)):
            raise ValueError(f"Feature and prediction keys differ for {case}")

        common = (
            frame.split.eq("test")
            & frame[TARGET].notna()
            & frame.eligible
            & prediction[model_names].notna().all(axis=1)
        )
        if not common.any():
            raise ValueError(f"No common four-family Test cohort for {case}")
        source = frame.loc[common, KEYS + [TARGET]].copy()
        source["WeekStart"] = pd.to_datetime(source.WeekStart)
        source["SKU_ID"] = source.SKU_ID.astype("string")
        for model in model_names:
            scored = source.copy()
            scored["prediction"] = prediction.loc[common, model].to_numpy(dtype=float)
            scored["signed_error"] = scored.prediction - scored[TARGET]
            scored["absolute_error"] = scored.signed_error.abs()
            top = scored.nlargest(top_n, "absolute_error").copy()
            top.insert(0, "case", case)
            top.insert(1, "model", model)
            top["rank"] = np.arange(1, len(top) + 1)
            top = top.rename(columns={TARGET: "actual_quantity"})
            errors.append(top[[
                "case", "model", "rank", "SKU_ID", "WeekStart",
                "actual_quantity", "prediction", "signed_error", "absolute_error",
            ]])

            for week, rows in scored.groupby("WeekStart", sort=True):
                weekly.append({
                    "case": case,
                    "model": model,
                    "WeekStart": week,
                    **metrics(rows[TARGET], rows.prediction),
                })
        input_path = folder / "shared_features.parquet"
        input_hashes[str(input_path)] = sha256(input_path)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_base / run_id
    output.mkdir(parents=True, exist_ok=False)
    error_table = pd.concat(errors, ignore_index=True)
    weekly_table = pd.DataFrame(weekly)
    error_table.to_csv(output / "largest_errors_by_model.csv", index=False)
    weekly_table.to_csv(output / "weekly_metrics_by_model.csv", index=False)
    json_write(output / "manifest.json", {
        "status": "completed",
        "run_id": run_id,
        "four_model_run": str(run_dir.resolve()),
        "top_n_per_case_model": top_n,
        "common_test_rows_per_case": verification["cases"],
        "test_used_for_selection": False,
        "note": "Descriptive error audit on the historical Test, which has previously been examined.",
        "input_hashes": input_hashes,
        "error_table_sha256": sha256(output / "largest_errors_by_model.csv"),
        "weekly_metrics_sha256": sha256(output / "weekly_metrics_by_model.csv"),
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Verified full four-model run directory")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/four_models_error_audit"))
    parser.add_argument("--top-n", type=int, default=50, help="Largest absolute errors per case and model")
    args = parser.parse_args()
    output = summarize_errors(args.run_dir.resolve(), args.output_dir.resolve(), args.top_n)
    print(f"Four-model error audit: {output}")


if __name__ == "__main__":
    main()
