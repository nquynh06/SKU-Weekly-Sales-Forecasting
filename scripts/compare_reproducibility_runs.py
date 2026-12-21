"""Compare two full pipeline run chains and write reviewable reproducibility evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare_csv(
    reference: Path,
    repeated: Path,
    keys: list[str],
    *,
    atol: float,
    rtol: float,
    exact_columns: set[str] | None = None,
) -> tuple[dict, pd.DataFrame]:
    left = pd.read_csv(reference, dtype={key: "string" for key in keys})
    right = pd.read_csv(repeated, dtype={key: "string" for key in keys})
    if set(left.columns) != set(right.columns):
        raise ValueError(f"Columns differ: {reference} vs {repeated}")
    if any(key not in left.columns for key in keys):
        raise ValueError(f"Missing comparison key in {reference}: {keys}")
    if left.duplicated(keys).any() or right.duplicated(keys).any():
        raise ValueError(f"Comparison keys are not unique: {keys}")
    left = left.sort_values(keys).set_index(keys).sort_index()
    right = right.sort_values(keys).set_index(keys).sort_index()
    if not left.index.equals(right.index):
        raise ValueError(f"Rows/keys differ: {reference} vs {repeated}")

    exact_columns = exact_columns or set()
    deltas: list[dict] = []
    max_abs = 0.0
    for col in left.columns:
        a, b = left[col], right[col]
        if col in exact_columns or not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
            if not a.equals(b):
                raise ValueError(f"Exact field differs: {col} in {reference} vs {repeated}")
            continue
        av = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
        bv = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
        if not np.array_equal(np.isnan(av), np.isnan(bv)):
            raise ValueError(f"Missingness differs in numeric field {col}")
        valid = np.isfinite(av) & np.isfinite(bv)
        diff = np.abs(av[valid] - bv[valid])
        col_max = float(diff.max()) if len(diff) else 0.0
        max_abs = max(max_abs, col_max)
        passed = bool(np.allclose(av, bv, atol=atol, rtol=rtol, equal_nan=True))
        deltas.append({"field": col, "max_abs_delta": col_max, "atol": atol, "rtol": rtol, "passed": passed})
        if not passed:
            raise ValueError(f"Tolerance exceeded for {col}: max abs delta {col_max:g}")
    return {"rows": len(left), "max_abs_delta": max_abs}, pd.DataFrame(deltas)


def run_check(checks: list[dict], name: str, action) -> dict | None:
    try:
        detail = action()
        checks.append({"check": name, "status": "passed", "detail": json.dumps(detail, ensure_ascii=False)})
        return detail if isinstance(detail, dict) else {"result": detail}
    except Exception as exc:  # report all failed checks in one run
        checks.append({"check": name, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"})
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="run_A.json chain file")
    parser.add_argument("--repeat", type=Path, required=True, help="run_B.json chain file")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    a, b = read_json(args.reference), read_json(args.repeat)
    checks: list[dict] = []
    deltas: list[pd.DataFrame] = []

    def compare_manifest() -> dict:
        ma = read_json(Path(a["end_to_end"]) / "manifest.json")
        mb = read_json(Path(b["end_to_end"]) / "manifest.json")
        fields = ("config", "python", "sklearn", "pandas", "numpy", "code_hashes")
        diff = [field for field in fields if ma.get(field) != mb.get(field)]
        if diff:
            raise ValueError(f"Run manifest differs in: {', '.join(diff)}")
        return {"run_A": ma["run_id"], "run_B": mb["run_id"], "seed": ma["config"].get("seed")}

    run_check(checks, "code_config_environment", compare_manifest)

    def compare_verification() -> dict:
        statuses = []
        for label, chain in (("A", a), ("B", b)):
            for key in ("end_to_end", "four_models", "missing_weeks", "stability", "champion_refit", "completed_project"):
                path = Path(chain[key]) / "verification.json"
                status = read_json(path).get("status")
                statuses.append({"chain": label, "stage": key, "status": status})
                if status != "passed":
                    raise ValueError(f"{label}/{key} verification is {status}")
        return {"verified_stages": len(statuses)}

    run_check(checks, "all_stage_verifications", compare_verification)

    def compare_inventory() -> dict:
        p1 = Path(a["end_to_end"]) / "reports/source_inventory.csv"
        p2 = Path(b["end_to_end"]) / "reports/source_inventory.csv"
        left = pd.read_csv(p1).set_index("table").sort_index()
        right = pd.read_csv(p2).set_index("table").sort_index()
        fields = ["sha256", "rows", "columns", "bytes", "data_class"]
        if not left.index.equals(right.index) or not left[fields].equals(right[fields]):
            raise ValueError("Source inventory names, hashes or dimensions differ")
        return {"tables": len(left), "raw_hashes_exact": True}

    run_check(checks, "raw_source_hashes", compare_inventory)

    for name in ("ground_truth", "train", "validation", "test"):
        def split_action(name=name):
            info, _ = compare_csv(Path(a["end_to_end"]) / f"splits/{name}.csv",
                                  Path(b["end_to_end"]) / f"splits/{name}.csv",
                                  ["SKU_ID", "WeekStart"], atol=0, rtol=0,
                                  exact_columns={"WeeklyQuantity", "label_status"})
            return {"rows": info["rows"], "exact": True}
        run_check(checks, f"split_{name}", split_action)

    def compare_metric_file(name: str, path_a: Path, path_b: Path, keys: list[str], exact: set[str]):
        info, delta = compare_csv(path_a, path_b, keys, atol=args.atol, rtol=args.rtol, exact_columns=exact)
        delta.insert(0, "artifact", name)
        deltas.append(delta)
        return info

    run_check(checks, "baseline_metrics", lambda: compare_metric_file(
        "baseline_metrics", Path(a["end_to_end"]) / "models/comparison.csv",
        Path(b["end_to_end"]) / "models/comparison.csv", ["model", "split", "cohort"],
        {"labeled_rows", "predicted_label_rows", "n"}))
    run_check(checks, "baseline_predictions", lambda: compare_metric_file(
        "baseline_predictions", Path(a["end_to_end"]) / "models/predictions.csv",
        Path(b["end_to_end"]) / "models/predictions.csv", ["SKU_ID", "WeekStart"],
        {"WeeklyQuantity", "label_status", "split", "eligible"}))
    run_check(checks, "four_model_metrics", lambda: compare_metric_file(
        "four_model_metrics", Path(a["four_models"]) / "comparison_all_cases.csv",
        Path(b["four_models"]) / "comparison_all_cases.csv", ["case", "model", "split", "cohort"],
        {"labeled_rows", "n"}))
    run_check(checks, "stability_summary", lambda: compare_metric_file(
        "stability_summary", Path(a["stability"]) / "family_stability_summary.csv",
        Path(b["stability"]) / "family_stability_summary.csv", ["family"], {"scored_origins", "best_origin_wins"}))
    run_check(checks, "stability_origins", lambda: compare_metric_file(
        "stability_origins", Path(a["stability"]) / "prequential_scores.csv",
        Path(b["stability"]) / "prequential_scores.csv", ["scored_origin", "selected_at_origin", "family", "candidate"],
        {"validation_weeks", "features", "n"}))

    def compare_release() -> dict:
        ma = read_json(Path(a["completed_project"]) / "reports/model_selection.json")
        mb = read_json(Path(b["completed_project"]) / "reports/model_selection.json")
        if ma.get("selected_family") != mb.get("selected_family"):
            raise ValueError("Selected champion family differs")
        info, delta = compare_csv(Path(a["completed_project"]) / "serve/next_week_forecast.csv",
                                  Path(b["completed_project"]) / "serve/next_week_forecast.csv",
                                  ["SKU_ID", "WeekStart"], atol=args.atol, rtol=args.rtol,
                                  exact_columns={"model", "reason"})
        delta.insert(0, "artifact", "release_forecast")
        deltas.append(delta)
        return {"selected_family": ma["selected_family"], "forecast_rows": info["rows"],
                "max_abs_delta": info["max_abs_delta"]}

    run_check(checks, "release_and_forecast", compare_release)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    check_frame = pd.DataFrame(checks)
    check_frame.to_csv(args.output_dir / "checks.csv", index=False)
    delta_frame = pd.concat(deltas, ignore_index=True) if deltas else pd.DataFrame(
        columns=["artifact", "field", "max_abs_delta", "atol", "rtol", "passed"])
    delta_frame.to_csv(args.output_dir / "numeric_deltas.csv", index=False)
    failed = int(check_frame.status.ne("passed").sum())
    summary = {"status": "passed" if failed == 0 else "failed", "checks": len(check_frame),
               "failed_checks": failed, "absolute_tolerance": args.atol, "relative_tolerance": args.rtol,
               "reference_chain": str(args.reference), "repeat_chain": str(args.repeat)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# Reproducibility comparison", "", f"**Status: {summary['status'].upper()}**", "",
             f"Tolerance: atol={args.atol:g}, rtol={args.rtol:g}.", "",
             "```text", check_frame.to_string(index=False), "```", "",
             "See `numeric_deltas.csv` for maximum absolute numeric differences."]
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
