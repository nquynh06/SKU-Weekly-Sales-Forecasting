"""Verify stability-selection and champion-refit artifacts in a run chain."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stability-run", type=Path, required=True)
    parser.add_argument("--champion-run", type=Path, required=True)
    parser.add_argument("--four-model-run", type=Path, required=True)
    args = parser.parse_args()
    stability, champion, four = (p.resolve() for p in (args.stability_run, args.champion_run, args.four_model_run))
    checks: list[dict] = []

    def check(name, action):
        try:
            detail = action()
            checks.append({"check": name, "status": "passed", "detail": detail})
        except Exception as exc:
            checks.append({"check": name, "status": "failed", "detail": f"{type(exc).__name__}: {exc}"})

    def verify_stability_manifest():
        manifest = json.loads((stability / "manifest.json").read_text(encoding="utf-8"))
        assert manifest.get("status") == "completed"
        assert manifest.get("test_used_for_selection") is False
        assert manifest.get("selected_family") in {"RF", "HGB", "TabM"}
        assert manifest.get("prequential_scored_origins") == 6
        for relative, expected in manifest["output_hashes"].items():
            path = stability / relative
            assert path.is_file(), f"missing output: {relative}"
            assert sha256(path) == expected, f"hash mismatch: {relative}"
        return {"selected_family": manifest["selected_family"], "origins": 6,
                "test_used_for_selection": False, "hashes_checked": len(manifest["output_hashes"])}

    check("stability_manifest_and_output_hashes", verify_stability_manifest)

    def verify_stability_model_reload():
        bundle = joblib.load(stability / "final_model.joblib")
        assert bundle.get("family") in {"RF", "HGB", "TabM"}
        assert bundle.get("test_used_for_selection") is False
        return {"family": bundle["family"], "features": len(bundle["features"]),
                "fit_through": str(bundle["fit_through"])}

    check("stability_final_model_reload", verify_stability_model_reload)

    def verify_champion_report_and_hash():
        report = json.loads((champion / "report.json").read_text(encoding="utf-8"))
        model_path = champion / "champion.joblib"
        assert report.get("family") == "HGB"
        assert report.get("selection_run") == str(stability)
        assert report.get("feature_count") == 190
        assert report.get("fit_through") == "2025-08-04"
        assert report.get("retrospective_test_used_for_fit_or_selection") is False
        assert sha256(model_path) == report.get("artifact_sha256")
        return {"family": report["family"], "features": report["feature_count"],
                "fit_through": report["fit_through"], "artifact_sha256": report["artifact_sha256"]}

    check("champion_report_and_artifact_hash", verify_champion_report_and_hash)

    def verify_champion_reload_prediction():
        bundle = joblib.load(champion / "champion.joblib")
        frame = pd.read_parquet(four / "RESEARCH_RECOVERED/shared_features.parquet")
        features = bundle["features"]
        rows = frame.loc[frame.eligible & frame.WeeklyQuantity.notna(), features].head(64)
        assert len(rows) == 64
        predictions = np.asarray(bundle["model"].predict(rows), dtype=float)
        assert predictions.shape == (64,)
        assert np.isfinite(predictions).all()
        return {"reloaded_predictions": len(predictions), "finite": True,
                "max_abs_prediction": float(np.max(np.abs(predictions)))}

    check("champion_reload_smoke_prediction", verify_champion_reload_prediction)

    for run, names in ((stability, {"stability_manifest_and_output_hashes", "stability_final_model_reload"}),
                       (champion, {"champion_report_and_artifact_hash", "champion_reload_smoke_prediction"})):
        stage_checks = [item for item in checks if item["check"] in names]
        status = "passed" if all(item["status"] == "passed" for item in stage_checks) else "failed"
        payload = {"status": status, "checks": stage_checks}
        (run / "verification.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed" if all(x["status"] == "passed" for x in checks) else "failed",
                      "checks": checks}, indent=2))
    return 0 if all(item["status"] == "passed" for item in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
