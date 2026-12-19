"""Complete TabM on immutable shared checkpoints and compare all four families."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from src.workflow.contracts import check_input_contract, fingerprint, shared_input_contract
from src.workflow.features import KEYS, RAW, TARGET, build_features
from src.workflow.io import csv_write, json_write, sha256
from src.workflow.modeling import estimator, metrics
from src.workflow.pipeline import Tee
from src.workflow.tabm_adapter import tabm_settings
from src.enrich.augmentation import augment_sales_training, SALES_SCALE_POLICY


def case_comparison(frame, prediction):
    rows = []
    names = ["MA4", "RF", "HGB", "TabM"]
    for split in ("validation", "test"):
        labeled = frame.split.eq(split) & frame[TARGET].notna()
        masks = {"common_with_ma4": labeled & prediction[names].notna().all(axis=1),
                 "common_learned": labeled & prediction[["RF", "HGB", "TabM"]].notna().all(axis=1)}
        for family in names:
            own = labeled & prediction[family].notna()
            for cohort, mask in [("own", own), *masks.items()]:
                if family == "MA4" and cohort == "common_learned":
                    continue
                rows.append({"model": family, "split": split, "cohort": cohort,
                             "labeled_rows": int(labeled.sum()), "prediction_coverage": own.sum() / labeled.sum(),
                             **metrics(frame.loc[mask, TARGET], prediction.loc[mask, family])})
    return pd.DataFrame(rows)


def add_tabm(frame, columns, config, output):
    fit = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
    validation = frame.split.eq("validation") & frame.eligible & frame[TARGET].notna()
    settings = tabm_settings(config)
    trials, candidates = [], []
    fit_x, fit_y = augment_sales_training(frame.loc[fit], columns, target=TARGET,
        seed=config["seed"])
    for i, params in enumerate(settings["candidates"]):
        print(f"  TabM candidate {i}: k={params['k']}, width={params['width']}, target={params['target']}", flush=True)
        model = estimator("TabM", params, config)
        model.fit(fit_x, fit_y,
                  validation_frame=frame.loc[validation, columns], validation_y=frame.loc[validation, TARGET])
        pred = model.predict(frame.loc[validation, columns])
        score = metrics(frame.loc[validation, TARGET], pred)
        trials.append({"candidate": i, "params": params, "best_epoch": model.best_epoch_,
                       "seconds": model.fit_seconds_, "parameters": model.parameter_count_, **score})
        candidates.append(pred)
        json_write(output / f"candidate_{i}_learning_curve.json", model.history_)
        json_write(output / "validation_search.json", trials)
    chosen = min(trials, key=lambda row: (row["mae"], row["candidate"]))
    json_write(output / "locked_tabm.json", {"selected": chosen, "features": columns,
        "test_used_for_selection": False, "refit": "Train+Validation, fixed best epoch selected on Validation",
        "target_imputed": False, "resplit": False, "independent_warmup": False,
        "implementation": "official tabm 0.0.3", "training_augmentation": SALES_SCALE_POLICY})
    prediction = pd.Series(np.nan, index=frame.index)
    prediction.loc[validation] = candidates[chosen["candidate"]]
    refit = frame.split.isin(["train", "validation"]) & frame.eligible & frame[TARGET].notna()
    inference = frame.split.isin(["test", "future"]) & frame.eligible
    print(f"  Refit TabM for {chosen['best_epoch']} locked epochs", flush=True)
    model = estimator("TabM", chosen["params"], config)
    refit_x, refit_y = augment_sales_training(frame.loc[refit], columns, target=TARGET,
        seed=config["seed"])
    model.fit(refit_x, refit_y, epochs=chosen["best_epoch"])
    predicted, spread = model.predict_with_std(frame.loc[inference, columns])
    prediction.loc[inference] = predicted
    csv_write(pd.DataFrame({**{key: frame.loc[inference, key] for key in KEYS},
                           "member_std_quantity": spread}), output / "member_spread_not_calibrated_interval.csv")
    return prediction, model, chosen


def baseline_cases(baseline, config):
    panel = pd.read_csv(baseline / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    next_rows = pd.DataFrame({"SKU_ID": sorted(panel.SKU_ID.unique()),
                             "WeekStart": panel.WeekStart.max() + pd.Timedelta(weeks=1),
                             TARGET: np.nan, "label_status": "future_unknown"})
    extended = pd.concat([panel, next_rows], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    enricher = joblib.load(baseline / "models/HGB_ENRICHED.joblib")["enricher"]
    frame = enricher.transform(build_features(extended, config["train_end"], config["validation_end"]))
    frame.loc[frame.WeekStart.gt(panel.WeekStart.max()), "split"] = "future"
    cases = {}
    for variant in ("RAW", "ENRICHED"):
        source = {family: baseline / "models" / f"{family}_{variant}.joblib" for family in ("RF", "HGB")}
        features = RAW if variant == "RAW" else RAW + enricher.columns
        cases[variant] = (frame, features, source, baseline / "models/predictions.csv",
                          {family: f"{family}_{variant}" for family in source}, {"enricher": enricher})
    return cases


def verify_four_models(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["families"] != ["MA4", "RF", "HGB", "TabM"]:
        raise ValueError("Not a completed four-family run")
    for path, digest in manifest["input_hashes"].items():
        if sha256(Path(path)) != digest:
            raise AssertionError(f"Changed source checkpoint: {path}")
    for name, digest in manifest["output_hashes"].items():
        if sha256(output / name) != digest:
            raise AssertionError(f"Changed four-model output: {name}")
    common_sizes, shared_cohorts = {}, {}
    for case in manifest["cases"]:
        folder = output / case
        contract = json.loads((folder / "shared_input_contract.json").read_text(encoding="utf-8"))
        check_input_contract(contract)
        frame = pd.read_parquet(folder / "shared_features.parquet")
        actual = shared_input_contract(frame, {case: contract["variants"][case]["features"]})
        if actual != contract:
            raise AssertionError(f"Input fingerprints differ for {case}")
        for split, evidence in contract["variants"][case]["splits"].items():
            hashes = (evidence["RF"]["keys_sha256"], evidence["RF"]["labels_sha256"])
            if split in shared_cohorts and shared_cohorts[split] != hashes:
                raise AssertionError("Different label populations across feature variants")
            shared_cohorts[split] = hashes
        p = pd.read_csv(folder / "predictions.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
        if p.duplicated(KEYS).any():
            raise AssertionError("Duplicate prediction keys")
        if fingerprint(frame, KEYS) != fingerprint(p, KEYS):
            raise AssertionError("Prediction rows differ from the canonical feature grid")
        expected = case_comparison(frame, p)
        saved = pd.read_csv(folder / "comparison.csv")
        np.testing.assert_allclose(saved[["n", "mae", "rmse", "wape_pct"]], expected[["n", "mae", "rmse", "wape_pct"]], equal_nan=True)
        rows = saved.query("split=='test' and cohort=='common_with_ma4'")
        if set(rows.model) != {"MA4", "RF", "HGB", "TabM"} or rows.n.nunique() != 1 or rows.n.iloc[0] <= 0:
            raise AssertionError("No common four-family scoring population")
        source = pd.read_csv(Path(manifest["baseline_run"]) / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
        actual_labels = frame.loc[~frame.split.eq("future"), KEYS + [TARGET]]
        check = source.merge(actual_labels, on=KEYS, suffixes=("_source", "_actual"), validate="one_to_one")
        if len(check) != len(source) or not np.allclose(check.WeeklyQuantity_source, check.WeeklyQuantity_actual, equal_nan=True):
            raise AssertionError("Changed original targets")
        locked = json.loads((folder / "locked_tabm.json").read_text(encoding="utf-8"))
        if locked["test_used_for_selection"] or locked["target_imputed"] or locked["resplit"]:
            raise AssertionError("Invalid TabM evaluation protocol")
        common_sizes[case] = int(rows.n.iloc[0])
    return {"status": "passed", "families": manifest["families"], "cases": common_sizes,
            "same_input_verified": True, "original_labels_unchanged": True,
            "test_metrics_recomputed": True, "hashed_outputs": len(manifest["output_hashes"])}


def complete_tabm(baseline, research, output_base, settings, quick=False):
    from src.workflow.verify import verify
    from src.workflow.experiments import verify_experiments
    verify(baseline)
    original = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    config = {**original["config"], "tabm": tabm_settings({"tabm": settings}, quick)}
    cases = baseline_cases(baseline, config)
    if research is not None:
        verify_experiments(research)
        research_manifest = json.loads((research / "manifest.json").read_text(encoding="utf-8"))
        if Path(research_manifest["baseline_run"]).resolve() != baseline.resolve():
            raise ValueError("Research and baseline runs must have identical lineage")
        research_frame = pd.read_parquet(research / "research_features.parquet")
        features = json.loads((research / "feature_sets.json").read_text(encoding="utf-8"))["RECOVERED"]
        source = {family: research / "main" / f"{family}_RECOVERED.joblib" for family in ("RF", "HGB")}
        transforms = joblib.load(source["HGB"])["transforms"]
        cases["RESEARCH_RECOVERED"] = (research_frame, features, source, research / "main/predictions.csv",
                                          {family: f"{family}_RECOVERED" for family in source}, transforms)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_base / run_id; output.mkdir(parents=True, exist_ok=False)
    inputs = {str(baseline / "manifest.json"): sha256(baseline / "manifest.json")}
    for name in ("ground_truth", "train", "validation", "test"):
        path = baseline / "splits" / f"{name}.csv"; inputs[str(path)] = sha256(path)
    if research is not None:
        inputs[str(research / "manifest.json")] = sha256(research / "manifest.json")
        inputs[str(research / "research_features.parquet")] = sha256(research / "research_features.parquet")
    sources = {str(p): sha256(p) for p in Path("src").rglob("*.py")}
    manifest = {"run_id": run_id, "status": "running", "mode": "smoke" if quick else "full",
                "baseline_run": str(baseline.resolve()), "research_run": str(research.resolve()) if research else None,
                "families": ["MA4", "RF", "HGB", "TabM"], "cases": list(cases),
                "config": config, "input_hashes": inputs, "code_hashes": sources,
                "tree_models": "Verified immutable source artifacts reused; no retuning on Test"}
    json_write(output / "manifest.json", manifest)
    start = time.perf_counter()
    with (output / "run.log").open("w", encoding="utf-8") as stream:
        with redirect_stdout(Tee(__import__("sys").stdout, stream)), redirect_stderr(Tee(__import__("sys").stderr, stream)):
            try:
                all_tables = []
                for case, (frame, columns, model_paths, prediction_path, source_names, transforms) in cases.items():
                    print(f"\n[{case}] Four families, same labels/splits; {len(columns)} raw feature columns", flush=True)
                    folder = output / case; folder.mkdir()
                    shared_input_contract(frame, {case: columns}, folder / "shared_input_contract.json")
                    frame.to_parquet(folder / "shared_features.parquet", index=False)
                    p = frame[KEYS + [TARGET, "split", "eligible", "MA4"]].copy()
                    prior = pd.read_csv(prediction_path, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
                    for family, path in model_paths.items():
                        inputs[str(path)] = sha256(path)
                        bundle = joblib.load(path)
                        if bundle["features"] != columns:
                            raise ValueError(f"Different feature schema for {case}/{family}")
                        mapped = frame[KEYS].merge(prior[KEYS + [source_names[family]]], on=KEYS, how="left", validate="one_to_one")
                        p[family] = mapped[source_names[family]].to_numpy()
                        replay = frame.split.eq("test") & frame.eligible & p[family].notna()
                        np.testing.assert_allclose(p.loc[replay, family], np.maximum(0, bundle["model"].predict(frame.loc[replay, columns])), atol=1e-10)
                        future = frame.split.eq("future") & frame.eligible
                        p.loc[future, family] = np.maximum(0, bundle["model"].predict(frame.loc[future, columns]))
                    existing = baseline / "models" / f"TabM_{case}.joblib"
                    if case in ("RAW", "ENRICHED") and existing.exists() and original["config"].get("tabm") == config["tabm"]:
                        existing_bundle = joblib.load(existing)
                        if existing_bundle["features"] != columns:
                            raise ValueError("Existing TabM feature schema differs")
                        model = existing_bundle["model"]
                        mapped = frame[KEYS].merge(prior[KEYS + [f"TabM_{case}"]], on=KEYS, how="left", validate="one_to_one")
                        p["TabM"] = mapped[f"TabM_{case}"].to_numpy()
                        future = frame.split.eq("future") & frame.eligible
                        p.loc[future, "TabM"] = model.predict(frame.loc[future, columns])
                        inputs[str(existing)] = sha256(existing)
                        json_write(folder / "locked_tabm.json", {"source": str(existing), "features": columns,
                            "test_used_for_selection": False, "target_imputed": False, "resplit": False,
                            "implementation": "official tabm 0.0.3; verified source artifact reused"})
                    else:
                        p["TabM"], model, chosen = add_tabm(frame, columns, config, folder)
                    tabm_bundle = {"model": model, "features": columns, "config": config, "name": f"TabM_{case}",
                                   "fit_through": config["validation_end"], "target": "gross_completed_sales_quantity", "horizon": 1,
                                   "sku_universe": sorted(frame.SKU_ID.unique().tolist()), "case": case,
                                   "training_augmentation": SALES_SCALE_POLICY, **transforms}
                    joblib.dump(tabm_bundle, folder / "TabM.joblib")
                    loaded = joblib.load(folder / "TabM.joblib")
                    inference = frame.split.isin(["test", "future"]) & frame.eligible
                    np.testing.assert_allclose(p.loc[inference, "TabM"], loaded["model"].predict(frame.loc[inference, columns]), rtol=1e-5, atol=1e-6)
                    comparison = case_comparison(frame, p)
                    comparison["case"] = case
                    all_tables.append(comparison)
                    csv_write(comparison, folder / "comparison.csv")
                    csv_write(p, folder / "predictions.csv")
                    csv_write(p.loc[p.split.eq("future"), KEYS + ["MA4", "RF", "HGB", "TabM"]], folder / "next_week_forecast.csv")
                    validation = comparison.query("split=='validation' and cohort=='common_learned'")
                    winner = validation.sort_values(["mae", "model"]).iloc[0].model
                    json_write(folder / "selection.json", {"preferred_on_validation": winner, "test_used_for_selection": False})
                    print(comparison.query("split=='test' and cohort=='common_with_ma4'")[["model", "n", "mae", "wape_pct"]].to_string(index=False), flush=True)
                summary = pd.concat(all_tables, ignore_index=True)
                csv_write(summary, output / "comparison_all_cases.csv")
                manifest.update(status="completed", elapsed_seconds=time.perf_counter() - start,
                                input_hashes=inputs, source_model_reload="passed", tabm_model_reload="passed")
                if sources != {str(p): sha256(p) for p in Path("src").rglob("*.py")}:
                    raise RuntimeError("Implementation changed during four-model training")
                manifest["output_hashes"] = {str(p.relative_to(output)): sha256(p) for p in output.rglob("*")
                    if p.is_file() and p.name not in ("manifest.json", "run.log")}
                json_write(output / "manifest.json", manifest)
                json_write(output / "verification.json", verify_four_models(output))
                json_write(output_base / "latest.json", {"run_id": run_id, "run_dir": str(output.resolve())})
                print(f"Completed four-model comparison: {output}", flush=True)
                return output
            except Exception as exc:
                manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - start)
                json_write(output / "manifest.json", manifest)
                raise
