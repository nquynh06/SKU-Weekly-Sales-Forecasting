"""Compare one selected SKU-scale augmentation across the shared four-model panel.

Validation selects augmentation policy; the historical Test is post-selection only.
All models receive the same 190 input columns, split boundaries and scoring cohort.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.workflow.io import csv_write, json_write, sha256
from src.workflow.modeling import estimator, metrics
from src.enrich.augmentation import augment_sales_training

FOUR = ROOT / "artifacts/four_models/20261214T200105032439Z/RESEARCH_RECOVERED"
HGB_PATH = ROOT / "artifacts/missing_weeks/20261214T194633599912Z/main/HGB_RECOVERED.joblib"
RF_PATH = ROOT / "artifacts/missing_weeks/20261214T194633599912Z/main/RF_RECOVERED.joblib"
TABM_PATH = FOUR / "TabM.joblib"
TABM_LOCK = FOUR / "locked_tabm.json"
FEATURES_PATH = FOUR / "shared_features.parquet"
OUTPUT_ROOT = ROOT / "artifacts/data_improvement"
SEED = 317
SCALE = (0.75, 1.25)
KEYS = ["SKU_ID", "WeekStart"]
TARGET = "WeeklyQuantity"


def augment_fit(frame: pd.DataFrame, columns: list[str], seed: int):
    """Append one SKU-coherent scaled copy; never alter the canonical frame."""
    return augment_sales_training(frame, columns, target=TARGET, seed=seed, low=SCALE[0], high=SCALE[1])


def family_specs(config, columns):
    hgb, rf, tabm = (joblib.load(p) for p in (HGB_PATH, RF_PATH, TABM_PATH))
    for bundle in (hgb, rf, tabm):
        if bundle["features"] != columns:
            raise ValueError("The four-model comparison must use an identical feature contract")
    hgb_params = hgb["model"].steps[-1][1].get_params()
    rf_params = rf["model"].steps[-1][1].get_params()
    hgb_params = {k: hgb_params[k] for k in ["max_iter", "max_leaf_nodes", "learning_rate", "l2_regularization", "min_samples_leaf", "max_bins"]}
    rf_params = {k: rf_params[k] for k in ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]}
    selected_tabm = json.loads(TABM_LOCK.read_text(encoding="utf-8"))["selected"]
    return {"RF": rf_params, "HGB": hgb_params,
            "TabM": {"params": selected_tabm["params"], "epochs": selected_tabm["best_epoch"]}}


def score_rows(frame, predictions, variant, split, mask):
    actual = frame.loc[mask, TARGET].astype(float).to_numpy()
    out = []
    for model in ["MA4", "RF", "HGB", "TabM"]:
        pred = predictions[model]
        good = np.isfinite(actual) & np.isfinite(pred)
        out.append({"variant": variant, "split": split, "model": model,
                    **metrics(actual[good], pred[good]), "rows_available": int(good.sum())})
    return out


def main():
    frame = pd.read_parquet(FEATURES_PATH)
    bundle = joblib.load(HGB_PATH)
    columns = bundle["features"]
    config = {**bundle["config"], "seed": SEED, "threads": 2}
    specs = family_specs(config, columns)
    if len(columns) != 190:
        raise ValueError(f"Expected the locked 190-column input contract, got {len(columns)}")
    tr = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
    va = frame.split.eq("validation") & frame.eligible & frame[TARGET].notna()
    te = frame.split.eq("test") & frame.eligible & frame[TARGET].notna()
    if not tr.any() or not va.any() or not te.any():
        raise ValueError("An eligible known-label split is empty")
    out = OUTPUT_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    all_predictions, score_table, fit_log = [], [], []
    ma4 = pd.to_numeric(frame.MA4, errors="coerce").to_numpy(dtype=float)
    for variant in ("baseline", "scale_0.75_1.25"):
        for split, mask in (("validation", va), ("test", te)):
            piece = frame.loc[mask, KEYS + [TARGET]].copy()
            piece["variant"], piece["split"] = variant, split
            piece["MA4"] = ma4[mask.to_numpy()]
            piece["RF"] = np.nan; piece["HGB"] = np.nan; piece["TabM"] = np.nan
            all_predictions.append(piece)
        fit_train = frame.loc[tr]
        fit_all = frame.loc[tr | va]
        val_x = frame.loc[va, columns]
        test_x = frame.loc[te, columns]
        if variant == "scale_0.75_1.25":
            train_x, train_y = augment_fit(fit_train, columns, SEED)
            all_x, all_y = augment_fit(fit_all, columns, SEED)
        else:
            train_x, train_y = fit_train[columns], fit_train[TARGET].astype(float)
            all_x, all_y = fit_all[columns], fit_all[TARGET].astype(float)
        val_preds, test_preds = {}, {}
        for family in ("RF", "HGB", "TabM"):
            family_config = {**config}
            if family == "TabM":
                params, epochs = specs[family]["params"], specs[family]["epochs"]
                val_model = estimator(family, params, family_config)
                val_model.fit(train_x, train_y, validation_frame=val_x,
                              validation_y=frame.loc[va, TARGET].to_numpy(dtype=float))
                val_preds[family] = np.maximum(0, val_model.predict(val_x))
                refit_epochs = val_model.best_epoch_
                test_model = estimator(family, params, family_config)
                test_model.fit(all_x, all_y, epochs=refit_epochs)
            else:
                model_params = specs[family]
                val_model = estimator(family, model_params, family_config)
                val_model.fit(train_x, train_y)
                val_preds[family] = np.maximum(0, val_model.predict(val_x))
                refit_epochs = None
                test_model = estimator(family, model_params, family_config)
                test_model.fit(all_x, all_y)
            test_preds[family] = np.maximum(0, test_model.predict(test_x))
            fit_log.append({"variant": variant, "model": family,
                "train_rows": len(train_x), "test_refit_rows": len(all_x),
                "augmentation_seed": SEED if variant != "baseline" else None,
                "tabm_validation_best_epoch": refit_epochs})
            if family == "TabM":
                joblib.dump(test_model, out / f"{variant}_{family}.joblib")
        for split, mask, predictions in (("validation", va, val_preds), ("test", te, test_preds)):
            for family in ("RF", "HGB", "TabM"):
                part = all_predictions[-2 if split == "validation" else -1]
                part.loc[:, family] = predictions[family]
            score_table.extend(score_rows(frame, {"MA4": ma4[mask.to_numpy()], **predictions}, variant, split, mask))
    predictions = pd.concat(all_predictions, ignore_index=True)
    # Compare all four families on a single cohort per split, common to both treatments.
    common_counts = {}
    for split in ("validation", "test"):
        group = predictions.loc[predictions.split.eq(split)]
        common = group.groupby(KEYS, sort=False).filter(lambda x: len(x) == 2 and x[["MA4", "RF", "HGB", "TabM"]].notna().all().all())
        common_counts[split] = int(len(common) // 2)
        if common.empty:
            raise ValueError(f"No common four-model cohort for {split}")
        for variant, part in common.groupby("variant"):
            for family in ("MA4", "RF", "HGB", "TabM"):
                actual = part[TARGET].to_numpy(dtype=float)
                pred = part[family].to_numpy(dtype=float)
                score_table.append({"variant": variant, "split": split, "model": family,
                                    "cohort": "common_all_models_both_treatments", **metrics(actual, pred)})
    scores = pd.DataFrame(score_table)
    csv_write(scores, out / "scores.csv")
    csv_write(predictions, out / "paired_predictions.csv")
    csv_write(pd.DataFrame(fit_log), out / "fit_log.csv")
    paired = []
    for split in ("validation", "test"):
        base = predictions.loc[(predictions.split.eq(split)) & predictions.variant.eq("baseline")]
        aug = predictions.loc[(predictions.split.eq(split)) & predictions.variant.eq("scale_0.75_1.25")]
        joined = aug.merge(base, on=KEYS + [TARGET], suffixes=("_aug", "_base"), validate="one_to_one")
        for family in ("MA4", "RF", "HGB", "TabM"):
            usable = joined[[f"{family}_aug", f"{family}_base"]].notna().all(axis=1)
            j = joined.loc[usable].copy()
            delta = np.abs(j[f"{family}_aug"] - j[TARGET]) - np.abs(j[f"{family}_base"] - j[TARGET])
            week = pd.DataFrame({"WeekStart": j.WeekStart, "delta": delta}).groupby("WeekStart").delta.agg(["sum", "count"])
            rng = np.random.default_rng(SEED + (0 if split == "validation" else 100))
            sample = rng.integers(0, len(week), size=(5000, len(week)))
            boot = week["sum"].to_numpy()[sample].sum(1) / week["count"].to_numpy()[sample].sum(1)
            paired.append({"split": split, "model": family, "n_sku_weeks": len(j), "delta_mae_aug_minus_base": float(delta.mean()),
                           "ci95_low": float(np.quantile(boot, .025)), "ci95_high": float(np.quantile(boot, .975))})
    csv_write(pd.DataFrame(paired), out / "paired_weekly_effects.csv")
    files = [FEATURES_PATH, HGB_PATH, RF_PATH, TABM_PATH, TABM_LOCK, Path(__file__)]
    manifest = {"status": "completed", "run_id": out.name, "source_run": str(FOUR),
        "feature_count": len(columns), "families": ["MA4", "RF", "HGB", "TabM"],
        "same_features_and_splits": True, "split_masks": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
        "common_all_model_cohort": common_counts,
        "augmentation": {"method": "one SKU-coherent synthetic copy, scale target and magnitude history only", "range": SCALE, "seed": SEED,
                         "fit_train_only_for_validation": True, "refit_train_plus_validation_for_test": True,
                         "validation_test_left_unchanged": True, "missing_targets_never_filled": True},
        "test_is_historical_previously_inspected": True, "elapsed_seconds": time.perf_counter() - started,
        "source_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in files}}
    json_write(out / "manifest.json", manifest)
    json_write(OUTPUT_ROOT / "four_model_latest.json", {"run_id": out.name, "run_dir": str(out)})
    print(json.dumps(manifest, indent=2), flush=True)
    print(scores.to_string(index=False), flush=True)
    print(pd.DataFrame(paired).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
