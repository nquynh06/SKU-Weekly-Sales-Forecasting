"""Same cohorts, time boundaries, candidates and metrics for RAW vs enriched."""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.workflow.features import KEYS, RAW, TARGET
from src.workflow.io import csv_write, json_write
from src.enrich.augmentation import augment_sales_training, SALES_SCALE_POLICY


def metrics(actual, prediction):
    a, p = np.asarray(actual, dtype=float), np.asarray(prediction, dtype=float)
    if not len(a):
        return {"n": 0, "mae": None, "rmse": None, "wape_pct": None, "bias": None}
    if not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("Scoring needs finite paired observations")
    error = p - a
    return {"n": len(a), "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error ** 2).mean())),
            "wape_pct": float(100 * np.abs(error).sum() / np.abs(a).sum()) if np.abs(a).sum() else None,
            "bias": float(error.mean())}


def estimator(family, params, config):
    if family == "TabM":
        from .tabm_adapter import OfficialTabMRegressor, tabm_settings
        settings = tabm_settings(config)
        return OfficialTabMRegressor(params, config["seed"], config["threads"], settings["device"], settings["predict_batch_size"])
    if family == "RF":
        regressor = RandomForestRegressor(**params, random_state=config["seed"], n_jobs=config["threads"])
    else:
        # Disable random validation early-stopping for chronological forecasting.
        regressor = HistGradientBoostingRegressor(**params, random_state=config["seed"], early_stopping=False)
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), regressor)


def model_families(config):
    from .tabm_adapter import tabm_settings
    families = [("RF", config["rf_candidates"]), ("HGB", config["hgb_candidates"])]
    settings = tabm_settings(config)
    if settings["enabled"]:
        families.append(("TabM", settings["candidates"]))
    return families


def evaluate(predictions: pd.DataFrame, names, split):
    df = predictions.loc[predictions.split.eq(split)]
    labeled = df[TARGET].notna()
    common = labeled & np.isfinite(df[names]).all(axis=1)
    rows = []
    for name in names:
        own = labeled & np.isfinite(df[name])
        for cohort, mask in [("own", own), ("common", common)]:
            rows.append({"model": name, "split": split, "cohort": cohort,
                         "labeled_rows": int(labeled.sum()), "predicted_label_rows": int(own.sum()),
                         "prediction_coverage": float(own.sum() / labeled.sum()) if labeled.sum() else 0,
                         **metrics(df.loc[mask, TARGET], df.loc[mask, name])})
    return rows


def train_compare(frame, enricher, config, output):
    output.mkdir(parents=True, exist_ok=True)
    fit_mask = frame.split.eq("train") & frame[TARGET].notna() & frame.eligible
    val_mask = frame.split.eq("validation") & frame[TARGET].notna() & frame.eligible
    if not fit_mask.any() or not val_mask.any():
        raise ValueError("No known eligible training or validation labels")
    all_pred = frame[KEYS + [TARGET, "label_status", "split", "eligible", "MA4"]].copy()
    from src.workflow.contracts import shared_input_contract
    shared_input_contract(frame, {"RAW": RAW, "ENRICHED": RAW + enricher.columns}, output / "shared_input_contract.json")
    families = model_families(config)
    search, locked, bundles = [], {}, {}
    # Validation only. Test values are never accessed here.
    for variant, columns in [("RAW", RAW), ("ENRICHED", RAW + enricher.columns)]:
        for family, candidates in families:
            name = f"{family}_{variant}"
            valid_predictions = []
            epochs = []
            for i, params in enumerate(candidates):
                start = time.perf_counter()
                model = estimator(family, params, config)
                fit_x, fit_y = augment_sales_training(frame.loc[fit_mask], columns, target=TARGET,
                    seed=config["seed"])
                if family == "TabM":
                    model.fit(fit_x, fit_y,
                              validation_frame=frame.loc[val_mask, columns], validation_y=frame.loc[val_mask, TARGET])
                    json_write(output / f"{name}_candidate_{i}_history.json", model.history_)
                    epochs.append(model.best_epoch_)
                else:
                    model.fit(fit_x, fit_y)
                pred = np.maximum(0, model.predict(frame.loc[val_mask, columns]))
                score = metrics(frame.loc[val_mask, TARGET], pred)
                search.append({"model": name, "candidate": i, "params": params,
                               "augmentation": SALES_SCALE_POLICY["name"], **score,
                               "best_epoch": model.best_epoch_ if family == "TabM" else None,
                               "fit_seconds": time.perf_counter() - start})
                valid_predictions.append((score["mae"], i, pred))
                print(f"  {name} candidate {i}: validation MAE={score['mae']:.4f}", flush=True)
            _, selected, chosen_pred = min(valid_predictions, key=lambda v: (v[0], v[1]))
            locked[name] = {"params": candidates[selected], "features": columns, "selection_metric": "validation MAE"}
            if family == "TabM":
                locked[name]["refit_epochs"] = epochs[selected]
            all_pred[name] = np.nan
            all_pred.loc[val_mask, name] = chosen_pred
    json_write(output / "validation_search.json", search)
    # Lock champion on the same eligible validation rows as the fitted models.
    champion_scores = {}
    for name in locked:
        champion_scores[name] = metrics(all_pred.loc[val_mask, TARGET], all_pred.loc[val_mask, name])["mae"]
    champion = min(champion_scores, key=lambda name: (champion_scores[name], name))
    json_write(output / "locked_selection.json", {"models": locked, "champion": champion,
        "validation_mae": champion_scores, "test_used_for_selection": False,
        "enrichment_fit_split": "train", "refit": "train+validation; enrichment remains frozen",
        "training_augmentation": SALES_SCALE_POLICY})
    refit = frame.split.isin(["train", "validation"]) & frame[TARGET].notna() & frame.eligible
    test_predict = frame.split.eq("test") & frame.eligible
    for name, specification in locked.items():
        family = name.split("_")[0]
        columns = specification["features"]
        model = estimator(family, specification["params"], config)
        fit_x, fit_y = augment_sales_training(frame.loc[refit], columns, target=TARGET,
            seed=config["seed"])
        if family == "TabM":
            model.fit(fit_x, fit_y, epochs=specification["refit_epochs"])
        else:
            model.fit(fit_x, fit_y)
        if test_predict.any():
            all_pred.loc[test_predict, name] = np.maximum(0, model.predict(frame.loc[test_predict, columns]))
        bundle = {"model": model, "features": columns, "enricher": enricher, "name": name,
                  "fit_through": str(frame.loc[refit, "WeekStart"].max().date()),
                  "sku_universe": sorted(frame.SKU_ID.unique().tolist()),
                  "config": config, "target": "gross_completed_sales_quantity", "horizon": 1,
                  "training_augmentation": SALES_SCALE_POLICY}
        joblib.dump(bundle, output / f"{name}.joblib")
        reloaded = joblib.load(output / f"{name}.joblib")
        if test_predict.any():
            np.testing.assert_allclose(all_pred.loc[test_predict, name],
                np.maximum(0, reloaded["model"].predict(frame.loc[test_predict, columns])), atol=1e-10)
        bundles[name] = bundle
    json_write(output / "champion.json", {"name": champion, "path": f"{champion}.joblib", "selected_on": "validation"})
    names = ["MA4", *locked]
    rows = evaluate(all_pred, names, "validation") + evaluate(all_pred, names, "test")
    summary = pd.DataFrame(rows)
    csv_write(summary, output / "comparison.csv")
    test = all_pred.loc[all_pred.split.eq("test")].copy()
    common = test[TARGET].notna() & np.isfinite(test[names]).all(axis=1)
    weekly, bysku = [], []
    for key, block in test.loc[common].groupby("WeekStart"):
        for name in names:
            weekly.append({"WeekStart": key, "model": name, **metrics(block[TARGET], block[name])})
    for sku, block in test.loc[common].groupby("SKU_ID"):
        for name in names:
            bysku.append({"SKU_ID": sku, "model": name, **metrics(block[TARGET], block[name])})
    csv_write(pd.DataFrame(weekly), output / "metrics_by_week.csv")
    csv_write(pd.DataFrame(bysku), output / "metrics_by_sku.csv")
    csv_write(all_pred.loc[~all_pred.split.eq("train")], output / "predictions.csv")
    # Paired weekly bootstrap preserves within-week cross-SKU dependence.
    rng = np.random.default_rng(config["seed"])
    effects = []
    for family, _ in families:
        block = test.loc[common].copy()
        block["delta"] = abs(block[f"{family}_ENRICHED"] - block[TARGET]) - abs(block[f"{family}_RAW"] - block[TARGET])
        groups = block.groupby("WeekStart").delta.agg(["sum", "count"])
        if not len(groups):
            effects.append({"family": family, "common_rows": 0, "delta_mae": None})
            continue
        picks = rng.integers(0, len(groups), size=(1000, len(groups)))
        boot = groups["sum"].to_numpy()[picks].sum(axis=1) / groups["count"].to_numpy()[picks].sum(axis=1)
        effects.append({"family": family, "common_rows": len(block), "delta_mae": block.delta.mean(),
                        "ci95_low": np.quantile(boot, .025), "ci95_high": np.quantile(boot, .975),
                        "interpretation": "negative favors enrichment; weekly paired bootstrap"})
    csv_write(pd.DataFrame(effects), output / "enrichment_effect.csv")
    errors = test.loc[test[TARGET].notna() & test[champion].notna(), KEYS + [TARGET, champion]].copy()
    errors["absolute_error"] = abs(errors[champion] - errors[TARGET])
    csv_write(errors.sort_values("absolute_error", ascending=False).head(100), output / "largest_errors.csv")
    return all_pred, summary, bundles[champion]
