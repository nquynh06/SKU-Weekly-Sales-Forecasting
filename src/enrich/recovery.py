"""Masked-label recovery and forward cross-fitting for historical feature repair."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.workflow.features import HISTORY, KEYS, RAW, TARGET
from src.workflow.io import csv_write, json_write
from src.workflow.modeling import estimator, metrics
from src.workflow.research_features import GAP, INVENTORY, PEER, build_context

METHODS = ["global_median", "sku_median", "locf", "rolling13", "hierarchical_peer", "hgb"]
RECOVERY_INPUTS = RAW + HISTORY + GAP + PEER + INVENTORY
REPAIRED = [*[f"recovered_lag_{i}" for i in (1, 2, 3, 4)], "recovered_mean_8", "recovered_std_8", "repaired_fraction_13"]


class CausalRecovery:
    def __init__(self, config):
        self.config = config

    def fit(self, train):
        known = train.loc[train[TARGET].notna()]
        if known.empty:
            raise ValueError("Recovery requires known training labels")
        self.global_median = float(known[TARGET].median())
        self.sku_median = known.groupby("SKU_ID")[TARGET].median()
        self.fit_through = train.WeekStart.max()
        self.model = estimator("HGB", self.config["recovery_hgb"], self.config)
        self.model.fit(known[RECOVERY_INPUTS], known[TARGET])
        return self

    def predict(self, frame, method):
        if method not in METHODS:
            raise ValueError(f"Unknown recovery method {method}")
        if len(frame) and frame.WeekStart.min() <= self.fit_through:
            raise ValueError("Recovery predictions must be after the fitted training prefix")
        fallback = frame.SKU_ID.map(self.sku_median).astype(float).fillna(self.global_median)
        if method == "global_median":
            return np.full(len(frame), self.global_median)
        if method == "sku_median":
            return fallback.to_numpy()
        if method == "locf":
            return frame.last_observed_size.fillna(fallback).to_numpy()
        if method == "rolling13":
            return frame.mean_13.fillna(fallback).to_numpy()
        if method == "hierarchical_peer":
            peer = frame.subcategory_mean_1.fillna(frame.category_mean_1).fillna(fallback)
            weight = frame.known_13 / (frame.known_13 + 5)
            return (weight * frame.mean_13.fillna(peer) + (1 - weight) * peer).to_numpy()
        return np.maximum(0, self.model.predict(frame[RECOVERY_INPUTS]))


def make_mask(panel, split, config, pattern, seed):
    rng = np.random.default_rng(seed)
    # Mask selection knows the evaluation label only to select measurable rows;
    # the selected label is removed from every predictor's input history.
    scope = panel.split.eq(split)
    known = panel[TARGET].notna()
    mask = pd.Series(False, index=panel.index)
    if pattern == "points":
        indices = panel.index[scope & known].to_numpy()
        count = max(1, int(round(len(indices) * config["point_mask_rate"])))
        if len(indices):
            mask.loc[rng.choice(indices, min(count, len(indices)), replace=False)] = True
    elif pattern in ("blocks", "censored"):
        skus = panel.loc[scope, "SKU_ID"].unique()
        chosen = rng.choice(skus, max(1, int(len(skus) * config["masked_sku_fraction"])), replace=False)
        for sku in chosen:
            rows = panel.loc[scope & panel.SKU_ID.eq(sku)].sort_values("WeekStart")
            if rows.empty:
                continue
            length = min(config["block_length"], len(rows))
            offset = rng.integers(0, len(rows) - length + 1)
            mask.loc[rows.index[offset:offset + length]] = True
        mask &= known
    else:
        raise ValueError("Unknown masking protocol")
    return mask


def recovery_benchmark(panel_with_split, config, metadata, inventory, output):
    output.mkdir(parents=True, exist_ok=True)
    base_panel = panel_with_split[KEYS + [TARGET, "label_status"]]
    original = build_context(base_panel, config, metadata, inventory)
    recovery = CausalRecovery(config).fit(original.loc[original.split.eq("train")])
    results, predictions = [], []
    selected = {}
    # Lock the method on Validation before computing the masked Test results.
    for split in ("validation", "test"):
        for pattern in ("points", "blocks", "censored"):
            for seed in config["mask_seeds"]:
                print(f"  recovery {split}/{pattern}/seed={seed}", flush=True)
                mask = make_mask(original, split, config, pattern, seed)
                masked = base_panel.copy()
                masked.loc[mask, TARGET] = np.nan
                masked.loc[mask, "label_status"] = "masked_for_evaluation"
                context = build_context(masked, config, metadata, inventory)
                chosen = context.loc[mask]
                truth = original.loc[mask, TARGET].to_numpy()
                row = original.loc[mask, KEYS].copy()
                row["actual"] = truth
                row["split"], row["pattern"], row["seed"] = split, pattern, seed
                # Synthetic partial censoring is known by experimental design,
                # not asserted for any naturally absent SKU-week.
                if pattern == "censored":
                    observed = np.floor(truth * np.random.default_rng(seed + 11).uniform(.1, .7, len(truth)))
                    row["censored_observation"] = observed
                    row["uncorrected"] = observed
                    results.append({"split": split, "pattern": pattern, "seed": seed, "method": "uncorrected",
                                    **metrics(truth, observed)})
                for method in METHODS:
                    pred = recovery.predict(chosen, method)
                    if pattern == "censored":
                        pred = np.maximum(pred, row.censored_observation.to_numpy())
                    row[method] = pred
                    results.append({"split": split, "pattern": pattern, "seed": seed, "method": method,
                                    **metrics(truth, pred)})
                predictions.append(row)
        if split == "validation":
            table = pd.DataFrame(results)
            # Equal weighting across point and block scenarios, then seeds;
            # censoring is a separate task and does not choose the fill method.
            scores = table.loc[table.pattern.isin(["points", "blocks"])].groupby("method").mae.mean()
            selected = {"method": str(scores.idxmin()), "selection": "mean Validation MAE across point/block masks and seeds",
                        "scores": scores.to_dict(), "test_used_for_selection": False,
                        "train_fit_through": str(recovery.fit_through.date()),
                        "scope": "Only originally known labels can be measured; natural missing-label truth remains unknown"}
            json_write(output / "locked_recovery.json", selected)
    details = pd.DataFrame(results)
    csv_write(details, output / "metrics_by_seed.csv")
    summary = details.groupby(["split", "pattern", "method"], as_index=False).agg(
        mean_mae=("mae", "mean"), sd_mae=("mae", "std"), mean_rmse=("rmse", "mean"),
        mean_wape_pct=("wape_pct", "mean"), total_scored=("n", "sum"))
    csv_write(summary, output / "summary.csv")
    csv_write(pd.concat(predictions, ignore_index=True), output / "masked_predictions.csv")
    return selected, recovery, summary


def repair_history(frame, method, config, output):
    """Forward cross-fit estimates for Train; freeze Train recovery for later data.

    Estimated targets are used only to construct extra lag features. They are
    never supervised labels, never counted as newly verified observations.
    """
    train_weeks = sorted(frame.loc[frame.split.eq("train"), "WeekStart"].unique())
    estimates = pd.Series(np.nan, index=frame.index)
    folds = []
    step = config["prefix_block_weeks"]
    for start in range(0, len(train_weeks), step):
        dates = train_weeks[start:start + step]
        block = frame.WeekStart.isin(dates)
        prefix = frame.loc[frame.WeekStart.lt(dates[0])]
        if start < config["prefix_warmup_weeks"] or prefix[TARGET].count() < 20:
            # No fitted model may see labels from its own forecast block.
            for date in dates:
                prior = frame.loc[frame.WeekStart.lt(date), TARGET].dropna()
                current = frame.WeekStart.eq(date)
                fallback = prior.median() if len(prior) else np.nan
                estimates.loc[current] = frame.loc[current, "mean_13"].fillna(fallback)
            folds.append({"start": str(pd.Timestamp(dates[0]).date()), "method": "past_only_warmup", "fit_through": None})
        else:
            fitted = CausalRecovery(config).fit(prefix)
            estimates.loc[block] = fitted.predict(frame.loc[block], method)
            folds.append({"start": str(pd.Timestamp(dates[0]).date()), "method": method,
                          "fit_through": str(fitted.fit_through.date())})
    frozen = CausalRecovery(config).fit(frame.loc[frame.split.eq("train")])
    later = ~frame.split.eq("train")
    estimates.loc[later] = frozen.predict(frame.loc[later], method)
    # Filling before the first known historical sale would invent a lifecycle.
    may_repair = frame[TARGET].isna() & frame.has_prior_observed.eq(1) & estimates.notna()
    filled = frame[TARGET].copy()
    filled.loc[may_repair] = estimates.loc[may_repair]
    repaired = frame.copy()
    repaired["history_estimate"] = filled
    repaired["history_was_repaired"] = may_repair
    grouped = repaired.groupby("SKU_ID", sort=False)
    for lag in (1, 2, 3, 4):
        repaired[f"recovered_lag_{lag}"] = grouped.history_estimate.shift(lag)
    repaired["recovered_mean_8"] = grouped.history_estimate.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    repaired["recovered_std_8"] = grouped.history_estimate.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std(ddof=0))
    repaired["repaired_fraction_13"] = grouped.history_was_repaired.transform(lambda s: s.astype(float).shift(1).rolling(13, min_periods=1).mean())
    pd.testing.assert_series_equal(repaired[TARGET], frame[TARGET])
    json_write(output / "forward_crossfit_folds.json", folds)
    csv_write(repaired.loc[may_repair, KEYS + [TARGET, "history_estimate", "split"]], output / "history_estimates_NOT_GROUND_TRUTH.csv")
    scope = ~frame.split.eq("future")
    quality = pd.DataFrame([
        {"stage": "original_labels", "known": int(frame.loc[scope, TARGET].notna().sum()), "rows": int(scope.sum()), "meaning": "verified label availability"},
        {"stage": "estimated_history", "known": int(filled.loc[scope].notna().sum()), "rows": int(scope.sum()), "meaning": "history input availability only, includes estimates"}])
    csv_write(quality, output / "availability_before_after.csv")
    return repaired, frozen
