"""Comparable raw inputs, row cohorts and labels shared by RF/HGB/TabM."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.workflow.features import KEYS, TARGET
from src.workflow.io import json_write


def fingerprint(frame, columns):
    canonical = frame[columns].copy()
    for column in canonical:
        if column == "WeekStart":
            canonical[column] = pd.to_datetime(canonical[column]).dt.strftime("%Y-%m-%d").astype("string")
        elif column == "SKU_ID":
            canonical[column] = canonical[column].astype("string")
        else:
            canonical[column] = canonical[column].astype("float64")
    return hashlib.sha256(pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes()).hexdigest()


def shared_input_contract(frame, feature_sets, path=None):
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Shared model input has invalid or duplicate keys")
    if TARGET in set(c for values in feature_sets.values() for c in values):
        raise ValueError("Target cannot be a feature")
    result = {"schema": "SKU_ID,WeekStart,WeeklyQuantity,label_status,split,eligible + named features",
              "horizon": 1, "unknown_target_policy": "retain NA; never impute supervised labels",
              "fit_policy": "known labels and origin eligibility; same mask for RF/HGB/TabM",
              "baseline": "MA4 uses the same calendar and labels; requires all four prior quantities",
              "variants": {}}
    for variant, columns in feature_sets.items():
        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate feature names: {variant}")
        item = {"features": list(columns), "splits": {}}
        for split in ("train", "validation", "test"):
            grid = frame.loc[frame.split.eq(split)]
            scored = grid.loc[grid.eligible & grid[TARGET].notna()]
            if scored.empty:
                raise ValueError(f"No shared labeled eligible rows for {split}")
            evidence = {"grid_rows": len(grid), "labeled_eligible_rows": len(scored),
                        "first_week": str(grid.WeekStart.min().date()), "last_week": str(grid.WeekStart.max().date()),
                        "keys_sha256": fingerprint(scored, KEYS), "labels_sha256": fingerprint(scored, KEYS + [TARGET]),
                        "features_sha256": fingerprint(scored, columns)}
            # Each adapter receives these same rows and ordered columns before
            # its train-fitted preprocessing, regardless of model architecture.
            item["splits"][split] = {"RF": evidence.copy(), "HGB": evidence.copy(), "TabM": evidence.copy()}
        result["variants"][variant] = item
    if path:
        json_write(path, result)
    return result


def check_input_contract(contract):
    for name, variant in contract["variants"].items():
        for split, models in variant["splits"].items():
            if set(models) != {"RF", "HGB", "TabM"} or models["RF"] != models["HGB"] or models["RF"] != models["TabM"]:
                raise AssertionError(f"Different model inputs for {name}/{split}")
    return True
