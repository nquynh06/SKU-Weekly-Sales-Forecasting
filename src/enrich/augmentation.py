"""Train-only, SKU-coherent magnitude augmentation for weekly sales forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd

SCALE_COLUMNS = (
    "lag_1", "lag_2", "lag_3", "lag_4", "mean_8", "std_8", "mean_13", "trend_4",
    "positive_mean_13", "positive_std_13", "observed_units_per_calendar_week_13",
    "last_positive_size", "last_observed_size", "category_mean_1", "brand_mean_1",
    "subcategory_mean_1", "recovered_lag_1", "recovered_lag_2", "recovered_lag_3",
    "recovered_lag_4", "recovered_mean_8", "recovered_std_8",
)
SALES_SCALE_POLICY = {
    "name": "sku_coherent_sales_scale_v1", "range": [0.75, 1.25],
    "synthetic_copies_per_fit_row": 1, "seed_policy": "use the configured model seed; reference run used 317",
    "scaled": "observed target and magnitude-valued sales/peer history features",
    "unchanged": "calendar, catalog, inventory, ratios, missingness and validation/test rows",
    "unknown_targets_imputed": False,
}


def augment_sales_training(frame: pd.DataFrame, features: list[str], *, target: str = "WeeklyQuantity",
                           seed: int = 317, low: float = 0.75, high: float = 1.25):
    """Return original + one synthetic SKU-scaled copy of known training rows.

    Only level-valued sales/peer inputs and the target are scaled. Dates,
    categories, inventory, ratios, missingness indicators and all held-out data
    remain untouched. This never imputes or relabels naturally unknown targets.
    """
    if frame.empty or frame[target].isna().any():
        raise ValueError("Augmentation accepts only non-empty rows with known training targets")
    if not 0 < low < high:
        raise ValueError("Expected a positive increasing scale interval")
    x = frame[features].copy()
    y = frame[target].astype(float).reset_index(drop=True)
    if not np.isfinite(y.to_numpy()).all() or y.lt(0).any():
        raise ValueError("Sales targets must be finite and non-negative")
    rng = np.random.default_rng(seed)
    sku_ids = frame.SKU_ID.astype(str)
    factors = {sku: float(rng.uniform(low, high)) for sku in sku_ids.unique()}
    scale = sku_ids.map(factors).to_numpy(dtype=float)
    synthetic = x.copy()
    for column in SCALE_COLUMNS:
        if column in features:
            synthetic[column] = synthetic[column].to_numpy(dtype=float) * scale
    augmented_x = pd.concat([x.reset_index(drop=True), synthetic.reset_index(drop=True)], ignore_index=True)
    augmented_y = pd.concat([y, pd.Series(y.to_numpy() * scale)], ignore_index=True)
    return augmented_x, augmented_y
