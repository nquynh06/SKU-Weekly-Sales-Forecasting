"""Strictly causal feature engineering for TabM SKU-Weekly Forecasting (zero leakage)."""
from typing import List, Tuple
import numpy as np
import pandas as pd

CATEGORICAL_CANDIDATES = ["SKU_ID", "CategoryName", "SubcategoryName", "BrandName", "BrandID", "SubcategoryID"]
NUMERIC_EXTRA_CANDIDATES = [
    "avg_selling_price",
    "avg_unit_cost",
    "regular_price",
    "discount_rate",
    "promo_flag",
]


def build_causal_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    """Build causal features using only information <= t-1 for target at week t."""
    out = df.sort_values(["SKU_ID", "week_start"]).copy()
    grp = out.groupby("SKU_ID", sort=False)["Quantity"]

    for lag in (1, 2, 3, 4, 8):
        out[f"lag_{lag}"] = grp.shift(lag)

    shifted = grp.shift(1)
    out["rolling_mean_4"] = shifted.groupby(out["SKU_ID"]).transform(lambda s: s.rolling(4, min_periods=1).mean())
    out["rolling_mean_8"] = shifted.groupby(out["SKU_ID"]).transform(lambda s: s.rolling(8, min_periods=1).mean())
    out["rolling_std_4"] = shifted.groupby(out["SKU_ID"]).transform(lambda s: s.rolling(4, min_periods=2).std())

    out["trend_slope_4"] = (
        -1.5 * out["lag_4"] - 0.5 * out["lag_3"] + 0.5 * out["lag_2"] + 1.5 * out["lag_1"]
    ) / 5.0
    out["diff_1_4"] = out["lag_1"] - out["lag_4"]
    out["ratio_1_4"] = out["lag_1"] / (out["rolling_mean_4"].fillna(0.0) + 1.0)

    iso_week = out["week_start"].dt.isocalendar().week.astype(int)
    out["month"] = out["week_start"].dt.month.astype(int)
    out["quarter"] = out["week_start"].dt.quarter.astype(int)
    out["week_of_year"] = iso_week
    out["week_sin"] = np.sin(2.0 * np.pi * iso_week / 52.0)
    out["week_cos"] = np.cos(2.0 * np.pi * iso_week / 52.0)

    first_week = out.groupby("SKU_ID")["week_start"].transform("min")
    out["active_age_weeks"] = ((out["week_start"] - first_week).dt.days / 7.0).astype(float)

    num_features = [
        "lag_1", "lag_2", "lag_3", "lag_4", "lag_8",
        "rolling_mean_4", "rolling_mean_8", "rolling_std_4",
        "trend_slope_4", "diff_1_4", "ratio_1_4",
        "month", "quarter", "week_of_year", "week_sin", "week_cos",
        "active_age_weeks",
    ]

    for col in NUMERIC_EXTRA_CANDIDATES:
        if col in out.columns:
            if col == "promo_flag":
                out["promo_flag_num"] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
                num_features.append("promo_flag_num")
            else:
                lag_col = f"{col}_lag1"
                out[lag_col] = out.groupby("SKU_ID", sort=False)[col].shift(1)
                num_features.append(lag_col)

    cat_features = []
    for col in CATEGORICAL_CANDIDATES:
        if col in out.columns:
            out[col] = out[col].astype(str).fillna("UNKNOWN")
            cat_features.append(col)

    feature_cols = num_features + cat_features
    assert "Quantity" not in feature_cols, "Data leakage: Quantity found in feature_cols!"
    return out, feature_cols, num_features, cat_features


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    gap_weeks: int = 0,
    min_history_weeks: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Chronological Train / Validation / Test split by sorted week_start (no shuffle)."""
    valid = df.dropna(subset=["Quantity", "lag_1"]).copy()
    weeks = np.sort(valid["week_start"].unique())
    if len(weeks) < min_history_weeks + 6:
        raise ValueError(f"Not enough weeks ({len(weeks)}) for Train/Val/Test split.")

    warmup = min(min_history_weeks, max(0, len(weeks) - 10))
    usable = weeks[warmup:]
    n_w = len(usable)

    n_train = max(3, int(round(n_w * train_ratio)))
    n_val = max(2, int(round(n_w * val_ratio)))
    if n_train + n_val + 2 * gap_weeks >= n_w:
        gap_weeks = 0
        n_train = max(3, int(n_w * 0.65))
        n_val = max(2, int(n_w * 0.15))

    train_weeks = usable[:n_train]
    val_start = n_train + gap_weeks
    val_weeks = usable[val_start : val_start + n_val]
    test_start = val_start + n_val + gap_weeks
    test_weeks = usable[test_start:]

    train_df = valid[valid["week_start"].isin(train_weeks)].copy()
    val_df = valid[valid["week_start"].isin(val_weeks)].copy()
    test_df = valid[valid["week_start"].isin(test_weeks)].copy()

    train_skus = set(train_df["SKU_ID"].unique())
    val_df = val_df[val_df["SKU_ID"].isin(train_skus)].copy()
    test_df = test_df[test_df["SKU_ID"].isin(train_skus)].copy()

    assert set(train_df["week_start"]).isdisjoint(set(val_df["week_start"]))
    assert set(val_df["week_start"]).isdisjoint(set(test_df["week_start"]))
    assert train_df["week_start"].max() < val_df["week_start"].min() < test_df["week_start"].min()

    split_info = {
        "train_period": f"{pd.Timestamp(train_weeks[0]).date()}..{pd.Timestamp(train_weeks[-1]).date()}",
        "val_period": f"{pd.Timestamp(val_weeks[0]).date()}..{pd.Timestamp(val_weeks[-1]).date()}",
        "test_period": f"{pd.Timestamp(test_weeks[0]).date()}..{pd.Timestamp(test_weeks[-1]).date()}",
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
    }
    return train_df, val_df, test_df, split_info
