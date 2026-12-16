"""Target-indexed H=1 features. No target-week metadata is an input feature."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["SKU_ID", "WeekStart"]
TARGET = "WeeklyQuantity"
RAW = ["lag_1", "lag_2", "lag_3", "lag_4", "week_sin", "week_cos", "month"]
HISTORY = ["mean_8", "std_8", "mean_13", "known_13", "trend_4", "zero_fraction_8"]


def validate_panel(panel: pd.DataFrame) -> None:
    if panel.empty or panel[KEYS].isna().any().any() or panel.duplicated(KEYS).any():
        raise ValueError("Empty panel, missing or duplicate SKU-week key")
    if panel.WeekStart.dt.dayofweek.ne(0).any():
        raise ValueError("WeekStart must be Monday")
    if panel[TARGET].dropna().lt(0).any() or not np.isfinite(panel[TARGET].dropna().astype(float)).all():
        raise ValueError("Labels must be finite, nonnegative or unknown")
    gaps = panel.sort_values(KEYS).groupby("SKU_ID").WeekStart.diff().dropna()
    if gaps.ne(pd.Timedelta(weeks=1)).any():
        raise ValueError("Calendar gaps: preserve unknown weeks before calculating lags")


def build_features(panel: pd.DataFrame, train_end, validation_end) -> pd.DataFrame:
    validate_panel(panel)
    if not pd.Timestamp(train_end) < pd.Timestamp(validation_end):
        raise ValueError("train_end must precede validation_end")
    df = panel.sort_values(KEYS).reset_index(drop=True).copy()
    df[TARGET] = df[TARGET].astype(float)
    group = df.groupby("SKU_ID", sort=False)[TARGET]
    for lag in (1, 2, 3, 4):
        df[f"lag_{lag}"] = group.shift(lag)
    for window in (8, 13):
        df[f"mean_{window}"] = group.transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    df["std_8"] = group.transform(lambda s: s.shift(1).rolling(8, min_periods=2).std(ddof=0))
    df["known_13"] = group.transform(lambda s: s.shift(1).rolling(13, min_periods=1).count()).fillna(0)
    df["zero_fraction_8"] = group.transform(
        lambda s: s.eq(0).astype(float).where(s.notna()).shift(1).rolling(8, min_periods=1).mean())
    df["trend_4"] = df.lag_1 - df.lag_4
    week = df.WeekStart.dt.isocalendar().week.astype(float)
    df["week_sin"] = np.sin(2 * np.pi * week / 52.1775)
    df["week_cos"] = np.cos(2 * np.pi * week / 52.1775)
    df["month"] = df.WeekStart.dt.month.astype(float)
    # Strict baseline: exactly the four prior calendar weeks, never skip unknowns.
    df["MA4"] = df[[f"lag_{i}" for i in range(1, 5)]].mean(axis=1).where(
        df[[f"lag_{i}" for i in range(1, 5)]].notna().all(axis=1))
    df["eligible"] = df.known_13.ge(1)
    df["OriginWeek"] = df.WeekStart - pd.Timedelta(weeks=1)
    df["split"] = np.select([df.WeekStart.le(pd.Timestamp(train_end)),
                             df.WeekStart.le(pd.Timestamp(validation_end))],
                            ["train", "validation"], default="test")
    if set(df.split) != {"train", "validation", "test"}:
        raise ValueError("The study interval must include nonempty train, validation and test")
    return df


def validate_inference_panel(panel: pd.DataFrame, bundle: dict) -> None:
    validate_panel(panel)
    if panel.WeekStart.max() <= pd.Timestamp(bundle["fit_through"]):
        raise ValueError("Inference target must be later than the saved model's fit_through")
