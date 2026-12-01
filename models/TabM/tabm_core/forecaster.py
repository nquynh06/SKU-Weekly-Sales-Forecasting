"""Recursive multi-step SKU-weekly forecaster for TabM."""
import math
from typing import List, Tuple
import numpy as np
import pandas as pd

from .model_tabm import predict_tabm


def forecast_next_days(
    bundle: dict,
    history_df: pd.DataFrame,
    feature_cols: List[str],
    forecast_days: int = 28,
    dataset_version: str = "D0",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n_weeks = max(1, int(math.ceil(forecast_days / 7.0)))
    hist = history_df.sort_values(["SKU_ID", "week_start"]).copy()
    last_week = hist["week_start"].max()

    sku_static = hist.groupby("SKU_ID", observed=True).last().reset_index()
    sku_first_week = hist.groupby("SKU_ID", observed=True)["week_start"].min().to_dict()
    qty_hist = {
        str(sku): list(grp["Quantity"].dropna().to_numpy(dtype=float)[-12:])
        for sku, grp in hist.groupby("SKU_ID", observed=True)
    }

    weekly_rows = []
    for step in range(1, n_weeks + 1):
        target_week = last_week + pd.Timedelta(days=7 * step)
        iso_w = int(target_week.isocalendar().week)
        batch_rows = []

        for _, row in sku_static.iterrows():
            sku = str(row["SKU_ID"])
            q = qty_hist.get(sku, [0.0])
            lag_1 = q[-1] if len(q) >= 1 else np.nan
            lag_2 = q[-2] if len(q) >= 2 else np.nan
            lag_3 = q[-3] if len(q) >= 3 else np.nan
            lag_4 = q[-4] if len(q) >= 4 else np.nan
            lag_8 = q[-8] if len(q) >= 8 else np.nan
            r4 = float(np.mean(q[-4:])) if len(q) >= 1 else 0.0
            r8 = float(np.mean(q[-8:])) if len(q) >= 1 else 0.0
            s4 = float(np.std(q[-4:], ddof=1)) if len(q) >= 2 else np.nan
            slope4 = (
                (-1.5 * lag_4 - 0.5 * lag_3 + 0.5 * lag_2 + 1.5 * lag_1) / 5.0
                if all(np.isfinite([lag_1, lag_2, lag_3, lag_4]))
                else np.nan
            )

            rec = {
                "SKU_ID": sku,
                "Forecast_Week": target_week,
                "lag_1": lag_1, "lag_2": lag_2, "lag_3": lag_3, "lag_4": lag_4, "lag_8": lag_8,
                "rolling_mean_4": r4, "rolling_mean_8": r8, "rolling_std_4": s4,
                "trend_slope_4": slope4,
                "diff_1_4": (lag_1 - lag_4) if (np.isfinite(lag_1) and np.isfinite(lag_4)) else np.nan,
                "ratio_1_4": (lag_1 / (r4 + 1.0)) if np.isfinite(lag_1) else np.nan,
                "month": int(target_week.month),
                "quarter": int((target_week.month - 1) // 3 + 1),
                "week_of_year": iso_w,
                "week_sin": float(np.sin(2.0 * np.pi * iso_w / 52.0)),
                "week_cos": float(np.cos(2.0 * np.pi * iso_w / 52.0)),
                "active_age_weeks": float((target_week - sku_first_week[sku]).days / 7.0),
            }
            for c in feature_cols:
                if c not in rec:
                    rec[c] = row[c] if c in row.index else np.nan
            batch_rows.append(rec)

        batch_df = pd.DataFrame(batch_rows)
        preds = predict_tabm(bundle, batch_df[feature_cols], device="cpu")
        batch_df["Predicted_Quantity"] = np.round(preds, 4)

        for sku, p_val in zip(batch_df["SKU_ID"], batch_df["Predicted_Quantity"]):
            qty_hist.setdefault(str(sku), []).append(float(p_val))
            weekly_rows.append({
                "SKU_ID": str(sku),
                "Forecast_Week": str(target_week.date()),
                "Actual_Quantity": np.nan,
                "Predicted_Quantity": float(p_val),
                "Model": "TabM",
                "Dataset_Version": dataset_version,
            })

    weekly_fc = pd.DataFrame(weekly_rows)
    full_weeks, rem_days = forecast_days // 7, forecast_days % 7
    sorted_weeks = sorted(weekly_fc["Forecast_Week"].unique())
    weights = {w: 1.0 for w in sorted_weeks[:full_weeks]}
    if rem_days > 0 and len(sorted_weeks) > full_weeks:
        weights[sorted_weeks[full_weeks]] = rem_days / 7.0

    weekly_fc["_w"] = weekly_fc["Forecast_Week"].map(weights).fillna(0.0)
    summary_fc = (
        weekly_fc.assign(Weighted_Qty=weekly_fc["Predicted_Quantity"] * weekly_fc["_w"])
        .groupby("SKU_ID", as_index=False)["Weighted_Qty"]
        .sum()
        .rename(columns={"Weighted_Qty": f"Forecast_Next_{forecast_days}d_Qty"})
    )
    summary_fc[f"Forecast_Next_{forecast_days}d_Qty"] = summary_fc[f"Forecast_Next_{forecast_days}d_Qty"].round(2)
    return weekly_fc.drop(columns=["_w"]), summary_fc
