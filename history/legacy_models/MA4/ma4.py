"""Evaluate a four-week moving average on the SKU-week ground truth."""

import argparse
from pathlib import Path

import pandas as pd


SPLITS = ("train", "validation", "test")
KEYS = ["SKU_ID", "WeekStart"]
TARGET = "WeeklyQuantity"
ROOT = Path(__file__).resolve().parents[2]


def predict_ma4(panel: pd.DataFrame) -> pd.DataFrame:
    """Forecast each target week using the four prior calendar weeks."""
    rows = panel.sort_values(KEYS).reset_index(drop=True)
    if rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any():
        raise ValueError("SKU-week keys must be present and unique")
    if rows.WeekStart.dt.dayofweek.ne(0).any():
        raise ValueError("WeekStart must be a Monday")
    week_gaps = rows.groupby("SKU_ID").WeekStart.diff().dropna()
    if week_gaps.ne(pd.Timedelta(weeks=1)).any():
        raise ValueError("Keep every calendar week in each SKU's history")
    rows["y_pred"] = rows.groupby("SKU_ID")[TARGET].transform(
        lambda quantities: quantities.shift(1).rolling(window=4, min_periods=4).mean()
    )
    return rows


def score_ma4(rows: pd.DataFrame) -> dict:
    labeled = rows[TARGET].notna()
    available = rows.y_pred.notna()
    scored = rows.loc[labeled & available]
    error = scored.y_pred - scored[TARGET]
    total_actual = scored[TARGET].sum()
    return {
        "sku_weeks": len(rows),
        "labeled_rows": int(labeled.sum()),
        "forecast_rows": int(available.sum()),
        "scored_rows": len(scored),
        "scored_coverage_pct": 100 * len(scored) / labeled.sum() if labeled.any() else None,
        "mae": float(error.abs().mean()) if len(scored) else None,
        "rmse": float(error.pow(2).mean() ** 0.5) if len(scored) else None,
        "wape_pct": float(100 * error.abs().sum() / total_actual) if total_actual else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/silver/legacy_lab/ground_truth_splits")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/tables/ma4")
    args = parser.parse_args()

    parts = []
    for split in SPLITS:
        rows = pd.read_csv(
            args.data_dir / f"{split}.csv",
            usecols=KEYS + [TARGET, "label_status"],
            dtype={"SKU_ID": "string", TARGET: "Int64"},
            parse_dates=["WeekStart"],
        )
        quantity = rows[TARGET]
        expected_status = pd.Series("unverified_no_sale", index=rows.index)
        expected_status.loc[quantity.gt(0)] = "observed_positive"
        expected_status.loc[quantity.eq(0)] = "verified_zero"
        if rows.empty or rows.label_status.isna().any() or rows[TARGET].lt(0).any():
            raise ValueError(f"{split}: missing rows or invalid labels")
        if not rows.label_status.eq(expected_status).all():
            raise ValueError(f"{split}: label_status does not match WeeklyQuantity")
        if parts and rows.WeekStart.min() - parts[-1].WeekStart.max() != pd.Timedelta(weeks=1):
            raise ValueError("Splits must be chronological, disjoint and consecutive")
        parts.append(rows.assign(split=split))

    forecasts = predict_ma4(pd.concat(parts, ignore_index=True))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    for split in ("validation", "test"):
        rows = forecasts.loc[forecasts.split.eq(split)]
        rows[KEYS + ["y_pred"]].to_csv(
            args.output_dir / f"predictions_{split}.csv", index=False, date_format="%Y-%m-%d"
        )
        metrics.append({"split": split, **score_ma4(rows)})
    summary = pd.DataFrame(metrics)
    summary.to_csv(args.output_dir / "metrics.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
