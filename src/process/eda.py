"""Export business-oriented EDA and experiment figures without filling labels."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.workflow.io import csv_write


def make_eda(panel, sales, quality, output):
    output.mkdir(parents=True, exist_ok=True)
    observations = []
    def save(name, title, insight):
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output / f"{name}.png", dpi=140)
        plt.close()
        observations.append({"figure": f"{name}.png", "business_interpretation": insight})

    weekly = panel.groupby("WeekStart").WeeklyQuantity.agg(observed_units=lambda s: s.sum(min_count=1), known="count", rows="size")
    plt.figure(figsize=(10, 4)); weekly.observed_units.plot()
    save("01_weekly_units", "Observed completed units by week", "Trend supports weekly replenishment planning; unknown SKU-week quantities are excluded.")
    plt.figure(figsize=(10, 4)); (weekly.known / weekly.rows).plot(ylim=(0, 1))
    save("02_label_coverage", "Verified label coverage by week", "Coverage changes affect the population measured by forecasting error; missing labels are not zero sales.")
    total = panel.groupby("SKU_ID").WeeklyQuantity.sum(min_count=1).sort_values(ascending=False)
    plt.figure(figsize=(10, 4)); total.head(15).sort_values().plot.barh()
    save("03_top_skus", "Top 15 SKUs: observed gross units", "Concentrated sales motivate per-SKU error analysis and prioritizing high-volume items.")
    plt.figure(figsize=(8, 4)); panel.WeeklyQuantity.dropna().plot.hist(bins=50, logy=True)
    save("04_quantity_distribution", "SKU-week quantity distribution (log count)", "Large observations can dominate RMSE; inspect them before deleting plausible peaks.")
    month = panel.assign(month=panel.WeekStart.dt.month).groupby("month").WeeklyQuantity.mean()
    plt.figure(figsize=(8, 4)); month.plot.bar()
    save("05_monthly_seasonality", "Mean observed quantity by calendar month", "Calendar differences suggest cyclical features; association does not prove a holiday effect.")
    missing = sales.isna().mean().sort_values(ascending=False).head(12)
    plt.figure(figsize=(10, 4)); missing.sort_values().plot.barh()
    save("06_transaction_missing", "Missing-field rates in cleaned transactions", "Optional costs and promotion keys need separate business rules; required fields are checked independently.")
    plt.figure(figsize=(10, 4)); quality.loc[quality.score.notna()].groupby(["layer", "dimension"]).score.mean().unstack(0).plot.bar(ax=plt.gca(), ylim=(0, 1.05))
    save("07_quality_versions", "Mean rule scores by layer (inspect denominators)", "Only identical rules at identical grain support a before/after claim; unavailable dimensions are not scored as perfect.")
    csv_write(pd.DataFrame(observations), output / "interpretations.csv")


def experiment_plots(frame, comparison, predictions, champion, output):
    plt.figure(figsize=(9, 4))
    comparison.loc[comparison.split.eq("test") & comparison.cohort.eq("common")].set_index("model").mae.plot.bar()
    plt.ylabel("MAE (units)"); plt.title("Same SKU-week test cohort"); plt.tight_layout()
    plt.savefig(output / "08_test_comparison.png", dpi=140); plt.close()
    sample = frame.loc[frame.split.eq("train") & frame.eligible].sample(min(4000, int((frame.split.eq("train") & frame.eligible).sum())), random_state=317)
    plt.figure(figsize=(8, 5)); plt.scatter(sample.mean_13, sample.std_8, c=sample.cluster, s=5, alpha=.5)
    plt.xlabel("Prior 13-week mean"); plt.ylabel("Prior 8-week std"); plt.title("Training history clusters")
    plt.tight_layout(); plt.savefig(output / "09_clusters.png", dpi=140); plt.close()
    test = predictions.loc[predictions.split.eq("test") & predictions.WeeklyQuantity.notna() & predictions[champion].notna()]
    plt.figure(figsize=(8, 5)); plt.scatter(test.WeeklyQuantity, test[champion], s=3, alpha=.2)
    plt.xlabel("Observed units"); plt.ylabel("Predicted units"); plt.title(champion)
    plt.tight_layout(); plt.savefig(output / "10_actual_prediction.png", dpi=140); plt.close()
