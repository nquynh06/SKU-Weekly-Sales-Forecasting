"""Headless-safe matplotlib visualizations for TabM pipeline outputs."""
from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_diagnostic_plots(
    test_pred_df: pd.DataFrame,
    future_weekly_df: pd.DataFrame,
    history: List[dict],
    output_dir: Path,
    dataset_version: str = "D0",
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weekly Total Actual vs TabM Predicted
    agg = (
        test_pred_df.groupby("Forecast_Week", as_index=False)[["Actual_Quantity", "Predicted_Quantity"]]
        .sum()
        .sort_values("Forecast_Week")
    )
    plt.figure(figsize=(10, 4.5))
    plt.plot(agg["Forecast_Week"], agg["Actual_Quantity"], marker="o", label="Actual")
    plt.plot(agg["Forecast_Week"], agg["Predicted_Quantity"], marker="^", linestyle="--", label="TabM Predicted")
    plt.title(f"Test Set: Weekly Total Quantity - Actual vs TabM ({dataset_version})")
    plt.xlabel("Forecast Week")
    plt.ylabel("Total Quantity")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"tabm_actual_vs_pred_{dataset_version}.png", dpi=150)
    plt.close()

    # 2. Learning Curve (Train Loss & Val MAE)
    if history:
        hdf = pd.DataFrame(history)
        fig, ax1 = plt.subplots(figsize=(8.5, 4))
        ax1.plot(hdf["epoch"], hdf["train_loss"], color="tab:blue", label="Train Loss (Mean k-Head)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Train Loss", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(hdf["epoch"], hdf["val_mae"], color="tab:orange", linestyle="--", label="Val MAE")
        ax2.set_ylabel("Val MAE", color="tab:orange")
        plt.title(f"TabM Learning Curve ({dataset_version})")
        fig.tight_layout()
        plt.savefig(output_dir / f"tabm_learning_curve_{dataset_version}.png", dpi=150)
        plt.close()

    # 3. Residual Distribution
    residuals = test_pred_df["Predicted_Quantity"] - test_pred_df["Actual_Quantity"]
    plt.figure(figsize=(8, 4))
    plt.hist(residuals.dropna(), bins=30, edgecolor="black", alpha=0.75)
    plt.axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    plt.title(f"Residual Distribution (Pred - Actual) - TabM ({dataset_version})")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / f"tabm_residuals_{dataset_version}.png", dpi=150)
    plt.close()

    # 4. Future Weekly Forecast Total
    if future_weekly_df is not None and len(future_weekly_df) > 0:
        f_agg = (
            future_weekly_df.groupby("Forecast_Week", as_index=False)["Predicted_Quantity"]
            .sum()
            .sort_values("Forecast_Week")
        )
        plt.figure(figsize=(8, 4))
        plt.bar(f_agg["Forecast_Week"], f_agg["Predicted_Quantity"], alpha=0.85)
        plt.title(f"Future Weekly Forecast Total - TabM ({dataset_version})")
        plt.xlabel("Future Week")
        plt.ylabel("Predicted Quantity")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"tabm_future_forecast_{dataset_version}.png", dpi=150)
        plt.close()
