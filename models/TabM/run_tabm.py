#!/usr/bin/env python3
"""Main CLI entry point for standalone TabM (ICLR 2025) SKU-Weekly Sales Forecasting Pipeline."""
import argparse
import json
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import torch

from tabm_core.data_loader import load_data_source
from tabm_core.experiment_logger import append_experiment_log
from tabm_core.feature_engineering import build_causal_features, chronological_split
from tabm_core.forecaster import forecast_next_days
from tabm_core.metrics import compute_regression_metrics
from tabm_core.model_tabm import predict_ma4_baseline, predict_tabm, train_and_tune_tabm
from tabm_core.visualizer import save_diagnostic_plots

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_data"
SAMPLE_CSV = BASE_DIR / "sample_data" / "es_sales_wk_D0_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CONFIG_PATH = BASE_DIR / "config.json"


def run_single_source(
    source_path: Path,
    config: dict,
    tune: bool = True,
    forecast_days: int = 28,
    history_start: Optional[str] = None,
    history_end: Optional[str] = None,
    demand_scale: float = 1.0,
    max_epochs: Optional[int] = None,
    device: Optional[str] = None,
    d0_mae: Optional[float] = None,
) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, meta = load_data_source(source_path, history_start, history_end, demand_scale)
    ver = meta["dataset_version"]

    print("=" * 78)
    print(f"  TabM (ICLR 2025) SKU-WEEKLY PIPELINE | Version: {ver} | Source: {meta['source_file']}")
    print("=" * 78)
    print(
        f"[1/6] Loaded {meta['n_rows']:,} rows | {meta['n_skus']} SKUs | "
        f"{meta['n_weeks']} weeks ({meta['date_min']} -> {meta['date_max']}) | "
        f"UNVERIFIED(NULL): {meta['unverified_null_qty']} | Scale: {meta['demand_scale']}"
    )

    feat_df, feature_cols, num_features, cat_features = build_causal_features(df)
    print(f"[2/6] Built {len(feature_cols)} causal features ({len(num_features)} num, {len(cat_features)} cat)")

    split_cfg = config["split"]
    train_df, val_df, test_df, split_info = chronological_split(
        feat_df,
        train_ratio=split_cfg["train_ratio"],
        val_ratio=split_cfg["val_ratio"],
        gap_weeks=split_cfg["gap_weeks"],
        min_history_weeks=config.get("min_history_weeks", 8),
    )
    print(
        f"[3/6] Split -> Train: {split_info['n_train']:,} | Val: {split_info['n_val']:,} | "
        f"Test: {split_info['n_test']:,} ({split_info['test_period']})"
    )

    bundle, train_summary, history = train_and_tune_tabm(
        train_df, val_df, num_features, cat_features, config,
        tune=tune, max_epochs_override=max_epochs, device_override=device,
    )
    print(
        f"[4/6] Trained TabM (device={train_summary['device']}, tune={tune}, "
        f"{train_summary['n_trials']} trials, best_ep={train_summary['best_epoch']}, "
        f"{train_summary['training_time_sec']}s) | Best Val MAE: {train_summary['best_val_metrics']['MAE']}"
    )

    y_test = test_df["Quantity"].to_numpy(dtype=float)
    ma4_pred = predict_ma4_baseline(test_df)
    ma4_metrics = compute_regression_metrics(y_test, ma4_pred)

    tabm_pred, tabm_std = predict_tabm(bundle, test_df[feature_cols], device="cpu", return_std=True)
    tabm_metrics = compute_regression_metrics(
        y_test, tabm_pred, d0_mae=d0_mae, baseline_mae=ma4_metrics["MAE"]
    )

    # Save 6-column Spec-compliant Test Predictions
    test_out = pd.DataFrame({
        "SKU_ID": test_df["SKU_ID"].astype(str).values,
        "Forecast_Week": test_df["week_start"].dt.strftime("%Y-%m-%d").values,
        "Actual_Quantity": np.round(y_test, 4),
        "Predicted_Quantity": np.round(tabm_pred, 4),
        "Model": "TabM",
        "Dataset_Version": ver,
    })
    test_out.to_csv(OUTPUT_DIR / f"tabm_{ver}_test_predictions.csv", index=False)

    # Save PyTorch checkpoint + preprocessor state
    torch.save(
        {
            "state_dict": bundle["model"].state_dict(),
            "params": bundle["params"],
            "preprocessor_state": bundle["preprocessor"].to_state_dict(),
            "use_log1p": bundle["use_log1p"],
        },
        OUTPUT_DIR / f"tabm_{ver}_model.pt",
    )

    metrics_payload = {
        "model": "TabM",
        "dataset_version": ver,
        "meta": meta,
        "split_info": split_info,
        "training_summary": train_summary,
        "test_metrics": tabm_metrics,
        "ma4_test_metrics": ma4_metrics,
        "mean_ensemble_uncertainty_log_std": round(float(np.mean(tabm_std)), 4),
    }
    (OUTPUT_DIR / f"tabm_{ver}_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    append_experiment_log(
        OUTPUT_DIR / "experiment_registry.csv",
        {
            "Dataset_Version": ver,
            "Model_Name": "TabM",
            "Feature_Version": config.get("feature_version", "v1.1"),
            "Train_Period": split_info["train_period"],
            "Val_Period": split_info["val_period"],
            "Test_Period": split_info["test_period"],
            "Hyperparameters": train_summary["best_params"],
            "Random_Seed": config.get("random_seed", 42),
            "MAE": tabm_metrics["MAE"],
            "RMSE": tabm_metrics["RMSE"],
            "WAPE_pct": tabm_metrics["WAPE_pct"],
            "MAPE_nonzero_pct": tabm_metrics["MAPE_nonzero_pct"],
            "R2": tabm_metrics["R2"],
            "Bias": tabm_metrics["Bias"],
            "Delta_MAE_vs_D0": tabm_metrics["Delta_MAE_vs_D0"],
            "Training_Time": train_summary["training_time_sec"],
        },
    )
    print("[5/6] Evaluated Test & updated experiment_registry.csv")

    future_weekly, future_summary = forecast_next_days(
        bundle, feat_df, feature_cols, forecast_days=forecast_days, dataset_version=ver
    )
    future_weekly.to_csv(OUTPUT_DIR / f"tabm_{ver}_forecast_{forecast_days}d_weekly.csv", index=False)
    future_summary.to_csv(OUTPUT_DIR / f"tabm_{ver}_forecast_{forecast_days}d_summary.csv", index=False)
    save_diagnostic_plots(test_out, future_weekly, history, OUTPUT_DIR, dataset_version=ver)

    total_fc = float(future_summary[f"Forecast_Next_{forecast_days}d_Qty"].sum())
    print(f"[6/6] Forecasted next {forecast_days} days | Total = {total_fc:,.2f} units")
    print("-" * 78)
    print(
        f"  TabM ({ver}) -> MAE: {tabm_metrics['MAE']:.4f} | RMSE: {tabm_metrics['RMSE']:.4f} | "
        f"WAPE: {tabm_metrics['WAPE_pct']:.4f}% | R2: {tabm_metrics['R2']:.4f} | "
        f"Skill vs MA4: {tabm_metrics['Skill_vs_MA4_pct']:+.2f}%"
    )
    print(
        f"  MA4* ({ver}) -> MAE: {ma4_metrics['MAE']:.4f} | RMSE: {ma4_metrics['RMSE']:.4f} | "
        f"WAPE: {ma4_metrics['WAPE_pct']:.4f}% | R2: {ma4_metrics['R2']:.4f}"
    )
    print("=" * 78)
    return {"version": ver, "tabm_metrics": tabm_metrics, "ma4_metrics": ma4_metrics}


def main():
    parser = argparse.ArgumentParser(description="Run standalone TabM (ICLR 2025) SKU-Weekly Pipeline")
    parser.add_argument("--input-file", type=str, default=None, help="Path to a specific CSV file or data directory")
    parser.add_argument("--run-all-in-input", action="store_true", help="Run all D0..D4 CSVs in input_data/")
    parser.add_argument("--no-tune", action="store_true", help="Skip Grid Search tuning for faster run")
    parser.add_argument("--forecast-days", type=int, default=28, help="Future horizon in days (default: 28)")
    parser.add_argument("--epochs", type=int, default=None, help="Override max_epochs in config.json")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'")
    parser.add_argument("--history-start", type=str, default=None, help="Start date YYYY-MM-DD (default from config)")
    parser.add_argument("--history-end", type=str, default=None, help="End date YYYY-MM-DD (default from config)")
    parser.add_argument("--demand-scale", type=float, default=1.0, help="Scenario demand multiplier")
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    tune = not args.no_tune
    win_cfg = config.get("default_time_window", {})
    h_start = args.history_start or win_cfg.get("history_start")
    h_end = args.history_end or win_cfg.get("history_end")

    if args.input_file:
        sources = [Path(args.input_file)]
    else:
        if (INPUT_DIR / "clean_sales_transactions.csv").exists() or (
            (INPUT_DIR / "SalesOrders.csv").exists() and (INPUT_DIR / "SalesOrderLines.csv").exists()
        ):
            sources = [INPUT_DIR]
        else:
            found = sorted(INPUT_DIR.glob("*.csv"))
            if found:
                sources = found if args.run_all_in_input else [found[0]]
            else:
                print("[INFO] No CSV dropped into 'input_data/' yet -> running bundled sample dataset.")
                sources = [SAMPLE_CSV]

    sources = sorted(sources, key=lambda p: (0 if "d0" in p.stem.lower() else 1, p.name.lower()))

    d0_mae = None
    dq_rows = []
    for src in sources:
        res = run_single_source(
            source_path=src,
            config=config,
            tune=tune,
            forecast_days=args.forecast_days,
            history_start=h_start,
            history_end=h_end,
            demand_scale=args.demand_scale,
            max_epochs=args.epochs,
            device=args.device,
            d0_mae=d0_mae,
        )
        if res["version"] == "D0":
            d0_mae = res["tabm_metrics"]["MAE"]
        dq_rows.append({"Dataset_Version": res["version"], **res["tabm_metrics"]})

    if len(dq_rows) > 1:
        pd.DataFrame(dq_rows).to_csv(OUTPUT_DIR / "dq_comparison_summary.csv", index=False)

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    import sys
    if "--legacy-standalone" in sys.argv:
        sys.argv.remove("--legacy-standalone")
        main()
    else:
        # Default TabM entry point shares the same labels, feature matrices and
        # fixed time splits as RF/HGB. The older independent runner is explicit.
        sys.path.insert(0, str(BASE_DIR.parents[1]))
        from src.workflow.__main__ import main as shared_main
        sys.argv = [sys.argv[0], "complete-tabm", *sys.argv[1:]]
        shared_main()
