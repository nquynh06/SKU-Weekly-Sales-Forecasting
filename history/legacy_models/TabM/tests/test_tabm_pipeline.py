"""Automated unit & integration verification tests for TabM SKU-Weekly Pipeline."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

TABM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TABM_ROOT))

from tabm_core.data_loader import load_data_source
from tabm_core.feature_engineering import build_causal_features, chronological_split
from tabm_core.forecaster import forecast_next_days
from tabm_core.metrics import compute_regression_metrics
from tabm_core.model_tabm import predict_tabm, train_and_tune_tabm
from tabm_core.tabm_architecture import TabMRegressor


def test_tabm_architecture_k_heads():
    model = TabMRegressor(n_num_features=12, cat_cardinalities=[25, 5], k_ensemble=8, d_hidden=32, n_blocks=2)
    x_num = torch.randn(16, 12)
    x_cat = torch.randint(0, 5, (16, 2))
    out_k = model(x_num, x_cat)
    assert out_k.shape == (16, 8), f"Expected (16, 8), got {out_k.shape}"
    mean_p, std_p = model.predict_mean_and_std(x_num, x_cat)
    assert mean_p.shape == (16,) and float(std_p.mean().item()) > 1e-6


def test_end_to_end_pipeline():
    sample_csv = TABM_ROOT / "sample_data" / "es_sales_wk_D0_sample.csv"
    config = json.loads((TABM_ROOT / "config.json").read_text(encoding="utf-8"))

    df, meta = load_data_source(sample_csv)
    assert meta["n_rows"] > 0 and meta["n_skus"] >= 10

    feat_df, feature_cols, num_features, cat_features = build_causal_features(df)
    assert "Quantity" not in feature_cols
    assert "lag_1" in feature_cols and "rolling_mean_4" in feature_cols

    train_df, val_df, test_df, split_info = chronological_split(feat_df, 0.70, 0.15, 0, 8)
    assert train_df["week_start"].max() < val_df["week_start"].min() < test_df["week_start"].min()

    bundle, summary, history = train_and_tune_tabm(
        train_df, val_df, num_features, cat_features, config, tune=False, max_epochs_override=4, device_override="cpu"
    )
    preds = predict_tabm(bundle, test_df[feature_cols], device="cpu")
    assert np.all(preds >= 0.0) and len(history) >= 1

    metrics = compute_regression_metrics(test_df["Quantity"].to_numpy(), preds)
    assert metrics["MAE"] is not None and metrics["WAPE_pct"] is not None

    weekly_fc, summary_fc = forecast_next_days(bundle, feat_df, feature_cols, forecast_days=30)
    assert list(weekly_fc.columns) == [
        "SKU_ID", "Forecast_Week", "Actual_Quantity", "Predicted_Quantity", "Model", "Dataset_Version"
    ]
    assert len(summary_fc) == meta["n_skus"]
    assert np.all(weekly_fc["Predicted_Quantity"] >= 0.0)


if __name__ == "__main__":
    test_tabm_architecture_k_heads()
    test_end_to_end_pipeline()
    print("ALL TABM VERIFICATION TESTS PASSED!")
