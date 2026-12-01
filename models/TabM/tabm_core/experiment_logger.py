"""Experiment Registry Logger complying with Project Specification v1.0 (Section 13)."""
import datetime as dt
import json
from pathlib import Path
import pandas as pd

REGISTRY_COLUMNS = [
    "Experiment_ID",
    "Dataset_Version",
    "Model_Name",
    "Feature_Version",
    "Train_Period",
    "Val_Period",
    "Test_Period",
    "Hyperparameters",
    "Random_Seed",
    "MAE",
    "RMSE",
    "WAPE_pct",
    "MAPE_nonzero_pct",
    "R2",
    "Bias",
    "Delta_MAE_vs_D0",
    "Training_Time",
    "Run_Timestamp",
]


def append_experiment_log(registry_path: Path, record: dict) -> pd.DataFrame:
    registry_path = Path(registry_path)
    row = {col: record.get(col, None) for col in REGISTRY_COLUMNS}
    if isinstance(row["Hyperparameters"], dict):
        row["Hyperparameters"] = json.dumps(row["Hyperparameters"], sort_keys=True)
    if not row["Run_Timestamp"]:
        row["Run_Timestamp"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not row["Experiment_ID"]:
        row["Experiment_ID"] = f"{row['Model_Name']}_{row['Dataset_Version']}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    new_df = pd.DataFrame([row], columns=REGISTRY_COLUMNS)
    if registry_path.exists():
        combined = pd.concat([pd.read_csv(registry_path), new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(registry_path, index=False)
    return combined
