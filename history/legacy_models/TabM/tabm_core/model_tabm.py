"""Leakage-free TabM preprocessor, PyTorch training, validation tuning, and MA4 baseline."""
import copy
import itertools
import random
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .metrics import clip_non_negative, compute_regression_metrics
from .tabm_architecture import TabMRegressor


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabMPreprocessor:
    """Strictly leakage-free preprocessor fit ONLY on training data."""

    def __init__(self, num_features: List[str], cat_features: List[str]):
        self.num_features = list(num_features)
        self.cat_features = list(cat_features)
        self.medians_: Dict[str, float] = {}
        self.means_: np.ndarray = np.array([])
        self.stds_: np.ndarray = np.array([])
        self.cat_maps_: Dict[str, Dict[str, int]] = {}
        self.cat_cardinalities_: List[int] = []

    def fit(self, df: pd.DataFrame) -> "TabMPreprocessor":
        num_arr = np.zeros((len(df), len(self.num_features)), dtype=np.float32)
        for j, col in enumerate(self.num_features):
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
            self.medians_[col] = med
            num_arr[:, j] = np.where(np.isfinite(vals), vals, med)

        self.means_ = num_arr.mean(axis=0)
        stds = num_arr.std(axis=0)
        self.stds_ = np.where(stds < 1e-6, 1.0, stds)

        self.cat_maps_, self.cat_cardinalities_ = {}, []
        for col in self.cat_features:
            uniques = sorted(df[col].astype(str).fillna("UNKNOWN").unique().tolist())
            self.cat_maps_[col] = {val: idx + 1 for idx, val in enumerate(uniques)}
            self.cat_cardinalities_.append(len(uniques))
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        n = len(df)
        num_arr = np.zeros((n, len(self.num_features)), dtype=np.float32)
        for j, col in enumerate(self.num_features):
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            vals = np.where(np.isfinite(vals), vals, self.medians_[col])
            num_arr[:, j] = np.clip((vals - self.means_[j]) / self.stds_[j], -8.0, 8.0).astype(np.float32)

        if self.cat_features:
            cat_arr = np.zeros((n, len(self.cat_features)), dtype=np.int64)
            for j, col in enumerate(self.cat_features):
                cmap = self.cat_maps_[col]
                cat_arr[:, j] = [cmap.get(v, 0) for v in df[col].astype(str).fillna("UNKNOWN").tolist()]
        else:
            cat_arr = np.zeros((n, 0), dtype=np.int64)
        return num_arr, cat_arr

    def to_state_dict(self) -> dict:
        return {
            "num_features": self.num_features,
            "cat_features": self.cat_features,
            "medians": self.medians_,
            "means": self.means_.tolist(),
            "stds": self.stds_.tolist(),
            "cat_maps": self.cat_maps_,
            "cat_cardinalities": self.cat_cardinalities_,
        }


def _get_loss_fn(loss_name: str):
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss(beta=0.25, reduction="mean")
    if loss_name == "mae":
        return nn.L1Loss(reduction="mean")
    if loss_name == "mse":
        return nn.MSELoss(reduction="mean")
    raise ValueError(f"Unsupported TabM loss: {loss_name}")


def predict_tabm(bundle: dict, df: pd.DataFrame, device: str = "cpu", return_std: bool = False):
    model: TabMRegressor = bundle["model"]
    prep: TabMPreprocessor = bundle["preprocessor"]
    use_log1p: bool = bundle["use_log1p"]

    x_num, x_cat = prep.transform(df)
    model.eval()
    model.to(device)
    with torch.no_grad():
        mean_raw, std_raw = model.predict_mean_and_std(
            torch.tensor(x_num, dtype=torch.float32, device=device),
            torch.tensor(x_cat, dtype=torch.long, device=device),
        )
        mean_np = mean_raw.cpu().numpy()
        std_np = std_raw.cpu().numpy()

    preds = np.expm1(np.clip(mean_np, -5.0, 20.0)) if use_log1p else mean_np
    preds = clip_non_negative(preds)
    return (preds, std_np) if return_std else preds


def predict_ma4_baseline(df: pd.DataFrame) -> np.ndarray:
    return clip_non_negative(df["rolling_mean_4"].fillna(df["lag_1"]).fillna(0.0).to_numpy(dtype=float))


def _train_single_tabm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_features: List[str],
    cat_features: List[str],
    params: dict,
    use_log1p: bool,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[dict, dict, List[dict]]:
    set_all_seeds(seed)
    prep = TabMPreprocessor(num_features, cat_features).fit(train_df)
    x_tr_num, x_tr_cat = prep.transform(train_df)
    x_va_num, x_va_cat = prep.transform(val_df)

    y_tr_orig = train_df["Quantity"].to_numpy(dtype=np.float32)
    y_va_orig = val_df["Quantity"].to_numpy(dtype=np.float32)
    y_tr = np.log1p(np.maximum(0.0, y_tr_orig)) if use_log1p else y_tr_orig

    loader = DataLoader(
        TensorDataset(
            torch.tensor(x_tr_num, dtype=torch.float32),
            torch.tensor(x_tr_cat, dtype=torch.long),
            torch.tensor(y_tr, dtype=torch.float32),
        ),
        batch_size=int(params["batch_size"]),
        shuffle=True,
    )

    model = TabMRegressor(
        n_num_features=len(num_features),
        cat_cardinalities=prep.cat_cardinalities_,
        k_ensemble=int(params["k_ensemble"]),
        d_hidden=int(params["d_hidden"]),
        n_blocks=int(params["n_blocks"]),
        num_freq=int(params.get("num_freq", 8)),
        num_emb_dim=int(params.get("num_emb_dim", 8)),
        cat_emb_dim=int(params.get("cat_emb_dim", 8)),
        dropout=float(params["dropout"]),
        tabm_init=bool(params.get("tabm_init", True)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params.get("weight_decay", 1e-3)),
    )
    max_epochs = int(params["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs), eta_min=1e-5)
    criterion = _get_loss_fn(params.get("loss", "smooth_l1"))

    t_va_num = torch.tensor(x_va_num, dtype=torch.float32, device=device)
    t_va_cat = torch.tensor(x_va_cat, dtype=torch.long, device=device)

    best_val_mae = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0
    patience = int(params.get("patience", 10))
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for bx_num, bx_cat, by in loader:
            bx_num, bx_cat, by = bx_num.to(device), bx_cat.to(device), by.to(device)
            optimizer.zero_grad()
            preds_k = model(bx_num, bx_cat)
            # TabM paper rule: average loss across all k independent submodels
            loss = criterion(preds_k, by.unsqueeze(1).expand_as(preds_k))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        model.eval()
        with torch.no_grad():
            va_mean, _ = model.predict_mean_and_std(t_va_num, t_va_cat)
            va_np = va_mean.cpu().numpy()
            va_pred = clip_non_negative(np.expm1(np.clip(va_np, -5.0, 20.0)) if use_log1p else va_np)
            val_mae = float(np.mean(np.abs(va_pred - y_va_orig)))

        history.append({"epoch": epoch, "train_loss": round(total_loss / max(1, n_batches), 5), "val_mae": round(val_mae, 4)})
        if val_mae < best_val_mae - 1e-4:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    bundle = {
        "model": model.cpu(),
        "preprocessor": prep,
        "use_log1p": use_log1p,
        "params": dict(params),
        "best_epoch": best_epoch,
    }
    val_preds = predict_tabm(bundle, val_df, device="cpu")
    val_metrics = compute_regression_metrics(y_va_orig, val_preds)
    return bundle, val_metrics, history


def train_and_tune_tabm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_features: List[str],
    cat_features: List[str],
    config: dict,
    tune: bool = True,
    max_epochs_override: Optional[int] = None,
    device_override: Optional[str] = None,
) -> Tuple[dict, dict, List[dict]]:
    t0 = time.perf_counter()
    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    use_log1p = bool(config.get("use_log1p_target", True))
    seed = int(config.get("random_seed", 42))
    base_params = dict(config["default_tabm_params"])
    if max_epochs_override is not None:
        base_params["max_epochs"] = int(max_epochs_override)

    if not tune:
        candidates = [base_params]
    else:
        grid = config["tuning_grid"]
        keys = list(grid.keys())
        candidates = []
        for combo in itertools.product(*(grid[k] for k in keys)):
            p = dict(base_params)
            for k, v in zip(keys, combo):
                p[k] = v
            candidates.append(p)

    best_mae = float("inf")
    best_bundle, best_val_metrics, best_params, best_history = None, None, base_params, []

    for p in candidates:
        bundle, val_m, hist = _train_single_tabm(
            train_df, val_df, num_features, cat_features, p, use_log1p, seed=seed, device=device
        )
        if val_m["MAE"] is not None and val_m["MAE"] < best_mae:
            best_mae = val_m["MAE"]
            best_bundle, best_val_metrics, best_params, best_history = bundle, val_m, dict(p), hist

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "best_params": best_params,
        "best_val_metrics": best_val_metrics,
        "best_epoch": best_bundle["best_epoch"],
        "n_trials": len(candidates),
        "training_time_sec": elapsed,
        "device": device,
        "use_log1p": use_log1p,
        "n_parameters": int(sum(p.numel() for p in best_bundle["model"].parameters())),
    }
    return best_bundle, summary, best_history
