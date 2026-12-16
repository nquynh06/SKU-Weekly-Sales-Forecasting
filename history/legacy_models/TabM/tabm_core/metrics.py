"""Unified forecasting metrics for TabM pipeline (Project Specification v1.0)."""
from typing import Dict, Optional
import numpy as np


def clip_non_negative(y_pred: np.ndarray) -> np.ndarray:
    """Apply Spec rule: y_hat = max(0, y_hat_raw)."""
    return np.maximum(0.0, np.asarray(y_pred, dtype=float))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    d0_mae: Optional[float] = None,
    baseline_mae: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Compute MAE, RMSE, WAPE (%), MAPE (>0, %), sMAPE (%), R2, Bias, Skill vs MA4, Delta_MAE_vs_D0."""
    yt = np.asarray(y_true, dtype=float)
    raw = np.asarray(y_pred, dtype=float)
    n_clipped = int(np.sum(raw < 0.0))
    yp = clip_non_negative(raw)

    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {
            "N_samples": 0, "MAE": None, "RMSE": None, "WAPE_pct": None,
            "MAPE_nonzero_pct": None, "sMAPE_pct": None, "R2": None,
            "Bias": None, "Skill_vs_MA4_pct": None, "Delta_MAE_vs_D0": None,
            "N_clipped_negative": n_clipped,
        }

    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))

    sum_y = float(np.sum(np.abs(yt)))
    wape = float(np.sum(abs_err) / sum_y * 100.0) if sum_y > 0 else 0.0

    nz = yt > 0
    mape_nz = float(np.mean(abs_err[nz] / yt[nz]) * 100.0) if np.any(nz) else None

    denom = np.abs(yt) + np.abs(yp)
    smape = float(np.mean(2.0 * abs_err[denom > 0] / denom[denom > 0]) * 100.0) if np.any(denom > 0) else 0.0

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    skill_vs_ma4 = (
        round(float((1.0 - mae / baseline_mae) * 100.0), 2)
        if (baseline_mae is not None and baseline_mae > 0)
        else None
    )
    delta_mae = round(float(mae - d0_mae), 4) if d0_mae is not None else None

    return {
        "N_samples": int(len(yt)),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "WAPE_pct": round(wape, 4),
        "MAPE_nonzero_pct": round(mape_nz, 4) if mape_nz is not None else None,
        "sMAPE_pct": round(smape, 4),
        "R2": round(r2, 4),
        "Bias": round(bias, 4),
        "Skill_vs_MA4_pct": skill_vs_ma4,
        "Delta_MAE_vs_D0": delta_mae,
        "N_clipped_negative": n_clipped,
    }
