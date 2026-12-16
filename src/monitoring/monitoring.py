"""Frozen reference bins and period-specific monitoring, no automatic retraining."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.workflow.features import RAW
from src.workflow.modeling import metrics


def psi(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if not len(ref) or not len(cur):
        return None
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    # Constant training columns still need bins that can detect a later shift.
    if len(cuts) == 1:
        epsilon = max(abs(cuts[0]) * 1e-6, 1e-6)
        edges = np.array([-np.inf, cuts[0] - epsilon, cuts[0] + epsilon, np.inf])
    else:
        edges = np.r_[-np.inf, cuts, np.inf]
    p = np.histogram(ref, edges)[0].astype(float) + .5
    q = np.histogram(cur, edges)[0].astype(float) + .5
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def monitor(frame, predictions, champion, config):
    reference = frame.loc[frame.split.eq("train")]
    thresholds = config["monitoring"]
    rows = []
    for week, block in frame.loc[frame.split.eq("test")].groupby("WeekStart"):
        for feature in RAW:
            score = psi(reference[feature], block[feature])
            missing = float(block[feature].isna().mean())
            rows.append({"WeekStart": week, "feature": feature, "psi": score, "missing_rate": missing,
                         "drift_alert": score is not None and score > thresholds["psi"],
                         "missing_alert": missing > thresholds["missing_rate"]})
    p = predictions.loc[predictions.split.eq("validation") & predictions.WeeklyQuantity.notna() & predictions[champion].notna()]
    val_mae = metrics(p.WeeklyQuantity, p[champion])["mae"]
    performance = []
    for week, block in predictions.loc[predictions.split.eq("test")].groupby("WeekStart"):
        known = block.WeeklyQuantity.notna() & block[champion].notna()
        score = metrics(block.loc[known, "WeeklyQuantity"], block.loc[known, champion])
        alert = score["mae"] is not None and val_mae is not None and score["mae"] > val_mae * thresholds["mae_ratio"]
        performance.append({"WeekStart": week, "model": champion, **score, "performance_alert": alert,
                            "validation_mae_reference": val_mae})
    return pd.DataFrame(rows), pd.DataFrame(performance)
