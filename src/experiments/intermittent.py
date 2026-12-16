"""Classical Croston/SBA/TSB and occurrence-size regression with explicit unknowns."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer


def intermittent_forecast(values, method="TSB", alpha=.1, beta=None):
    """Forecast before updating with y_t. Unknowns neither update nor count as zero.

    On unknown observations the state is carried unchanged; on a complete series
    this is the standard recursion. A series with no positive history abstains.
    """
    if method not in ("Croston", "SBA", "TSB") or not 0 < alpha <= 1:
        raise ValueError("Invalid intermittent model or smoothing parameter")
    beta = alpha if beta is None else beta
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0,1]")
    result = np.full(len(values), np.nan)
    size = interval = probability = None
    elapsed = 1
    for i, value in enumerate(values):
        if size is not None:
            result[i] = size * probability if method == "TSB" else size / interval * (1 - alpha / 2 if method == "SBA" else 1)
        if not np.isfinite(value):
            continue
        if value < 0:
            raise ValueError("Demand must be nonnegative")
        if size is None:
            if value > 0:
                size, interval, probability = float(value), float(elapsed), 1. / elapsed
                elapsed = 1
            else:
                elapsed += 1
            continue
        if method == "TSB":
            probability = beta * float(value > 0) + (1 - beta) * probability
        if value > 0:
            size = alpha * value + (1 - alpha) * size
            interval = alpha * elapsed + (1 - alpha) * interval
            elapsed = 1
        else:
            elapsed += 1
    return result


class OccurrenceSize:
    """E[Y|X] = P(Y>0|X) E[Y|Y>0,X]; requires both observed classes."""
    def __init__(self, params=None, seed=317):
        self.params, self.seed = params or {}, seed

    def fit(self, x, y):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("Occurrence labels must be known and nonnegative")
        if len(np.unique(y > 0)) < 2:
            raise ValueError("Occurrence-size needs known zero and positive labels")
        self.imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        values = self.imputer.fit_transform(x)
        params = {**self.params, "random_state": self.seed, "early_stopping": False}
        self.occurrence = HistGradientBoostingClassifier(**params).fit(values, y > 0)
        self.size = HistGradientBoostingRegressor(**params).fit(values[y > 0], y[y > 0])
        return self

    def predict_components(self, x):
        values = self.imputer.transform(x)
        probability = self.occurrence.predict_proba(values)[:, 1]
        size = np.maximum(0, self.size.predict(values))
        return probability, size

    def predict(self, x):
        probability, size = self.predict_components(x)
        return probability * size
