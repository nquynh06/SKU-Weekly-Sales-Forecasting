"""Train-only clustering and anomaly detection on causal history, with diagnostics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.workflow.features import HISTORY


def purity_entropy(cluster, labels):
    table = pd.crosstab(cluster, labels)
    prob = table.div(table.sum(axis=1), axis=0)
    entropy = -(prob * np.log2(prob.where(prob.gt(0)))).sum(axis=1)
    return float(table.max(axis=1).sum() / table.to_numpy().sum()), float((entropy * table.sum(axis=1)).sum() / table.to_numpy().sum())


class Enricher:
    def __init__(self, seed=317, candidates=(2, 3, 4), contamination=.03):
        self.seed = seed
        self.candidates = candidates
        self.contamination = contamination

    def fit(self, train: pd.DataFrame):
        if len(train) < 10:
            raise ValueError("Need at least 10 training rows for enrichment")
        self.preprocessor = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        x = self.preprocessor.fit_transform(train[HISTORY])
        rng = np.random.default_rng(self.seed)
        sample = rng.choice(len(x), min(2000, len(x)), replace=False)
        # External labels are training-only sales-volume bins, a diagnostic proxy,
        # never a clustering feature or an asserted ground-truth segmentation.
        cuts = np.unique(np.quantile(train.WeeklyQuantity.dropna(), [1 / 3, 2 / 3]))
        bins = np.searchsorted(cuts, train.WeeklyQuantity, side="right")
        self.search = []
        models = {}
        for k in self.candidates:
            if k >= len(train):
                continue
            start = time.perf_counter()
            model = MiniBatchKMeans(n_clusters=k, random_state=self.seed, n_init=5, batch_size=2048)
            labels = model.fit_predict(x)
            sample_labels = labels[sample]
            silhouette = silhouette_score(x[sample], sample_labels) if 1 < len(np.unique(sample_labels)) < len(sample) else -1
            purity, entropy = purity_entropy(labels, bins)
            self.search.append({"k": k, "silhouette": silhouette, "purity_proxy": purity,
                                "entropy_proxy_bits": entropy, "ari_proxy": adjusted_rand_score(bins, labels),
                                "seconds": time.perf_counter() - start, "fit_split": "train",
                                "external_reference": "train quantity terciles; proxy only"})
            models[k] = model
        if not models:
            raise ValueError("No valid cluster candidate")
        best = max(self.search, key=lambda d: (d["silhouette"], -d["k"]))
        self.cluster = models[best["k"]]
        self.outlier = IsolationForest(n_estimators=100, contamination=self.contamination,
                                       random_state=self.seed, n_jobs=2).fit(x)
        self.columns = [*HISTORY, *[f"cluster_{i}" for i in range(best["k"])], "anomaly_score", "outlier_flag"]
        self.profile = train[HISTORY].assign(cluster=self.cluster.predict(x)).groupby("cluster").agg(["mean", "count"])
        self.profile.columns = ["_".join(c) for c in self.profile.columns]
        self.profile = self.profile.reset_index()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = frame.copy()
        x = self.preprocessor.transform(df[HISTORY])
        df["cluster"] = self.cluster.predict(x)
        for i in range(self.cluster.n_clusters):
            df[f"cluster_{i}"] = df.cluster.eq(i).astype(float)
        df["anomaly_score"] = -self.outlier.score_samples(x)
        df["outlier_flag"] = (self.outlier.predict(x) == -1).astype(float)
        return df
