"""Baseline classifiers and their evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .split import group_kfold


def baseline_models(seed: int = 0) -> dict:
    """Same input for all models: the preprocessed spectrum on the common axis.
    PCA/scaling are inside the pipelines, so they are fitted on training folds only."""
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "knn": make_pipeline(PCA(40, random_state=seed), KNeighborsClassifier(5, metric="cosine")),
        "svm_rbf": make_pipeline(StandardScaler(), PCA(60, random_state=seed),
                                 SVC(C=10, gamma="scale", class_weight="balanced", probability=True,
                                     random_state=seed)),
        "random_forest": RandomForestClassifier(400, class_weight="balanced_subsample", n_jobs=-1,
                                                random_state=seed),
    }


def cross_validate(X, meta: pd.DataFrame, models: dict, n_splits: int = 3, seed: int = 0):
    """Out-of-fold predictions with a stratified *group* K-fold.
    Returns (summary DataFrame, {model: oof predictions})."""
    y = meta["label"].to_numpy()
    oof = {name: np.empty(len(y), dtype=object) for name in models}
    for tr, te in group_kfold(meta, n_splits, seed):
        assert not set(meta["group_id"].iloc[tr]) & set(meta["group_id"].iloc[te])
        for name, m in models.items():
            m.fit(X[tr], y[tr])
            oof[name][te] = m.predict(X[te])
    rows = []
    for name, p in oof.items():
        rows.append({"model": name, "macro_f1": f1_score(y, p, average="macro"),
                     "accuracy": float(np.mean(p == y)),
                     "macro_f1_targets_only": f1_score(y, p, average="macro",
                                                       labels=sorted(set(y) - {"other"}))})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False), oof


def per_class(y, p) -> pd.DataFrame:
    r = classification_report(y, p, output_dict=True, zero_division=0)
    return pd.DataFrame(r).T


def confusion(y, p, labels):
    return pd.DataFrame(confusion_matrix(y, p, labels=labels), index=labels, columns=labels)
