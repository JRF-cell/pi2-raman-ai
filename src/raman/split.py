"""Group-based data partitions: related spectra never cross partitions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def group_kfold(meta: pd.DataFrame, n_splits: int = 3, seed: int = 0):
    """Stratified group K-fold on meta['label'] / meta['group_id']."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(np.zeros(len(meta)), meta["label"], meta["group_id"])


def train_val_test(meta: pd.DataFrame, val: float = 0.15, test: float = 0.15, seed: int = 0):
    """~70/15/15 split *of groups* (not spectra). Returns a Series of partition names."""
    groups = meta["group_id"].to_numpy()
    idx = np.arange(len(meta))
    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    trval, te = next(gss.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr, va = next(gss2.split(trval, groups=groups[trval]))
    part = pd.Series("train", index=meta.index)
    part.iloc[trval[va]] = "val"
    part.iloc[te] = "test"
    assert_no_leak(meta, part)
    return part


def assert_no_leak(meta: pd.DataFrame, part: pd.Series):
    """Fail loudly if a group appears in more than one partition."""
    n = meta.assign(part=part.values).groupby("group_id")["part"].nunique()
    leaked = n[n > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} groups in several partitions, e.g. {list(leaked.index[:3])}")


def group_counts(meta: pd.DataFrame, part: pd.Series | None = None) -> pd.DataFrame:
    """Number of groups and spectra per class (and partition) -> report table."""
    m = meta if part is None else meta.assign(part=part.values)
    keys = ["label"] if part is None else ["label", "part"]
    return m.groupby(keys).agg(groups=("group_id", "nunique"), spectra=("sample_id", "count"))
