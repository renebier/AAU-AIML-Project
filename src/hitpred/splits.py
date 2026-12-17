"""Train/test splits and cross-validation folds, shared by all models.

All splits are deterministic (``SPLIT_SEED``) so every model sees exactly the
same train/test rows and the same CV folds.

* ``random``:      20 % test, grouped by artist (no artist in both train and
                   test), stratified by label x decade.
* ``out_of_time``: train on the 1960s-2000s, test on the 2010s.

``cv_folds`` gives 5 grouped + stratified folds on the training rows of a split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import GROUP, TARGET

SPLIT_SEED = 0
N_FOLDS = 5
TEST_FRACTION = 0.2  # = 1 / 5 folds
SPLITS = ("random", "out_of_time")


@dataclass
class Split:
    train: np.ndarray  # positional row indices into the dataset
    test: np.ndarray


def _strata(df: pd.DataFrame) -> np.ndarray:
    """One stratum per (label, decade) combination."""
    return (df[TARGET].astype(str) + "_" + df["decade"].astype(str)).to_numpy()


def make_split(df: pd.DataFrame, kind: str = "random") -> Split:
    if kind == "random":
        sgkf = StratifiedGroupKFold(n_splits=round(1 / TEST_FRACTION), shuffle=True, random_state=SPLIT_SEED)
        train, test = next(sgkf.split(df, _strata(df), groups=df[GROUP]))
        return Split(train, test)
    if kind == "out_of_time":
        is_test = (df["decade"] == 2010).to_numpy()
        return Split(np.flatnonzero(~is_test), np.flatnonzero(is_test))
    raise ValueError(f"unknown split {kind!r}, choose from {SPLITS}")


def cv_folds(df: pd.DataFrame, train_idx: np.ndarray, n_folds: int = N_FOLDS) -> list[Split]:
    """Grouped + stratified folds on ``df.iloc[train_idx]``; indices refer to ``df``."""
    sub = df.iloc[train_idx]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SPLIT_SEED)
    return [Split(train_idx[tr], train_idx[va]) for tr, va in sgkf.split(sub, _strata(sub), groups=sub[GROUP])]
