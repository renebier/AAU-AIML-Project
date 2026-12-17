"""Baselines without learnable parameters beyond the class prior.

* ``mean``:   always predicts p(hit) = training hit rate (the MSE-optimal
              constant). On the balanced data this is ~0.5, i.e. the majority
              baseline: ROC-AUC 0.5, accuracy ~50 %, MSE (Brier) ~0.25.
* ``random``: p(hit) drawn uniformly at random (random guessing).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier


class RandomGuess(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state: int | None = None):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        p = np.random.default_rng(self.random_state).random(len(X))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_baseline(name: str, seed: int = 0):
    if name == "mean":
        return DummyClassifier(strategy="prior")
    if name == "random":
        return RandomGuess(random_state=seed)
    raise KeyError(name)


BASELINES = ("mean", "random")
