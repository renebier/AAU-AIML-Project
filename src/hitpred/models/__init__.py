"""Classifiers: baselines, logistic regression, random forest, gradient boosting, SVM (MLP fallback)."""

from __future__ import annotations

from .baselines import BASELINES, make_baseline


def build_model(cfg: dict):
    """Unfitted sklearn-style estimator for ``cfg['model']``."""
    name, seed = cfg["model"], cfg.get("seed", 0)
    if name in BASELINES:
        return make_baseline(name, seed)
    raise NotImplementedError(f"model {name!r} not implemented yet")
