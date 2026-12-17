"""Evaluation metrics, identical for all models.

Every model outputs p(hit); hard labels come from the threshold (default 0.5,
ties count as hit). Reported:

* ``roc_auc``   main measure, threshold-free
* ``accuracy``  the test set is (almost exactly) balanced, majority baseline ~50 %
* ``precision`` / ``recall`` / ``f1`` for the hit class
* ``mse``       mean squared error of p(hit) vs. the 0/1 label (= Brier score)
* ``log_loss``  cross-entropy of p(hit)
* ``hit_rate``  fraction of hits among the evaluated tracks (sanity check)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn import metrics as skm

EPS = 1e-15


@dataclass
class EvalResult:
    y_true: np.ndarray
    p_hit: np.ndarray
    threshold: float = 0.5

    @property
    def y_pred(self) -> np.ndarray:
        return (self.p_hit >= self.threshold).astype(int)

    @property
    def confusion(self) -> np.ndarray:
        """[[TN, FP], [FN, TP]] with flop=0, hit=1."""
        return skm.confusion_matrix(self.y_true, self.y_pred, labels=[0, 1])

    def scalars(self) -> dict[str, float]:
        y, p, yhat = self.y_true, self.p_hit, self.y_pred
        return {
            "roc_auc": float(skm.roc_auc_score(y, p)),
            "accuracy": float(skm.accuracy_score(y, yhat)),
            "precision": float(skm.precision_score(y, yhat, zero_division=0)),
            "recall": float(skm.recall_score(y, yhat, zero_division=0)),
            "f1": float(skm.f1_score(y, yhat, zero_division=0)),
            "mse": float(np.mean((p - y) ** 2)),
            "log_loss": float(skm.log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
            "hit_rate": float(y.mean()),
        }

    def summary(self, prefix: str) -> dict[str, float]:
        tn, fp, fn, tp = self.confusion.ravel()
        out = {f"{prefix}/{k}": v for k, v in self.scalars().items()}
        out.update({f"{prefix}/tn": int(tn), f"{prefix}/fp": int(fp), f"{prefix}/fn": int(fn),
                    f"{prefix}/tp": int(tp), f"{prefix}/n": int(len(self.y_true))})
        return out


def evaluate(model, X, y, threshold: float = 0.5) -> EvalResult:
    """``model`` is any fitted sklearn-style classifier with ``predict_proba``."""
    return EvalResult(np.asarray(y), model.predict_proba(X)[:, 1], threshold)
