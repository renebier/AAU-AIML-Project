"""All Weights & Biases logging lives here.

Run layout (so the W&B UI aggregates seeds into mean ± std automatically):

* ``job_type`` = stage: baseline | tuning | final
* ``group``    = one configuration across its seeds, e.g. ``mean_random-split``
* ``name``     = group + seed, e.g. ``mean_random-split_s0``
* ``tags``     = model, split, stage and any extra tags from the config

Entity/project come from the config's ``wandb`` block, else from the
WANDB_ENTITY / WANDB_PROJECT environment variables, else the repo defaults below.
Set WANDB_MODE=offline to log locally (sync later with ``wandb sync``).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import wandb

from .metrics import EvalResult

DEFAULT_ENTITY = "aau-aiml-project"
DEFAULT_PROJECT = "spotify-hit-prediction"
STAGES = ("baseline", "tuning", "final")


def run_identity(cfg: dict[str, Any]) -> tuple[str, str, list[str]]:
    """(group, name, tags) for a flat run config with model, split, seed, stage."""
    model, split, seed, stage = cfg["model"], cfg["split"], cfg["seed"], cfg["stage"]
    group = cfg.get("group") or f"{model}_{split}-split" + (f"_{cfg['variant']}" if cfg.get("variant") else "")
    tags = [model, f"{split}-split", stage, *cfg.get("tags", [])]
    return group, f"{group}_s{seed}", tags


def init_run(cfg: dict[str, Any], enabled: bool = True):
    """Start a W&B run for one (configuration, seed). ``cfg`` is logged in full."""
    if cfg["stage"] not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {cfg['stage']!r}")
    wb = cfg.get("wandb", {})
    group, name, tags = run_identity(cfg)
    run = wandb.init(
        entity=wb.get("entity") or os.environ.get("WANDB_ENTITY") or DEFAULT_ENTITY,
        project=wb.get("project") or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT,
        job_type=cfg["stage"],
        group=group,
        name=name,
        tags=tags,
        config={k: v for k, v in cfg.items() if k != "wandb"},
        mode=None if enabled else "disabled",
        reinit="finish_previous",
    )
    run.define_metric("cv/roc_auc_mean", summary="max")
    return run


def log_cv(run, folds: list[EvalResult]) -> None:
    """Per-fold validation metrics as a table; mean/std over folds in the summary."""
    keys = list(folds[0].scalars())
    table = wandb.Table(columns=["fold", *keys], data=[[i, *r.scalars().values()] for i, r in enumerate(folds)])
    run.log({"cv/folds": table})
    for k in keys:
        vals = np.array([r.scalars()[k] for r in folds])
        run.summary[f"cv/{k}_mean"] = float(vals.mean())
        run.summary[f"cv/{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def log_eval(run, result: EvalResult, prefix: str, plots: bool = False) -> None:
    """Final metrics of a split go to the run summary; optionally ROC curve + confusion matrix."""
    run.summary.update(result.summary(prefix))
    if not plots:
        return
    probas = np.c_[1 - result.p_hit, result.p_hit]
    labels = ["flop", "hit"]
    run.log({
        f"{prefix}/roc_curve": wandb.plot.roc_curve(result.y_true, probas, labels=labels, classes_to_plot=[1]),
        f"{prefix}/confusion_matrix": wandb.plot.confusion_matrix(
            y_true=result.y_true, preds=result.y_pred, class_names=labels, title=f"{prefix} confusion matrix"),
    })


def log_split_comparison(run, results: dict[str, EvalResult]) -> None:
    """Final train/test metrics side by side: a table plus bar-chart panels."""
    keys = list(next(iter(results.values())).scalars())
    table = wandb.Table(columns=["split", *keys], data=[[s, *r.scalars().values()] for s, r in results.items()])
    run.log({
        "splits/metrics": table,
        "splits/roc_auc": wandb.plot.bar(table, "split", "roc_auc", title="ROC-AUC by split"),
        "splits/accuracy": wandb.plot.bar(table, "split", "accuracy", title="Accuracy by split"),
        "splits/mse": wandb.plot.bar(table, "split", "mse", title="MSE (Brier score) by split"),
    })
