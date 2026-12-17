"""Training entry point: 5-fold CV on the training split, then refit and test.

One W&B run per seed listed in the config:

    uv run python train.py --config configs/baseline_mean.yaml

``--seed 1 2`` / ``--split out_of_time`` override the config, ``--no-wandb``
skips logging, ``WANDB_MODE=offline`` logs locally.
"""

from __future__ import annotations

import argparse
import time

from sklearn.base import clone

from hitpred.data import FEATURES, TARGET, load_dataset
from hitpred.metrics import evaluate
from hitpred.models import build_model
from hitpred.splits import cv_folds, make_split
from hitpred.tracking import init_run, log_cv, log_eval, log_split_comparison
from hitpred.utils import load_config, set_seed


def run(cfg: dict, use_wandb: bool) -> dict:
    df = load_dataset()
    X, y = df[FEATURES], df[TARGET].to_numpy()
    split = make_split(df, cfg["split"])
    thr = cfg.get("threshold", 0.5)
    run = init_run(cfg, enabled=use_wandb)
    run.summary.update({"n_train": len(split.train), "n_test": len(split.test)})

    model = build_model(cfg)
    folds = []
    for f in cv_folds(df, split.train):
        m = clone(model).fit(X.iloc[f.train], y[f.train])
        folds.append(evaluate(m, X.iloc[f.test], y[f.test], thr))
    log_cv(run, folds)

    t0 = time.perf_counter()
    model.fit(X.iloc[split.train], y[split.train])
    run.summary["train_time_s"] = time.perf_counter() - t0

    results = {
        "train": evaluate(model, X.iloc[split.train], y[split.train], thr),
        "test": evaluate(model, X.iloc[split.test], y[split.test], thr),
    }
    for name, res in results.items():
        log_eval(run, res, name, plots=name == "test")
    log_split_comparison(run, results)
    url = run.url
    run.finish()
    return {"cv": folds, **results, "url": url}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, nargs="+", help="override seeds from the config")
    p.add_argument("--split", choices=["random", "out_of_time"], help="override split from the config")
    p.add_argument("--no-wandb", action="store_true", help="do not log to W&B")
    args = p.parse_args()

    base = load_config(args.config)
    seeds = args.seed or base.pop("seeds")
    base.pop("seeds", None)
    if args.split:
        base["split"] = args.split

    for seed in seeds:
        cfg = {**base, "seed": seed}
        set_seed(seed)
        res = run(cfg, use_wandb=not args.no_wandb)
        cv_auc = [r.scalars()["roc_auc"] for r in res["cv"]]
        t = res["test"].scalars()
        print(f"{cfg['model']:>8} split={cfg['split']} seed={seed}  CV AUC {sum(cv_auc)/len(cv_auc):.3f}  "
              f"test AUC {t['roc_auc']:.3f}  acc {t['accuracy']:.3f}  MSE {t['mse']:.4f}  "
              f"prec {t['precision']:.3f}  rec {t['recall']:.3f}  (n={len(res['test'].y_true)})")
        if res["url"]:
            print(f"  W&B: {res['url']}")


if __name__ == "__main__":
    main()
