# Spotify Hit Prediction

AAU course project (Group 13). Rene Bierbaumer, Kilian Smrcka, Johannes Kruschitz.
Proposal: [docs/proposal.pdf](docs/proposal.pdf)

Binary classification: given a track's Spotify audio features (danceability,
energy, loudness, …), predict whether it was a Billboard Hot-100 hit in its
decade (1) or a flop (0). Dataset: Spotify Hit Predictor Dataset 1960–2019
(Ansari, 2020), 41,106 tracks, exactly balanced. Models: majority / random
baselines, logistic regression, random forest, gradient boosting, kernel SVM
(neural network as fallback). Main metric: ROC-AUC; also accuracy, precision /
recall for the hit class and the confusion matrix.

**W&B project:** [aau-aiml-project/spotify-hit-prediction](https://forge.coreweave.com/wandb/aau-aiml-project/spotify-hit-prediction)
(repo default, set in `src/hitpred/tracking.py` and each config's `wandb` block)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run wandb login
```

## Data

```bash
bash scripts/download_data.sh
```

## Pipeline (shared by all models)

1. **Cleaning:** merge the six decade files, add `decade`, drop identifiers
   (keep `artist` for grouping), de-duplicate URIs (drop conflicting labels),
   flag implausible values.
2. **Splitting:** 80/20 train/test grouped by artist, stratified by label and
   decade; 5-fold CV on the training split for all tuning; test set used once
   per final model. Additional out-of-time split: train 1960s–2000s, test 2010s.
3. **Encoding / scaling** (fitted inside each fold): one-hot `key` and
   `time_signature`; for logistic regression / SVM also one-hot `decade`,
   `log1p` on skewed features and standardisation; raw features for trees.
4. **Evaluation:** ROC-AUC, accuracy, precision/recall, confusion matrix,
   model comparison on identical CV folds, feature importance.

Check the pipeline invariants and the baseline numbers:

```bash
uv run pytest
```

## Training

One W&B run per seed in the config: 5-fold CV on the training split (logged as
`cv/*_mean`, `cv/*_std`), then refit on the full training split and evaluate on
train and test (`train/*`, `test/*`, ROC curve, confusion matrix).

```bash
uv run python train.py --config configs/baseline_mean.yaml
```

`--seed 1 2` / `--split out_of_time` override the config, `--no-wandb` skips
logging, `WANDB_MODE=offline` logs locally.

W&B run layout: `job_type` = stage (baseline / tuning / final),
`group` = configuration (its seeds are aggregated), `name` = group + seed.

## Results (random split, test set, n = 8,107)

| Model | ROC-AUC | Accuracy | MSE (Brier) | Precision (hit) | Recall (hit) |
|---|---|---|---|---|---|
| Mean (training hit rate) | 0.500 | 0.506 | 0.250 | 0.000 | 0.000 |

The mean baseline predicts p(hit) = 0.494 (training hit rate after
de-duplication) for every track, so with threshold 0.5 it labels everything a
flop: majority-class accuracy, zero hit recall.

## Reproducing results

_TODO: which command produces which table / figure of the report._

## Repository layout

```
configs/         one YAML per experiment (baselines, models, splits)
sweeps/          W&B sweep definitions (tuning)
tests/           pipeline invariants + baseline regression test
scripts/         data download and helper scripts
src/hitpred/     data cleaning, splits, features, models, metrics, tracking
notebooks/       EDA
train.py         training entry point (CV tuning + refit)
evaluate.py      evaluation entry point (from saved models)
docs/            proposal and other documents
```
