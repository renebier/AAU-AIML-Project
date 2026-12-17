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

**W&B project:** _TODO: add public link_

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

## Training

_TODO_

## Reproducing results

_TODO: which command produces which table / figure of the report._

## Repository layout

```
configs/         one YAML per experiment (baselines, models, splits)
sweeps/          W&B sweep definitions (tuning)
scripts/         data download and helper scripts
src/hitpred/     data cleaning, splits, features, models, metrics, tracking
notebooks/       EDA
train.py         training entry point (CV tuning + refit)
evaluate.py      evaluation entry point (from saved models)
docs/            proposal and other documents
```
