"""Train/test splits and cross-validation folds, shared by all models.

TODO:
- 80/20 train/test split, grouped by artist, stratified by label x decade
- 5-fold grouped + stratified CV on the training split (same folds for every model)
- out-of-time split: train on 1960s-2000s, test on 2010s
"""
