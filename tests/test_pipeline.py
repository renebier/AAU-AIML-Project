"""Pipeline invariants shared by all models + baseline regression test."""

import numpy as np
import pytest

from hitpred.data import FEATURES, GROUP, TARGET, load_dataset
from hitpred.metrics import evaluate
from hitpred.models import build_model
from hitpred.splits import cv_folds, make_split


@pytest.fixture(scope="module")
def df():
    return load_dataset()


def test_dedup(df):
    assert df["uri"].is_unique
    assert 40_000 < len(df) < 41_106
    assert df[TARGET].isin([0, 1]).all()


def test_random_split_is_grouped_and_stratified(df):
    s = make_split(df, "random")
    assert len(np.intersect1d(s.train, s.test)) == 0
    assert len(s.train) + len(s.test) == len(df)
    assert not set(df[GROUP].iloc[s.train]) & set(df[GROUP].iloc[s.test])
    assert abs(len(s.test) / len(df) - 0.2) < 0.02
    assert abs(df[TARGET].iloc[s.test].mean() - df[TARGET].mean()) < 0.02


def test_split_is_deterministic(df):
    a, b = make_split(df, "random"), make_split(df, "random")
    assert np.array_equal(a.test, b.test)


def test_cv_folds(df):
    s = make_split(df, "random")
    folds = cv_folds(df, s.train)
    assert len(folds) == 5
    val = np.concatenate([f.test for f in folds])
    assert np.array_equal(np.sort(val), np.sort(s.train))  # every train row validated exactly once
    for f in folds:
        assert not set(df[GROUP].iloc[f.train]) & set(df[GROUP].iloc[f.test])


def test_out_of_time_split(df):
    s = make_split(df, "out_of_time")
    assert (df["decade"].iloc[s.test] == 2010).all()
    assert (df["decade"].iloc[s.train] < 2010).all()


def test_mean_baseline(df):
    s = make_split(df, "random")
    X, y = df[FEATURES], df[TARGET].to_numpy()
    m = build_model({"model": "mean"}).fit(X.iloc[s.train], y[s.train])
    r = evaluate(m, X.iloc[s.test], y[s.test]).scalars()
    assert r["roc_auc"] == pytest.approx(0.5)
    assert r["mse"] == pytest.approx(0.25, abs=0.005)
    assert 0.45 < r["accuracy"] < 0.55
