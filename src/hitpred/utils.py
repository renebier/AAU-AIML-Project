"""Seeding, configs and model persistence."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Seed Python and NumPy (sklearn estimators additionally get ``random_state``)."""
    random.seed(seed)
    np.random.seed(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def save_model(path: str | Path, model: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path) -> Any:
    return joblib.load(path)
