"""Shared data loading and cleaning for all models.

``load_dataset()`` returns one DataFrame with one row per unique track:

* the 16 audio features (``FEATURES``) plus ``decade`` (1960, ..., 2010),
* ``target`` (1 = hit, 0 = flop),
* ``artist`` (kept only for the grouped split, never a feature),
* ``implausible`` flag for suspicious values (kept, not a feature).

Duplicated URIs: one copy is kept; if the copies disagree on the label, all
copies are dropped since the correct label is unknown.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DECADES = {"60s": 1960, "70s": 1970, "80s": 1980, "90s": 1990, "00s": 2000, "10s": 2010}

AUDIO_FEATURES = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "time_signature",
    "chorus_hit", "sections",
]
FEATURES = [*AUDIO_FEATURES, "decade"]
TARGET = "target"
GROUP = "artist"

# Implausible-value rules (flagged, not removed).
MIN_DURATION_MS = 30_000  # 30 s
MAX_DURATION_MS = 900_000  # 15 min


def load_raw(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Merge the six decade CSVs and add ``decade``."""
    data_dir = Path(data_dir)
    frames = []
    for suffix, decade in DECADES.items():
        path = data_dir / f"dataset-of-{suffix}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing, run: bash scripts/download_data.sh")
        frames.append(pd.read_csv(path).assign(decade=decade))
    return pd.concat(frames, ignore_index=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first copy of each URI; drop every copy of URIs with conflicting labels."""
    conflicting = df.groupby("uri")[TARGET].transform("nunique") > 1
    return df[~conflicting].drop_duplicates("uri", keep="first").reset_index(drop=True)


def flag_implausible(df: pd.DataFrame) -> pd.Series:
    return (
        (df["tempo"] <= 0)
        | (df["time_signature"] <= 0)
        | (df["duration_ms"] < MIN_DURATION_MS)
        | (df["duration_ms"] > MAX_DURATION_MS)
    )


def load_dataset(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    df = deduplicate(load_raw(data_dir))
    df["implausible"] = flag_implausible(df)
    return df[["uri", "track", GROUP, *FEATURES, "implausible", TARGET]]
