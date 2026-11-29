"""Feature scaling. The scaler is FIT ON TRAINING ENGINES ONLY (no leakage)."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def fit_scaler(train: pd.DataFrame, cols: list[str]) -> MinMaxScaler:
    """Learn per-column min/max from the training split.

    Leakage risk: if min/max were computed on validation or test rows, information about unseen
    engines would leak into training. Values outside [0, 1] in val/test are expected and fine.
    """
    scaler = MinMaxScaler()
    scaler.fit(train[cols])
    return scaler


def apply_scaler(df: pd.DataFrame, scaler: MinMaxScaler, cols: list[str]) -> pd.DataFrame:
    """Return a copy of ``df`` with ``cols`` transformed by an already-fitted scaler."""
    out = df.copy()
    out[cols] = scaler.transform(df[cols])
    return out


def save_scaler(scaler: MinMaxScaler, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: Path) -> MinMaxScaler:
    return joblib.load(path)
