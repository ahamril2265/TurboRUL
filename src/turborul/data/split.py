"""Train/validation split by engine."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_by_engine(
    df: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole engines for validation.

    Why not a random row split? Consecutive cycles of one engine are nearly identical, so a random
    split puts almost-duplicate rows in both train and validation. The model then "recognises" the
    engine instead of generalising, and validation error looks far better than it will be on new
    engines (leakage). Grouping by ``unit_id`` keeps every engine entirely on one side.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["unit_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)
