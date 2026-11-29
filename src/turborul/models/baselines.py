"""Baseline models. Any serious model must beat these, otherwise it adds nothing."""

from __future__ import annotations

from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

BASELINE_NAMES = ("mean", "linear", "rf")


def build_baseline(name: str, seed: int) -> RegressorMixin:
    """Create an untrained baseline.

    mean   - predicts the mean training RUL for every row (the 'do nothing smart' floor).
    linear - linear regression on the current cycle's sensor values.
    rf     - random forest on the same inputs (can capture non-linear degradation).
    """
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed
        )
    raise ValueError(f"unknown baseline {name!r}; choose from {BASELINE_NAMES}")
