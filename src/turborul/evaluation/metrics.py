"""Regression metrics for RUL prediction: RMSE, MAE and the NASA asymmetric score."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _as_arrays(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    t, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: {t.shape} vs {p.shape}")
    return t, p


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error (same unit as RUL, i.e. cycles). Punishes big misses hard."""
    t, p = _as_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error in cycles. The 'typical' miss, less sensitive to outliers than RMSE."""
    t, p = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(p - t)))


def nasa_score(y_true: ArrayLike, y_pred: ArrayLike, mean: bool = False) -> float:
    """NASA C-MAPSS scoring function (lower is better).

    With d = predicted - true:  s = exp(-d/13) - 1  if d < 0 (early prediction)
                                s = exp( d/10) - 1  if d >= 0 (late prediction)
    Late predictions (d > 0) are penalised more steeply: predicting failure too late means the
    engine may fail before maintenance; predicting too early only wastes some remaining life.

    ``mean=False`` returns the total over engines (the official definition). ``mean=True``
    returns the per-sample average, useful when sets of different sizes are compared.
    """
    t, p = _as_arrays(y_true, y_pred)
    d = p - t
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(s.mean() if mean else s.sum())


def all_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Convenience bundle used when logging a run."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
        "nasa_score_mean": nasa_score(y_true, y_pred, mean=True),
    }
