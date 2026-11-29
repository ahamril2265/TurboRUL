"""Sliding windows for sequence models (LSTM).

Each sample is the last ``window_size`` cycles of ONE engine, shape (window_size, n_features), and
its label is the RUL at the window's final cycle. Stride is 1, so every cycle ends one window.

Padding choice (documented in docs/decisions.md D-13): an engine with fewer than ``window_size``
cycles so far has its FIRST observed row repeated at the start ("edge" padding). We do not pad with
zeros: after Min-Max scaling 0 is a real sensor value (the training minimum), so zeros would look
like a genuine reading. Windows are built per engine and never mix engines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _engine_windows(values: np.ndarray, window_size: int) -> np.ndarray:
    """All windows (one per row) of a single engine's (n_cycles, n_features) array."""
    pad = np.repeat(values[:1], window_size - 1, axis=0)
    padded = np.concatenate([pad, values], axis=0)
    # sliding_window_view -> (n_cycles, n_features, window); swap to (n_cycles, window, n_features)
    return sliding_window_view(padded, window_size, axis=0).transpose(0, 2, 1)


def make_windows(
    df: pd.DataFrame, feature_cols: list[str], window_size: int, label_col: str | None = "rul"
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Build windows for every cycle of every engine.

    Returns ``(X, y, unit_ids)``: X is (N, window, n_features) float32, y is (N,) float32 (or None
    when ``label_col`` is None) and unit_ids is (N,) so predictions can be traced to engines.
    """
    df = df.sort_values(["unit_id", "cycle"])
    xs, ys, units = [], [], []
    for unit, g in df.groupby("unit_id", sort=True):
        xs.append(_engine_windows(g[feature_cols].to_numpy(dtype=np.float32), window_size))
        units.append(np.full(len(g), unit))
        if label_col is not None:
            ys.append(g[label_col].to_numpy(dtype=np.float32))
    X = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys) if label_col is not None else None
    return X, y, np.concatenate(units)


def last_windows(
    df: pd.DataFrame, feature_cols: list[str], window_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Only the final window of each engine (used for the test set). Returns (X, unit_ids)."""
    X, _, units = make_windows(df, feature_cols, window_size, label_col=None)
    last = np.r_[units[1:] != units[:-1], True]  # True where the engine's last row is
    return X[last], units[last]
