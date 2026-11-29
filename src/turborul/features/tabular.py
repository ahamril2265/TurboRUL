"""Rolling-window features for tabular models (XGBoost).

A single sensor reading is noisy. Summaries of the *recent past* (mean, spread, extremes, trend)
capture the degradation trajectory, which is what actually predicts remaining life.

NO LOOK-AHEAD: every feature at cycle k uses only cycles <= k of the same engine. Windows never
cross engines (we group by ``unit_id``). Early cycles use whatever history exists (min_periods=1).
"""

from __future__ import annotations

import pandas as pd

from turborul.features.selection import FEATURE_COLS

WINDOWS: tuple[int, ...] = (5, 10, 20)
STATS: tuple[str, ...] = ("mean", "std", "min", "max", "slope")


def feature_names(
    sensors: list[str] = FEATURE_COLS, windows: tuple[int, ...] = WINDOWS
) -> list[str]:
    """Model input columns: raw sensors, cycle, then every rolling statistic."""
    rolled = [f"{s}_{st}{w}" for s in sensors for w in windows for st in STATS]
    return [*sensors, "cycle", *rolled]


def add_rolling_features(
    df: pd.DataFrame,
    sensors: list[str] = FEATURE_COLS,
    windows: tuple[int, ...] = WINDOWS,
) -> pd.DataFrame:
    """Return ``df`` (sorted by engine, cycle) with rolling mean/std/min/max/slope per sensor.

    Slope = least-squares slope of the sensor against the cycle number inside the window, computed
    in closed form from rolling sums:  (n*sum(t*y) - sum(t)*sum(y)) / (n*sum(t^2) - sum(t)^2).
    """
    out = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    t = out["cycle"].astype("float64")
    new_cols: dict[str, pd.Series] = {}

    def roll(series: pd.Series, w: int):
        return series.groupby(out["unit_id"]).rolling(w, min_periods=1)

    def aligned(r) -> pd.Series:
        # groupby-rolling returns a (unit_id, original_index) MultiIndex; drop the unit level.
        return r.reset_index(level=0, drop=True).sort_index()

    t_sum = {w: aligned(roll(t, w).sum()) for w in windows}
    t2_sum = {w: aligned(roll(t**2, w).sum()) for w in windows}
    n = {w: aligned(roll(t, w).count()) for w in windows}

    for s in sensors:
        y = out[s].astype("float64")
        ty = t * y
        for w in windows:
            r = roll(y, w)
            y_sum = aligned(r.sum())
            ty_sum = aligned(roll(ty, w).sum())
            new_cols[f"{s}_mean{w}"] = y_sum / n[w]
            new_cols[f"{s}_std{w}"] = aligned(r.std()).fillna(0.0)  # 1 sample -> std undefined
            new_cols[f"{s}_min{w}"] = aligned(r.min())
            new_cols[f"{s}_max{w}"] = aligned(r.max())
            denom = n[w] * t2_sum[w] - t_sum[w] ** 2
            numer = n[w] * ty_sum - t_sum[w] * y_sum
            new_cols[f"{s}_slope{w}"] = (numer / denom.where(denom != 0)).fillna(0.0)
    return pd.concat([out, pd.DataFrame(new_cols)], axis=1)
