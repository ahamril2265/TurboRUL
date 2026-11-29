"""Compute Remaining Useful Life (RUL) labels."""

from __future__ import annotations

import pandas as pd


def add_rul(train: pd.DataFrame, rul_cap: int | None = None) -> pd.DataFrame:
    """Add a ``rul`` column to run-to-failure training data.

    RUL = (last cycle of the engine) - (current cycle), so the final row of each engine is 0.

    Piecewise-linear cap (ML concept): early in life an engine is healthy and its sensors show no
    degradation, so "this engine has 300 cycles left" vs "250 left" is not distinguishable from the
    data. Clipping at ``rul_cap`` stops the model chasing an impossible target and focuses it on
    the degradation phase, where the sensors actually carry information.
    """
    out = train.copy()
    last = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = last - out["cycle"]
    if rul_cap is not None:
        out["rul"] = out["rul"].clip(upper=rul_cap)
    return out


def add_test_labels(
    test: pd.DataFrame, rul: pd.DataFrame, rul_cap: int | None = None
) -> pd.DataFrame:
    """Return one row per test engine: its last observed cycle's sensors plus the true RUL.

    ``rul`` comes from ``RUL_FD00x.txt`` (columns ``unit_id``, ``true_rul``). We keep the raw value
    in ``true_rul`` and, if ``rul_cap`` is given, also ``true_rul_capped``.
    """
    last_rows = test.loc[test.groupby("unit_id")["cycle"].idxmax()].reset_index(drop=True)
    out = last_rows.merge(rul, on="unit_id", how="left", validate="one_to_one")
    if out["true_rul"].isna().any():
        raise ValueError("Some test engines have no true RUL value")
    if rul_cap is not None:
        out["true_rul_capped"] = out["true_rul"].clip(upper=rul_cap)
    return out
