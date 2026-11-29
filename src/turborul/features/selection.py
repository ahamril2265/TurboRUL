"""Choose which columns are model inputs (decision D-4, from the Phase 1 EDA)."""

from __future__ import annotations

import pandas as pd

# Zero-variance (std = 0 in train) or only 2 distinct values (s6). See docs/decisions.md D-4.
DROP_COLS: list[str] = ["op_setting_3", "s1", "s5", "s6", "s10", "s16", "s18", "s19"]

# 14 informative sensors for FD001. op_setting_1/2 are excluded (single operating condition).
FEATURE_COLS: list[str] = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]  # fmt: skip

ID_COLS: list[str] = ["unit_id", "cycle"]


def select_columns(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """Keep ids, the chosen feature columns and any ``extra`` columns (e.g. labels)."""
    keep = ID_COLS + FEATURE_COLS + (extra or [])
    return df[[c for c in keep if c in df.columns]].copy()
