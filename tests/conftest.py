"""Shared test fixtures."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

from turborul.features.selection import FEATURE_COLS
from turborul.features.tabular import WINDOWS, feature_names

FEATURES = feature_names()


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    """A tiny but structurally real final-model bundle (random data), so tests need no big files."""
    d = tmp_path_factory.mktemp("final")
    rng = np.random.default_rng(0)
    model = XGBRegressor(n_estimators=5, max_depth=3, random_state=0)
    model.fit(
        pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES),
        rng.uniform(0, 125, 200),
    )
    model.save_model(d / "model.json")
    scaler = MinMaxScaler().fit(pd.DataFrame(rng.uniform(0, 100, (50, 14)), columns=FEATURE_COLS))
    joblib.dump(scaler, d / "scaler.joblib")
    meta = {
        "model_name": "test_model",
        "version": "9.9.9",
        "rul_cap": 125,
        "sensors": FEATURE_COLS,
        "rolling_windows": list(WINDOWS),
        "min_cycles_required": max(WINDOWS),
        "features": FEATURES,
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    return d
