"""Save / load model artefacts under ``models/``."""

from __future__ import annotations

import json
from pathlib import Path

from xgboost import XGBRegressor


def save_xgb(model: XGBRegressor, path: Path, meta: dict | None = None) -> None:
    """Save an XGBoost model (native JSON format) and optional metadata next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
    if meta is not None:
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load_xgb(path: Path) -> XGBRegressor:
    model = XGBRegressor()
    model.load_model(path)
    return model
