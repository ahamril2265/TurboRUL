"""Save / load model artefacts under ``models/``."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import torch
from xgboost import XGBRegressor

from turborul.models.lstm_model import LSTMRegressor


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


def model_path(models_dir: Path, name: str, dataset: str) -> Path:
    """Standard artefact location, e.g. ``models/xgb_tuned_FD001.json``."""
    ext = {"xgb_default": ".json", "xgb_tuned": ".json", "lstm": ".pt"}.get(name, ".joblib")
    return models_dir / f"{name}_{dataset}{ext}"


def save_sklearn(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_sklearn(path: Path):
    return joblib.load(path)


def load_lstm(path: Path) -> tuple[LSTMRegressor, dict]:
    """Rebuild an LSTM from a checkpoint written by ``train_lstm``; returns (model, checkpoint)."""
    ckpt = torch.load(path, weights_only=True)
    model = LSTMRegressor(ckpt["n_features"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
