"""Save / load model artefacts under ``models/``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from turborul.features.tabular import last_row_features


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


def load_lstm(path: Path):
    """Rebuild an LSTM from a checkpoint written by ``train_lstm``; returns (model, checkpoint).

    PyTorch is imported here, not at module level, so the serving API (XGBoost only) never loads it.
    """
    import torch

    from turborul.models.lstm_model import LSTMRegressor

    ckpt = torch.load(path, weights_only=True)
    model = LSTMRegressor(ckpt["n_features"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@dataclass
class FinalModel:
    """The deployed model bundle: XGBoost + the scaler fitted in preprocessing + metadata."""

    model: XGBRegressor
    scaler: object
    meta: dict

    @property
    def version(self) -> str:
        return f"{self.meta['model_name']}-{self.meta['version']}"

    @property
    def sensors(self) -> list[str]:
        return list(self.meta["sensors"])

    @property
    def min_cycles(self) -> int:
        return int(self.meta["min_cycles_required"])

    def predict_rul(self, readings: pd.DataFrame) -> float:
        """Predict RUL (cycles) at the LAST cycle of one engine's recent history.

        ``readings``: raw (unscaled) sensors plus ``cycle``. Only the last ``min_cycles`` rows can
        influence the last row's features (longest rolling window), so older rows are dropped; this
        gives exactly the same value as using the full history.
        """
        if len(readings) < self.min_cycles:
            raise ValueError(f"need at least {self.min_cycles} cycles, got {len(readings)}")
        df = readings.sort_values("cycle").tail(self.min_cycles)
        scaled = self.scaler.transform(df[self.sensors])  # same scaling as training
        feats = last_row_features(
            scaled, df["cycle"].to_numpy(), self.sensors, tuple(self.meta["rolling_windows"])
        )
        row = np.array([[feats[name] for name in self.meta["features"]]])
        pred = float(self.model.predict(row)[0])
        return float(np.clip(pred, 0.0, self.meta["rul_cap"]))


def load_final(final_dir: Path) -> FinalModel:
    """Load ``model.json`` + ``scaler.joblib`` + ``metadata.json`` from ``models/final``."""
    missing = [
        n for n in ("model.json", "scaler.joblib", "metadata.json") if not (final_dir / n).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Final model files {missing} not found in {final_dir}. "
            "Run: python -m turborul.pipelines.evaluate"
        )
    meta = json.loads((final_dir / "metadata.json").read_text())
    return FinalModel(
        load_xgb(final_dir / "model.json"), load_sklearn(final_dir / "scaler.joblib"), meta
    )
