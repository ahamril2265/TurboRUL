"""Evaluate ALL saved models with one protocol and refresh ``reports/results.md``.

Run via:  python -m turborul.pipelines.evaluate

For every model it predicts every cycle of the validation engines and of the full test
trajectories, then
  * scores validation (all cycles vs capped RUL) and test (last cycle per engine vs true RUL),
  * saves per-row predictions to ``data/processed/preds_*.parquet`` for error analysis.
It re-uses the same scoring function as training, so the numbers must match the training logs;
the script prints any difference as a reproducibility check.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from turborul.config import Config, load_config
from turborul.features.selection import FEATURE_COLS
from turborul.features.tabular import WINDOWS, add_rolling_features
from turborul.features.windows import make_windows
from turborul.models.lstm_model import predict as lstm_predict
from turborul.models.registry import load_lstm, load_sklearn, load_xgb, model_path
from turborul.models.xgb_model import FEATURES
from turborul.pipelines.train import metrics_from_predictions, update_results

MODEL_NAMES = [
    "baseline_mean",
    "baseline_linear",
    "baseline_rf",
    "xgb_default",
    "xgb_tuned",
    "lstm",
]


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)


def load_frames(cfg: Config) -> dict[str, pd.DataFrame]:
    """Processed val rows and full test trajectories, with true-RUL columns added.

    For test engines the true RUL at cycle c is ``true_rul_last + (last_cycle - c)`` (the engine
    degrades one cycle per cycle); ``rul`` is that value capped like the training labels.
    """
    d = cfg.resolve(cfg.paths.processed_dir)
    read = lambda n: pd.read_parquet(d / f"{n}_{cfg.dataset}.parquet")  # noqa: E731
    val = _sorted(read("val"))
    test = _sorted(read("test_full"))
    last = read("test_last").set_index("unit_id")["true_rul"]
    last_cycle = test.groupby("unit_id")["cycle"].transform("max")
    test["true_rul"] = test["unit_id"].map(last) + (last_cycle - test["cycle"])
    test["rul"] = test["true_rul"].clip(upper=cfg.rul_cap)
    test["is_last"] = test["cycle"] == last_cycle
    return {"val": val, "test": test}


def predict_rows(name: str, cfg: Config, frames: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Per-row RUL predictions (cycles, clipped at 0) for the val and test frames."""
    models_dir = cfg.resolve(cfg.paths.models_dir)
    path = model_path(models_dir, name, cfg.dataset)
    out: dict[str, np.ndarray] = {}
    if name.startswith("baseline_"):
        model = load_sklearn(path)
        for split, df in frames.items():
            out[split] = model.predict(df[FEATURE_COLS])
    elif name.startswith("xgb_"):
        model = load_xgb(path)
        for split, df in frames.items():
            out[split] = model.predict(add_rolling_features(df)[FEATURES])  # df is sorted already
    elif name == "lstm":
        model, ckpt = load_lstm(path)
        for split, df in frames.items():
            X, _, _ = make_windows(df, FEATURE_COLS, ckpt["window"], label_col=None)
            out[split] = lstm_predict(model, X, ckpt["rul_cap"])
    else:
        raise ValueError(name)
    return {k: np.clip(v, 0, None) for k, v in out.items()}


def run(cfg: Config | None = None) -> dict[str, dict[str, float]]:
    cfg = cfg or load_config()
    frames = load_frames(cfg)
    reports = cfg.resolve(cfg.paths.reports_dir)
    old = json.loads((reports / "results.json").read_text())
    last = frames["test"][frames["test"]["is_last"]]
    cap = cfg.rul_cap
    val_out = frames["val"][["unit_id", "cycle", "rul"]].copy()
    test_out = frames["test"][["unit_id", "cycle", "true_rul", "rul", "is_last"]].copy()
    results: dict[str, dict[str, float]] = {}

    for name in MODEL_NAMES:
        pred = predict_rows(name, cfg, frames)
        val_out[name], test_out[name] = pred["val"], pred["test"]
        test_last_pred = pred["test"][frames["test"]["is_last"].to_numpy()]
        m = metrics_from_predictions(
            frames["val"]["rul"], pred["val"],
            last["true_rul"], last["true_rul"].clip(upper=cap), test_last_pred,
        )  # fmt: skip
        results[name] = m
        update_results(name, m, cfg)
        prev = old.get(name)
        diff = max(abs(m[k] - prev[k]) for k in prev) if prev else float("nan")
        print(f"{name:16s} val_rmse={m['val_rmse']:.2f} test_rmse={m['test_rmse']:.2f} "
              f"test_mae={m['test_mae']:.2f} test_nasa={m['test_nasa_score']:.1f}  "
              f"(max diff vs training log: {diff:.3f})")  # fmt: skip

    proc = cfg.resolve(cfg.paths.processed_dir)
    val_out.to_parquet(proc / f"preds_val_{cfg.dataset}.parquet", index=False)
    test_out.to_parquet(proc / f"preds_test_{cfg.dataset}.parquet", index=False)
    export_final(cfg, results[cfg.final_model])
    print(f"exported final model: {cfg.final_model} -> models/final/")
    return results


def export_final(cfg: Config, metrics: dict[str, float]) -> None:
    """Copy the chosen model + scaler + metadata to ``models/final/`` for the API (Phase 7)."""
    if cfg.final_model not in MODEL_NAMES or not cfg.final_model.startswith("xgb_"):
        raise ValueError("export_final currently supports the XGBoost models")
    models_dir = cfg.resolve(cfg.paths.models_dir)
    out = models_dir / "final"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(model_path(models_dir, cfg.final_model, cfg.dataset), out / "model.json")
    shutil.copy(models_dir / f"scaler_{cfg.dataset}.joblib", out / "scaler.joblib")
    meta = {
        "model_name": cfg.final_model,
        "version": "0.1.0",
        "dataset": cfg.dataset,
        "rul_cap": cfg.rul_cap,
        "sensors": FEATURE_COLS,
        "rolling_windows": list(WINDOWS),
        "min_cycles_required": max(WINDOWS),
        "features": FEATURES,
        "metrics": {k: round(v, 3) for k, v in metrics.items()},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    run()
