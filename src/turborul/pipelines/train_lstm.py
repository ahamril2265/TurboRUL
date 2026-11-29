"""Phase 5 pipeline: windows -> LSTM (3 seeds) -> metrics, curves, checkpoint, MLflow, results.

Run via:  python -m turborul.pipelines.train --model lstm
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from turborul.config import Config  # noqa: E402
from turborul.features.selection import FEATURE_COLS  # noqa: E402
from turborul.features.windows import last_windows, make_windows  # noqa: E402
from turborul.models.lstm_model import predict, train_lstm  # noqa: E402
from turborul.models.registry import model_path  # noqa: E402
from turborul.pipelines.train import metrics_from_predictions, update_results  # noqa: E402
from turborul.tracking import log_run  # noqa: E402

N_SEEDS = 3  # LSTM results vary with the seed; report the spread, not one lucky run


def _plot_curves(history: list[dict[str, float]], path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ep, [h["train_rmse"] for h in history], label="train RMSE")
    ax.plot(ep, [h["val_rmse"] for h in history], label="validation RMSE")
    ax.set(xlabel="epoch", ylabel="RMSE (cycles)", title="LSTM training curves (seed 42)")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run_lstm(cfg: Config) -> None:
    d = cfg.resolve(cfg.paths.processed_dir)
    read = lambda n: pd.read_parquet(d / f"{n}_{cfg.dataset}.parquet")  # noqa: E731
    train, val, test_full, test_last = (
        read("train"),
        read("val"),
        read("test_full"),
        read("test_last"),
    )
    W = cfg.window_size

    X_tr, y_tr, _ = make_windows(train, FEATURE_COLS, W)
    X_val, y_val, _ = make_windows(val, FEATURE_COLS, W)
    X_te, te_units = last_windows(test_full, FEATURE_COLS, W)
    test_last = test_last.set_index("unit_id").loc[te_units]  # align labels to window order
    print(f"windows: train {X_tr.shape}, val {X_val.shape}, test {X_te.shape}")

    reports = cfg.resolve(cfg.paths.reports_dir)
    ckpt = model_path(cfg.resolve(cfg.paths.models_dir), "lstm", cfg.dataset)
    per_seed: dict[int, dict[str, float]] = {}
    for i in range(N_SEEDS):
        seed = cfg.random_seed + i
        model, res = train_lstm(
            X_tr, y_tr, X_val, y_val, cfg.rul_cap, seed, ckpt if i == 0 else None
        )
        m = metrics_from_predictions(
            y_val, predict(model, X_val, cfg.rul_cap),
            test_last["true_rul"].to_numpy(), test_last["true_rul_capped"].to_numpy(),
            predict(model, X_te, cfg.rul_cap),
        )  # fmt: skip
        per_seed[seed] = m
        print(f"seed {seed}: best_epoch={res.best_epoch}/{len(res.history)} "
              f"val_rmse={m['val_rmse']:.2f} test_rmse={m['test_rmse']:.2f} "
              f"test_nasa={m['test_nasa_score']:.0f}")  # fmt: skip
        if i == 0:  # primary run: curves + results row + checkpoint
            curves = reports / "figures" / "lstm_training_curves.png"
            _plot_curves(res.history, curves)
            update_results("lstm", m, cfg)
            primary = (m, res, curves)
        params = {"model": "lstm", "seed": seed, "window": W, "hidden": 64, "layers": 2,
                  "dropout": 0.2, "lr": 1e-3, "batch_size": 256, "rul_cap": cfg.rul_cap,
                  "n_features": len(FEATURE_COLS), "best_epoch": res.best_epoch}  # fmt: skip
        arts = [reports / "results.md"] + ([primary[2], ckpt] if i == 0 else [])
        log_run(f"lstm_seed{seed}", params, m, arts, history=res.history)

    keys = list(per_seed[cfg.random_seed])
    mean = {k: float(np.mean([per_seed[s][k] for s in per_seed])) for k in keys}
    std = {k: float(np.std([per_seed[s][k] for s in per_seed])) for k in keys}
    update_results(f"lstm_mean_{N_SEEDS}_seeds", mean, cfg)
    print(
        f"mean over {N_SEEDS} seeds: "
        f"test_rmse={mean['test_rmse']:.2f} +/- {std['test_rmse']:.2f}  "
        f"test_nasa={mean['test_nasa_score']:.0f} +/- {std['test_nasa_score']:.0f}"
    )
    (reports / "lstm_seed_stats.json").write_text(
        json.dumps({"mean": mean, "std": std, "per_seed": per_seed}, indent=2)
    )
