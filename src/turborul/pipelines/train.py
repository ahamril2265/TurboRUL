"""Train and evaluate models, logging to MLflow and ``reports/results.md``.

Usage:  python -m turborul.pipelines.train --model baselines
        python -m turborul.pipelines.train --model rf
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from turborul.config import Config, load_config
from turborul.evaluation.metrics import all_metrics
from turborul.features.selection import FEATURE_COLS
from turborul.models.baselines import BASELINE_NAMES, build_baseline
from turborul.models.registry import model_path, save_sklearn
from turborul.tracking import log_run

RESULT_COLS = [
    ("val_rmse", "Val RMSE"),
    ("val_mae", "Val MAE"),
    ("val_nasa_score_mean", "Val NASA (mean/row)"),
    ("test_rmse", "Test RMSE"),
    ("test_mae", "Test MAE"),
    ("test_nasa_score", "Test NASA (sum)"),
    ("test_rmse_capped", "Test RMSE (capped y)"),
]


def load_processed(cfg: Config) -> dict[str, pd.DataFrame]:
    d = cfg.resolve(cfg.paths.processed_dir)
    return {
        n: pd.read_parquet(d / f"{n}_{cfg.dataset}.parquet") for n in ("train", "val", "test_last")
    }


def metrics_from_predictions(
    val_true, val_pred, test_true, test_true_capped, test_pred
) -> dict[str, float]:
    """The one place that defines how every model is scored (clipping predictions at 0)."""
    val_pred, test_pred = np.clip(val_pred, 0, None), np.clip(test_pred, 0, None)
    m = {f"val_{k}": v for k, v in all_metrics(val_true, val_pred).items()}
    m.update({f"test_{k}": v for k, v in all_metrics(test_true, test_pred).items()})
    m["test_rmse_capped"] = all_metrics(test_true_capped, test_pred)["rmse"]
    return m


def evaluate(
    model, data: dict[str, pd.DataFrame], cols: list[str] = FEATURE_COLS
) -> dict[str, float]:
    """Validation: every cycle of held-out engines vs capped RUL.
    Test: last cycle of each test engine vs raw true RUL (official protocol); also vs capped."""
    val, test = data["val"], data["test_last"]
    return metrics_from_predictions(
        val["rul"], model.predict(val[cols]),
        test["true_rul"], test["true_rul_capped"], model.predict(test[cols]),
    )  # fmt: skip


def update_results(name: str, metrics: dict[str, float], cfg: Config) -> None:
    """Merge one model's metrics into reports/results.json and re-render reports/results.md."""
    reports = cfg.resolve(cfg.paths.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    jpath = reports / "results.json"
    results = json.loads(jpath.read_text()) if jpath.exists() else {}
    results[name] = {k: round(v, 3) for k, v in metrics.items()}
    jpath.write_text(json.dumps(results, indent=2))

    header = "| Model | " + " | ".join(label for _, label in RESULT_COLS) + " |"
    sep = "|" + "---|" * (len(RESULT_COLS) + 1)
    rows = [
        f"| {n} | " + " | ".join(f"{r.get(k, float('nan')):.2f}" for k, _ in RESULT_COLS) + " |"
        for n, r in results.items()
    ]
    note = (
        "Val = 20 held-out training engines, all cycles, vs RUL capped at "
        f"{cfg.rul_cap}. Test = official FD001 test set, last cycle of each of 100 engines, vs raw "
        "true RUL (NASA score = sum over engines; lower is better for every column).\n"
    )
    (reports / "results.md").write_text(
        "# Results\n\n" + note + "\n" + "\n".join([header, sep, *rows]) + "\n"
    )


def run_baseline(name: str, cfg: Config, data: dict[str, pd.DataFrame]) -> dict[str, float]:
    model = build_baseline(name, cfg.random_seed)
    model.fit(data["train"][FEATURE_COLS], data["train"]["rul"])
    metrics = evaluate(model, data)
    save_sklearn(
        model, model_path(cfg.resolve(cfg.paths.models_dir), f"baseline_{name}", cfg.dataset)
    )
    params = {"model": name, "rul_cap": cfg.rul_cap, "seed": cfg.random_seed,
              "n_features": len(FEATURE_COLS), "dataset": cfg.dataset}  # fmt: skip
    update_results(f"baseline_{name}", metrics, cfg)
    results_md = cfg.resolve(cfg.paths.reports_dir) / "results.md"
    log_run(f"baseline_{name}", params, metrics, artifacts=[results_md])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="baselines", choices=[*BASELINE_NAMES, "baselines", "xgb", "lstm"]
    )
    parser.add_argument("--trials", type=int, default=30, help="Optuna trials (xgb only)")
    args = parser.parse_args()
    cfg = load_config()
    if args.model == "xgb":
        from turborul.pipelines.train_xgb import run_xgb

        run_xgb(cfg, args.trials)
        return
    if args.model == "lstm":
        from turborul.pipelines.train_lstm import run_lstm

        run_lstm(cfg)
        return
    data = load_processed(cfg)
    names = BASELINE_NAMES if args.model == "baselines" else (args.model,)
    for name in names:
        m = run_baseline(name, cfg, data)
        print(f"{name:8s} " + "  ".join(f"{k}={v:.2f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
