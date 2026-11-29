"""Phase 4 pipeline: default XGBoost, Optuna-tuned XGBoost, SHAP, MLflow + results table.

Run via:  python -m turborul.pipelines.train --model xgb [--trials 30]
"""

from __future__ import annotations

import json

from turborul.config import Config
from turborul.models.registry import model_path, save_xgb
from turborul.models.xgb_model import (
    DEFAULT_PARAMS,
    FEATURES,
    build_data,
    fit_with_early_stopping,
    shap_plots,
    tune,
)
from turborul.pipelines.train import evaluate, update_results
from turborul.tracking import log_run


def _fmt(m: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.2f}" for k, v in m.items() if k != "test_nasa_score_mean")


def run_xgb(cfg: Config, n_trials: int = 30) -> None:
    data = build_data(cfg)
    reports = cfg.resolve(cfg.paths.reports_dir)
    base_params = {"dataset": cfg.dataset, "rul_cap": cfg.rul_cap, "seed": cfg.random_seed,
                   "n_features": len(FEATURES)}  # fmt: skip

    # 1) Default hyper-parameters + early stopping on the validation engines.
    default = fit_with_early_stopping(cfg, data, **DEFAULT_PARAMS)
    m_def = evaluate(default, data, FEATURES)
    models_dir = cfg.resolve(cfg.paths.models_dir)
    save_xgb(default, model_path(models_dir, "xgb_default", cfg.dataset))
    update_results("xgb_default", m_def, cfg)
    results_md = reports / "results.md"
    default_params = {**base_params, **DEFAULT_PARAMS, "best_iteration": default.best_iteration}
    log_run("xgb_default", default_params, m_def, [results_md])
    print("xgb_default", _fmt(m_def), "best_iter", default.best_iteration)

    # 2) Optuna search (GroupKFold by engine on the training engines only).
    study = tune(cfg, data["train"], n_trials=n_trials)
    best = study.best_params
    print(f"optuna best CV RMSE={study.best_value:.3f} params={best}")
    trials_csv = reports / "optuna_trials_xgb.csv"
    study.trials_dataframe().to_csv(trials_csv, index=False)

    # 3) Refit with the best params; early stopping on val guards the tree count.
    tuned = fit_with_early_stopping(cfg, data, **best)
    m_tuned = evaluate(tuned, data, FEATURES)
    update_results("xgb_tuned", m_tuned, cfg)
    tuned_path = model_path(models_dir, "xgb_tuned", cfg.dataset)
    save_xgb(tuned, tuned_path, {"params": best, "features": FEATURES, "cv_rmse": study.best_value})

    # 4) SHAP explanations of the tuned model.
    figs = shap_plots(tuned, data, reports / "figures", cfg.random_seed)

    log_run(
        "xgb_tuned",
        {**base_params, **best, "n_trials": n_trials, "best_iteration": tuned.best_iteration},
        {**m_tuned, "cv_rmse": study.best_value},
        [results_md, trials_csv, tuned_path, *figs],
    )
    print("xgb_tuned  ", _fmt(m_tuned), "best_iter", tuned.best_iteration)
    (reports / "xgb_best_params.json").write_text(json.dumps(best, indent=2))
