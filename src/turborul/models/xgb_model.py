"""XGBoost on rolling features: default fit, Optuna tuning (GroupKFold by engine), SHAP plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write figures to files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from turborul.config import Config  # noqa: E402
from turborul.evaluation.metrics import rmse  # noqa: E402
from turborul.features.tabular import add_rolling_features, feature_names  # noqa: E402

FEATURES = feature_names()
LABEL_COLS = ["rul", "true_rul", "true_rul_capped"]


def build_data(cfg: Config) -> dict[str, pd.DataFrame]:
    """Load processed (already scaled) splits and add rolling features to each.

    Features are computed per split and per engine, so no information crosses engines or splits.
    Test: features are computed on the FULL test trajectory (so windows see the real history),
    then only the last cycle of each engine is kept and joined to its true RUL.
    """
    d = cfg.resolve(cfg.paths.processed_dir)
    read = lambda n: pd.read_parquet(d / f"{n}_{cfg.dataset}.parquet")  # noqa: E731
    train, val = add_rolling_features(read("train")), add_rolling_features(read("val"))
    test_feat = add_rolling_features(read("test_full"))
    last = test_feat.loc[test_feat.groupby("unit_id")["cycle"].idxmax()]
    labels = read("test_last")[["unit_id", "true_rul", "true_rul_capped"]]
    test_last = last.merge(labels, on="unit_id", validate="one_to_one").reset_index(drop=True)
    return {"train": train, "val": val, "test_last": test_last}


def make_model(cfg: Config, **params) -> XGBRegressor:
    base = {"tree_method": "hist", "n_jobs": -1, "random_state": cfg.random_seed}
    return XGBRegressor(**{**base, **params})


DEFAULT_PARAMS = {"n_estimators": 2000, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
                  "colsample_bytree": 0.8}  # fmt: skip


def fit_with_early_stopping(
    cfg: Config, data: dict[str, pd.DataFrame], rounds: int = 50, **params
) -> XGBRegressor:
    """Fit on train; stop adding trees when validation RMSE hasn't improved for ``rounds`` trees.

    Overfitting note: boosting keeps reducing *training* error forever; early stopping picks the
    tree count where *held-out engines* stop improving. (This makes validation slightly optimistic
    because it chooses the stopping point - the untouched test set is the honest number.)
    """
    model = make_model(cfg, early_stopping_rounds=rounds, **params)
    model.fit(
        data["train"][FEATURES],
        data["train"]["rul"],
        eval_set=[(data["val"][FEATURES], data["val"]["rul"])],
        verbose=False,
    )
    return model


def tune(cfg: Config, train: pd.DataFrame, n_trials: int = 30, n_splits: int = 5) -> optuna.Study:
    """Optuna search; each trial is scored by GroupKFold CV where folds hold out whole engines."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y, groups = train[FEATURES], train["rul"], train["unit_id"]
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        }
        scores = []
        for tr_idx, va_idx in folds:
            m = make_model(cfg, **params)
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx], verbose=False)
            scores.append(rmse(y.iloc[va_idx], np.clip(m.predict(X.iloc[va_idx]), 0, None)))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.random_seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study


def shap_plots(
    model: XGBRegressor, data: dict[str, pd.DataFrame], fig_dir: Path, seed: int
) -> list[Path]:
    """Global importance (bar + beeswarm on validation rows) and one test-engine explanation."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(model)
    val_sample = data["val"][FEATURES].sample(n=1500, random_state=seed)
    exp = explainer(val_sample)
    paths = []

    plt.figure()
    shap.plots.bar(exp, max_display=20, show=False)
    paths.append(fig_dir / "shap_global_bar.png")
    plt.savefig(paths[-1], dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.plots.beeswarm(exp, max_display=15, show=False)
    paths.append(fig_dir / "shap_global_beeswarm.png")
    plt.savefig(paths[-1], dpi=120, bbox_inches="tight")
    plt.close()

    # One engine: the test engine whose true RUL is closest to 40 cycles (close to failure).
    test = data["test_last"]
    row = test.iloc[[int((test["true_rul"] - 40).abs().argmin())]]
    local = explainer(row[FEATURES])
    plt.figure()
    shap.plots.waterfall(local[0], max_display=12, show=False)
    paths.append(fig_dir / "shap_engine_waterfall.png")
    plt.savefig(paths[-1], dpi=120, bbox_inches="tight")
    plt.close()
    print(
        f"SHAP engine: unit_id={int(row['unit_id'].iloc[0])} true_rul={row['true_rul'].iloc[0]} "
        f"pred={float(model.predict(row[FEATURES])[0]):.1f}"
    )
    return paths
