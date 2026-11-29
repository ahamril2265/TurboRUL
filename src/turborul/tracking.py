"""MLflow helper: log params, metrics and artefacts for every run (local ``mlruns/`` store)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mlflow

from turborul.config import PROJECT_ROOT

EXPERIMENT_NAME = "turborul"


def setup_mlflow(tracking_dir: Path | None = None) -> None:
    """Point MLflow at a local SQLite database and select the project experiment.

    Run metadata (params, metrics) lives in ``<tracking_dir>/mlflow.db``; artefact files live in
    ``<tracking_dir>/mlruns``. (MLflow's plain file store is in maintenance mode.)
    """
    tracking_dir = tracking_dir or PROJECT_ROOT / "mlflow"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking_dir / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=(tracking_dir / "mlruns").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(
    run_name: str,
    params: Mapping[str, object],
    metrics: Mapping[str, float],
    artifacts: list[Path] | None = None,
    history: list[Mapping[str, float]] | None = None,
    tracking_dir: Path | None = None,
) -> str:
    """Create one MLflow run and return its id."""
    setup_mlflow(tracking_dir)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        for row in history or []:  # per-epoch curves: one point per step
            step = int(row["epoch"])
            curve = {f"epoch_{k}": float(v) for k, v in row.items() if k != "epoch"}
            mlflow.log_metrics(curve, step=step)  # prefixed: avoids clashing with final metrics
        for path in artifacts or []:
            mlflow.log_artifact(str(path))
        return run.info.run_id
