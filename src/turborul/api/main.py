"""FastAPI inference service.

Run:  uvicorn turborul.api.main:app --port 8000      (docs at http://localhost:8000/docs)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request

from turborul.api.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    PredictRequest,
    ThresholdsInfo,
)
from turborul.config import Config, HealthConfig, load_config
from turborul.models.registry import FinalModel, load_final


def health_status(rul: float, thresholds: HealthConfig) -> str:
    """healthy if RUL > healthy_above, critical if RUL < critical_below, otherwise warning."""
    if rul > thresholds.healthy_above:
        return "healthy"
    if rul < thresholds.critical_below:
        return "critical"
    return "warning"


def _predict_one(req: PredictRequest, model: FinalModel, cfg: Config) -> PredictionResponse:
    df = pd.DataFrame([r.model_dump() for r in req.readings])
    rul = model.predict_rul(df)
    return PredictionResponse(
        unit_id=req.unit_id,
        predicted_rul=round(rul, 2),
        status=health_status(rul, cfg.health),
        model_version=model.version,
        n_cycles_received=len(req.readings),
    )


def create_app(final_dir: Path | None = None, cfg: Config | None = None) -> FastAPI:
    """App factory: the model is loaded once at startup (lifespan), not per request."""
    cfg = cfg or load_config()
    final_dir = final_dir or cfg.resolve(cfg.paths.models_dir) / "final"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = load_final(final_dir)  # fails fast with a clear message if missing
        yield

    app = FastAPI(
        title="TurboRUL API",
        description="Predict turbofan engine Remaining Useful Life from recent sensor data.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        model: FinalModel = request.app.state.model
        return HealthResponse(
            status="ok", model_version=model.version, model_name=model.meta["model_name"]
        )

    @app.get("/model", response_model=ModelInfoResponse)
    def model_info(request: Request) -> ModelInfoResponse:
        model: FinalModel = request.app.state.model
        m = model.meta
        return ModelInfoResponse(
            model_name=m["model_name"],
            model_version=model.version,
            dataset=m.get("dataset", cfg.dataset),
            rul_cap=m["rul_cap"],
            min_cycles_required=model.min_cycles,
            n_features=len(m["features"]),
            sensors=model.sensors,
            metrics=m.get("metrics", {}),
            thresholds=ThresholdsInfo(**cfg.health.model_dump()),
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(req: PredictRequest, request: Request) -> PredictionResponse:
        return _predict_one(req, request.app.state.model, cfg)

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest, request: Request) -> BatchResponse:
        model = request.app.state.model
        return BatchResponse(predictions=[_predict_one(u, model, cfg) for u in req.units])

    return app


app = create_app()
