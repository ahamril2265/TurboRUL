"""Request / response schemas for the inference API (validated by pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from turborul.features.tabular import WINDOWS

MIN_CYCLES = max(WINDOWS)  # longest rolling window: fewer cycles cannot produce full features
MAX_CYCLES = 2000
MAX_BATCH = 100

_Reading = Field(allow_inf_nan=False)  # NaN / inf sensor values are rejected


class SensorReading(BaseModel):
    """One cycle of RAW (unscaled) sensor values for one engine.

    Only the 14 sensors the model uses are required (see docs/decisions.md D-4); other columns
    such as ``op_setting_*`` or unused sensors are accepted and ignored.
    """

    model_config = ConfigDict(extra="ignore")

    cycle: int = Field(ge=1, description="Operating cycle number of the engine (1 = first)")
    s2: float = _Reading
    s3: float = _Reading
    s4: float = _Reading
    s7: float = _Reading
    s8: float = _Reading
    s9: float = _Reading
    s11: float = _Reading
    s12: float = _Reading
    s13: float = _Reading
    s14: float = _Reading
    s15: float = _Reading
    s17: float = _Reading
    s20: float = _Reading
    s21: float = _Reading


class PredictRequest(BaseModel):
    """Recent history of one engine, oldest cycle first."""

    unit_id: str | int | None = Field(None, description="Your identifier for the engine")
    readings: list[SensorReading] = Field(
        min_length=MIN_CYCLES,
        max_length=MAX_CYCLES,
        description=f"At least {MIN_CYCLES} consecutive cycles",
    )

    @field_validator("readings")
    @classmethod
    def _consecutive_cycles(cls, readings: list[SensorReading]) -> list[SensorReading]:
        cycles = [r.cycle for r in readings]
        for prev, cur in zip(cycles, cycles[1:], strict=False):
            if cur != prev + 1:
                raise ValueError(
                    "cycles must be consecutive and in increasing order "
                    f"(found {cur} after {prev}); the model's rolling features assume this"
                )
        return readings


class PredictionResponse(BaseModel):
    unit_id: str | int | None
    predicted_rul: float = Field(description="Predicted remaining useful life, in cycles")
    status: Literal["healthy", "warning", "critical"]
    model_version: str
    n_cycles_received: int


class BatchRequest(BaseModel):
    units: list[PredictRequest] = Field(min_length=1, max_length=MAX_BATCH)

    @model_validator(mode="after")
    def _ids_present_and_unique(self) -> BatchRequest:
        ids = [u.unit_id for u in self.units]
        if any(i is None for i in ids):
            raise ValueError("every unit in a batch needs a unit_id")
        if len(set(ids)) != len(ids):
            raise ValueError("unit_id values in a batch must be unique")
        return self


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str
    model_name: str


class ThresholdsInfo(BaseModel):
    healthy_above: float
    critical_below: float


class ModelInfoResponse(BaseModel):
    """What the deployed model is and how well it did (from ``models/final/metadata.json``)."""

    model_name: str
    model_version: str
    dataset: str
    rul_cap: int
    min_cycles_required: int
    n_features: int
    sensors: list[str]
    metrics: dict[str, float]
    thresholds: ThresholdsInfo
