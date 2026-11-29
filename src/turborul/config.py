"""Load and validate the project configuration (configs/config.yaml).

Why pydantic? A typo like ``rul_cap: "125 "`` or ``val_fraction: 1.5`` fails
loudly at start-up instead of silently corrupting an experiment later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

# src/turborul/config.py -> project root is three parents up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class PathsConfig(BaseModel):
    """Directories used by the pipeline, relative to the project root."""

    raw_dir: Path = Path("data/raw")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")


class HealthConfig(BaseModel):
    """RUL thresholds (cycles) that map a prediction to a status."""

    healthy_above: float = 80.0  # RUL > this  -> "healthy"
    critical_below: float = 30.0  # RUL < this  -> "critical"; in between -> "warning"

    @model_validator(mode="after")
    def _ordered(self) -> HealthConfig:
        if self.critical_below >= self.healthy_above:
            raise ValueError("critical_below must be smaller than healthy_above")
        return self


class Config(BaseModel):
    """Top-level project configuration."""

    paths: PathsConfig = PathsConfig()
    dataset: Literal["FD001", "FD002", "FD003", "FD004"] = "FD001"
    rul_cap: int = Field(125, gt=0, description="Upper clip for piecewise-linear RUL")
    window_size: int = Field(30, gt=1, description="Cycles per sliding window")
    random_seed: int = 42
    final_model: str = "xgb_default"  # artefact name under models/, served by the API
    val_fraction: float = Field(0.2, gt=0.0, lt=1.0, description="Share of engines held out")
    health: HealthConfig = HealthConfig()

    def resolve(self, path: Path) -> Path:
        """Return ``path`` as an absolute path anchored at the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read a YAML file and return a validated :class:`Config`."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(**raw)
