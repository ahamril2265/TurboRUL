"""Parse raw C-MAPSS text files into named DataFrames and cache them as Parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from turborul.config import Config, load_config
from turborul.data.download import ensure_raw_data

ID_COLS = ["unit_id", "cycle"]
SETTING_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ID_COLS + SETTING_COLS + SENSOR_COLS  # 26 columns


def read_cmapss(path: Path) -> pd.DataFrame:
    """Read a train/test file: whitespace-separated, no header, 26 columns.

    The raw files end each line with trailing spaces, which creates empty extra columns; we keep
    only the first 26.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    df["unit_id"] = df["unit_id"].astype("int32")
    df["cycle"] = df["cycle"].astype("int32")
    return df


def read_rul(path: Path) -> pd.DataFrame:
    """Read the true-RUL file: one value per test engine, in engine order (1..N)."""
    rul = pd.read_csv(path, sep=r"\s+", header=None, engine="python").iloc[:, 0]
    return pd.DataFrame({"unit_id": range(1, len(rul) + 1), "true_rul": rul.to_numpy()})


def load_and_cache(cfg: Config | None = None) -> dict[str, pd.DataFrame]:
    """Parse train/test/RUL for ``cfg.dataset`` and write them to ``data/interim`` as Parquet."""
    cfg = cfg or load_config()
    raw_dir = ensure_raw_data(cfg)
    out_dir = cfg.resolve(cfg.paths.interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = cfg.dataset
    frames = {
        "train": read_cmapss(raw_dir / f"train_{ds}.txt"),
        "test": read_cmapss(raw_dir / f"test_{ds}.txt"),
        "rul": read_rul(raw_dir / f"RUL_{ds}.txt"),
    }
    for name, df in frames.items():
        df.to_parquet(out_dir / f"{name}_{ds}.parquet", index=False)
    return frames


def load_interim(split: str, cfg: Config | None = None) -> pd.DataFrame:
    """Load a cached Parquet split (``train``, ``test`` or ``rul``)."""
    cfg = cfg or load_config()
    return pd.read_parquet(cfg.resolve(cfg.paths.interim_dir) / f"{split}_{cfg.dataset}.parquet")


if __name__ == "__main__":
    for name, df in load_and_cache().items():
        print(f"{name}: {df.shape}")
