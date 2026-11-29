"""Fetch the NASA C-MAPSS files into ``data/raw`` (or verify they are already there)."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

from turborul.config import Config, load_config

# Official NASA open-data link for the C-MAPSS archive (~12 MB).
CMAPSS_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
_WANTED = re.compile(r"^(train|test|RUL)_FD00[1-4]\.txt$")


def expected_files(dataset: str) -> list[str]:
    """File names needed for one sub-dataset, e.g. ``FD001``."""
    return [f"train_{dataset}.txt", f"test_{dataset}.txt", f"RUL_{dataset}.txt"]


def missing_files(raw_dir: Path, dataset: str) -> list[str]:
    """Return the expected files that are not present in ``raw_dir``."""
    return [f for f in expected_files(dataset) if not (raw_dir / f).exists()]


def download_cmapss(raw_dir: Path, url: str = CMAPSS_URL) -> None:
    """Download the zip and extract only the train/test/RUL text files.

    Only files whose *base name* matches the expected pattern are written, and always flat into
    ``raw_dir`` -- so a malformed archive cannot write outside that folder.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if _WANTED.match(base):
                (raw_dir / base).write_bytes(zf.read(name))


def ensure_raw_data(cfg: Config | None = None) -> Path:
    """Make sure the raw files for ``cfg.dataset`` exist; download if not.

    Raises a clear error with manual instructions if the download fails.
    """
    cfg = cfg or load_config()
    raw_dir = cfg.resolve(cfg.paths.raw_dir)
    if not missing_files(raw_dir, cfg.dataset):
        return raw_dir
    try:
        download_cmapss(raw_dir)
    except Exception as exc:  # network down, URL moved, bad zip ...
        raise RuntimeError(
            f"Could not download C-MAPSS automatically ({exc}).\n"
            f"Please download it manually (NASA PCoE repository, or Kaggle: 'NASA CMAPSS') and "
            f"place {expected_files(cfg.dataset)} in {raw_dir}"
        ) from exc
    still_missing = missing_files(raw_dir, cfg.dataset)
    if still_missing:
        raise RuntimeError(f"Archive did not contain {still_missing}; place them in {raw_dir}")
    return raw_dir


if __name__ == "__main__":
    print(f"Raw data ready in: {ensure_raw_data()}")
