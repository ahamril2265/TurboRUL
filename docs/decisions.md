# Decision Log

Format: one entry per non-trivial choice.

## D-1: Python 3.11 in a `uv`-managed virtualenv
- Phase: 0
- Decision: Use CPython 3.11 via `uv venv --python 3.11` (.venv in the project root).
- Alternatives considered: system Python 3.13 (what is installed on the machine).
- Why: The spec targets 3.11, and ML libraries (PyTorch, SHAP, XGBoost) have the most mature
  wheels for it. `uv` downloads 3.11 without touching the system Python.

## D-2: src/ layout with setuptools and an editable install
- Phase: 0
- Decision: Package lives in `src/turborul`, installed with `pip install -e .`.
- Alternatives considered: flat layout; manipulating `PYTHONPATH`.
- Why: Prevents accidentally importing local files instead of the installed package, and makes
  tests and the CLI use the same import path.

## D-3: Download C-MAPSS from NASA's official link, extract only FD00x txt files
- Phase: 1
- Decision: `download.py` fetches `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` (~12 MB) and
  writes only `train_/test_/RUL_FD00[1-4].txt` flat into `data/raw/`. If it fails, a clear
  error tells the user to place the files manually.
- Alternatives considered: Kaggle mirror (needs an account/API key); extracting the whole zip.
- Why: No credentials needed; whitelisting file names stops a malformed archive from writing
  elsewhere. All four sub-datasets are stored now so Phase 11 needs no re-download.

## D-4: Sensors and settings to drop (FD001)
- Phase: 1
- Decision: Drop `op_setting_3, s1, s5, s10, s16, s18, s19` (std = 0 in train) and `s6` (only 2
  distinct values, correlation with time-to-failure −0.13). Keep 14 sensors:
  `s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`.
  `op_setting_1/2` are not used as features for now (single operating condition in FD001); revisit
  in Phase 11.
- Alternatives considered: (a) a relative-spread rule (std/mean < 1e-3); (b) keeping all columns.
- Why: The EDA notebook computed the lists from data (not assumed). Rule (a) was tried first and
  wrongly flagged s2/s8/s13, which have 310/53/56 distinct values and |corr| ≈ 0.56–0.61 with
  time-to-failure and clear trends in `eda_sensor_trends.png`, so the final rule is
  "std = 0 or ≤ 10 distinct values". Note s9 and s14 are correlated at 0.96; both are kept for now
  and can be revisited in Phase 4 (feature importance). Evidence: `notebooks/01_eda.ipynb`,
  `reports/figures/eda_*.png`.
