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

## D-5: RUL cap = 125
- Phase: 2
- Decision: Training labels are `min(RUL, 125)` (value from `configs/config.yaml`).
- Alternatives considered: no cap (raw linear RUL); other caps (e.g. 100, 130, 150).
- Why: Phase 1 plots show sensors are flat early in life and bend only in roughly the last
  100-150 cycles (`eda_sensor_trends.png`), and 125 is the standard value in the C-MAPSS
  literature. Engine lifetimes are 128-362 cycles, so every engine still has a ramp. The cap is a
  hyper-parameter; Phase 3/4 may compare 100/125/150 using validation engines.

## D-6: Min-Max scaler (0-1), fit on training engines only
- Phase: 2
- Decision: `MinMaxScaler` fit on the 80 training engines, applied to val and test, saved to
  `models/scaler_FD001.joblib`. No clipping of out-of-range values.
- Alternatives considered: StandardScaler; scaling per engine; clipping val/test to [0, 1].
- Why: Min-Max is the common choice for LSTM inputs on C-MAPSS and keeps all inputs on the same
  range. Verified: 3 of 4,070 validation rows fall slightly outside [0, 1], which is expected
  and harmless. Clipping would hide genuine out-of-range degradation.

## D-7: Validation split by engine, 80/20, seed 42
- Phase: 2
- Decision: `GroupShuffleSplit` on `unit_id`, `val_fraction=0.2`, `random_state=42`
  -> 80 train engines (16,561 rows), 20 val engines (4,070 rows), zero overlap (tested).
- Alternatives considered: random row split; K-fold by engine (more robust, more costly).
- Why: Rows within an engine are near-duplicates, so a row split leaks. A single grouped split
  is enough for now; grouped K-fold can be added in Phase 4 tuning.

## D-8: Test labels - keep raw and capped true RUL
- Phase: 2
- Decision: `test_last_FD001.parquet` stores both `true_rul` (raw) and `true_rul_capped`. Raw is
  the primary evaluation target (it is what NASA's score is defined on).
- Alternatives considered: capping the test labels only.
- Why: 11 of 100 test engines have a true RUL above 125 (max 145). A model trained on capped
  labels cannot predict >125, so it will carry an irreducible error on those engines. Having both
  columns lets Phase 6 report the effect honestly.

## D-9: MLflow backend = local SQLite (`mlflow.db`) + `mlruns/` artefacts
- Phase: 3
- Decision: Tracking URI `sqlite:///mlflow.db` in the project root, artefacts in `mlruns/`; both
  gitignored. Logging goes through `turborul.tracking.log_run`.
- Alternatives considered: plain file store (`./mlruns`, what the spec said); an MLflow server.
- Why: With the pinned MLflow 3.18, the plain file store raises an exception unless the opt-out
  `MLFLOW_ALLOW_FILE_STORE=true` is set (it is in maintenance mode; verified by running it).
  SQLite is still fully local with no server, and the same DB works with `mlflow ui` and the
  docker-compose MLflow service in Phase 9.

## D-10: Evaluation protocol for baselines
- Phase: 3
- Decision: Models train on every cycle of the 80 training engines (target: capped RUL). Validation
  = all cycles of 20 val engines vs capped RUL (report RMSE, MAE, mean NASA score per row). Test =
  last cycle of each of 100 test engines vs raw true RUL (RMSE, MAE, total NASA score), plus RMSE vs
  capped true RUL. Predictions are clipped to >= 0.
- Alternatives considered: training only on last-cycle rows (just 80 samples, far too few);
  scoring validation at randomly chosen cut points (closer to test, more machinery).
- Why: The spec's "last-cycle sensor values" refers to the input at prediction time (the single
  current row). Total NASA score depends on the number of samples, so validation uses the per-row
  mean and only the 100-engine test total is comparable to published numbers. Validation at
  every cycle includes many easy early-life rows, so it is not a perfect proxy for test; to be
  revisited in Phase 6.
- Observation: baseline Test RMSE (raw / capped y) are 43.1 / 42.0 (mean), 21.9 / 20.8 (linear),
  17.9 / 16.8 (RF), see `reports/results.md`. No fitting was done on test data.
