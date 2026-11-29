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

## D-11: Rolling features - windows 5/10/20, stats mean/std/min/max/slope, plus `cycle`
- Phase: 4
- Decision: 14 scaled sensors x 3 windows x 5 statistics + 14 raw sensors + `cycle` = 225 features,
  computed per engine over past cycles only (inclusive of the current one). Early cycles use the
  available partial history (min_periods=1; std and slope are 0 with a single sample).
- Alternatives considered: fixed windows only (drop first 19 cycles); raw sensors only; longer
  windows (30+); polyfit slope (slow).
- Why: Spec. Keeping early rows avoids throwing away training data, and test engines (min 31
  cycles) always have full windows at the evaluated last cycle. Slope is computed from rolling sums
  (exact closed form, verified by a test on a linear signal). No look-ahead is enforced by a test.
- Observation: SHAP shows `cycle` as the strongest feature (mean |SHAP| 8.4) followed by 5- and
  10-cycle sensor means, then 20-cycle slopes.

## D-12: XGBoost training and tuning protocol
- Phase: 4
- Decision: `xgb_default` = lr 0.05, depth 6, subsample/colsample 0.8, up to 2000 trees with early
  stopping (50 rounds) on the 20 validation engines. `xgb_tuned` = Optuna TPE (seed 42), 30
  trials, 5-fold GroupKFold by engine on the 80 training engines (objective: mean held-out RMSE),
  search space depth 3-9, lr 0.01-0.2 (log), trees 100-800, subsample 0.6-1, colsample 0.3-1.
  Best: depth 4, lr 0.0165, 700 trees, subsample 0.647, colsample 0.653 (CV RMSE 14.69); the
  final refit used early stopping on val and stopped at 471 trees.
- Alternatives considered: tuning on the validation split; more trials; GPU.
- Why: Tuning only on training engines keeps validation and test out of model selection (apart from
  the early-stopping point on validation).
- Observation (honest): tuned beat default on validation (RMSE 12.85 vs 13.01) but is slightly worse
  on the test set (15.94 vs 15.32 RMSE; NASA 417.6 vs 394.3). A paired bootstrap (D-24) puts the
  difference at -0.61 [-1.17, -0.02] in favour of the default, so tuning gave no gain and, if
  anything, a small loss on test. Both clearly beat the best baseline (RF: 17.86). The tuned model
  is saved as `models/xgb_tuned_FD001.json` (renamed in Phase 6); the choice of final model is
  deferred to Phase 6, not made by peeking at the test set.

## D-13: Window size 30, stride 1, edge padding at the start
- Phase: 5
- Decision: Windows of 30 cycles (config `window_size`) over the 14 scaled sensors, one per cycle
  (16,561 train / 4,070 val). Engines with fewer than 30 cycles so far get their FIRST row repeated
  at the start. Test uses only the last window per engine (every test engine has >= 31 cycles, so
  no test window is padded).
- Alternatives considered: zero padding; dropping the first 29 cycles of each engine; longer or
  shorter windows (not compared).
- Why: After Min-Max scaling 0 is a real sensor value, so zero padding would fake a reading.
  Keeping padded early windows keeps all 4,070 validation rows comparable with the XGBoost
  validation numbers. Window length was not tuned (spec default).

## D-14: LSTM architecture and training setup
- Phase: 5
- Decision: 2-layer LSTM, hidden 64, dropout 0.2 (between LSTM layers and before the output
  layer), last time step -> Linear -> 1. MSE on targets divided by the RUL cap (125); Adam lr 1e-3,
  batch 256, ReduceLROnPlateau (x0.5, patience 5), early stopping (patience 15) on validation RMSE
  in cycles, best weights restored. Deterministic seeds. Checkpoint: `models/lstm_FD001.pt` (seed
  42). Per-epoch curves are logged to MLflow as `epoch_*` metrics.
- Alternatives considered: 1D-CNN / CNN+LSTM (optional in spec, skipped); hyper-parameter tuning.
- Why: Spec defaults; no tuning was done, so the numbers are a first, untuned result. Scaling the
  target keeps the network output near 0-1.
- Observation: validation RMSE sits below training RMSE in `lstm_training_curves.png`. This is
  expected: the training figure is an average over the epoch with dropout active, validation is
  measured with dropout off. No overfitting is visible (both curves flatten together).

## D-15: Report LSTM over 3 seeds
- Phase: 5
- Decision: Train seeds 42, 43, 44 and report seed 42 (`lstm`) plus the mean (`lstm_mean_3_seeds`).
- Alternatives considered: a single run; picking the best seed.
- Why: Neural-net results depend on initialisation and batch order, and the test set has only 100
  engines. Choosing the best seed on test would be selection on the test set.
- Results (test RMSE / NASA): seed 42 15.07 / 421, seed 43 14.36 / 331, seed 44 14.82 / 376;
  mean 14.75 +/- 0.29 RMSE and 376 +/- 37 NASA. For comparison xgb_default is 15.32 / 394 and
  xgb_tuned 15.94 / 418 (single fit each). The LSTM is better on validation (11.5 vs 12.9 RMSE)
  and about 0.6 RMSE better on test on average (XGBoost's 15.32 is slightly above all three LSTM
  seeds, which range 14.36-15.07), but that gap is small relative to the uncertainty from having
  only 100 test engines (see D-24: the bootstrap interval for the difference contains zero), so the
  models are close; Phase 6 should look at where each one fails rather than declare a winner.

## D-16: Final model = `xgb_default` (XGBoost, default hyper-parameters, 112 trees)
- Phase: 6
- Decision: Serve XGBoost with the default parameters (lr 0.05, depth 6, subsample/colsample 0.8,
  early stopping at 112 trees). It is exported to `models/final/` (model.json, scaler.joblib,
  metadata.json) by `python -m turborul.pipelines.evaluate`; config key `final_model`.
- Alternatives considered: `lstm` (seed 42 checkpoint, or best-of-3), `xgb_tuned`, the baselines.
- Why: (1) Accuracy is essentially a tie. All six saved models were re-evaluated and match their
  training logs exactly. LSTM: val RMSE 11.52, test 15.07 (3-seed mean 14.75 +/- 0.29); XGBoost
  default: val 13.01, test 15.32. The LSTM is a little better on average (about 0.6 RMSE on test,
  1.5 on validation), but with 100 test engines that is not a demonstrable advantage: the errors of
  the two models are correlated at 0.85, and a paired bootstrap of the test difference (D-24) gives
  +0.26 RMSE with a 95% interval of [-1.6, +2.2], which contains zero. (2) NASA score (test): xgb_default 394 vs LSTM 421 (seed 42) / 376 (3-seed
  mean) - a tie again. The LSTM's score comes more from late predictions (324 vs 224 of the total
  for seed 42; 59 vs 55 late engines), which is the riskier direction. (3) Explainability: SHAP
  gives exact per-prediction explanations for trees (used in the dashboard); nothing comparable is
  built for the LSTM. (4) Inference cost: one small file (1.1 MB), CPU in milliseconds, and the API
  image needs no PyTorch (hundreds of MB lighter). It needs 20 cycles of history (LSTM: 30).
  (5) `xgb_default` over `xgb_tuned`: validation RMSE differs by only 0.16 (12.85 vs 13.01), tuning
  gave no reliable generalisation gain, and default is simpler (112 vs 471 trees, faster).
- Honesty note: on the test set the default also ranks ahead of tuned (15.32 vs 15.94), so the test
  numbers agree with this choice, but the rule used is validation tie + simplicity, not the test
  ranking. A second reason to revisit later: where the LSTM is clearly better (engines near failure)
  the safety value is real, see D-17.
- What would change this decision: a clearly better LSTM after tuning, or deployment on multiple
  operating conditions (Phase 11), where sequence models often gain more.

## D-17: Error-analysis findings (test, last cycle; see `notebooks/02_error_analysis.ipynb`)
- Phase: 6
- Findings:
  - **By true RUL (test RMSE, xgb_default / lstm):** 0-30 cycles: 7.5 / 3.4 (n=25); 31-60: 10.2 /
    12.7 (n=14); 61-90: 22.2 / 25.9 (n=15); 91-125: 13.9 / 12.4 (n=35); >125: 24.2 / 20.6 (n=11).
    Validation (all cycles) shows the same shape: error is lowest close to failure and highest in
    the 31-90 range.
  - **Cap effect:** 11 of 100 test engines have true RUL > 125; the models cannot exceed ~125, so
    each carries at least 20+ cycles of structural error. This is a chosen trade-off from D-5, and
    test RMSE vs capped truth (xgb_default 14.08, lstm 13.94) shows the size of the effect.
  - **Early vs late:** xgb_default 45 early / 55 late (mean error -11.6 / +10.8); lstm 41 / 59
    (-10.9 / +11.3). Worst late error about +38 (xgb) / +43 (lstm); worst early -55 (xgb) / -38 (lstm).
  - **Shared failures:** error correlation between xgb_default and lstm is 0.85 and 19 engines are
    off by more than 15 cycles for both. Worst engines are 45, 67, 79, 93, 27 (see notebook table).
- Consequence: the part of the error that matters most for maintenance (the last ~30 cycles) is
  already small for both models (LSTM 3.4 RMSE). Remaining error is mainly in mid-life, where more
  model complexity is unlikely to help much; better ideas are health-index features or different
  cap values per dataset (future work, not done).

## D-18: API contract and input rules
- Phase: 7
- Decision: `POST /predict` takes `{unit_id?, readings: [{cycle, s2, s3, s4, s7, s8, s9, s11, s12,
  s13, s14, s15, s17, s20, s21}, ...]}` with RAW (unscaled) values, oldest cycle first. Rules:
  all 14 sensors required, other columns ignored, 20-2000 readings, cycles consecutive and
  increasing, no NaN/inf. `POST /predict/batch` takes up to 100 such units (unique, required
  `unit_id`). `GET /health` returns status + model version. Response: predicted RUL (2 decimals),
  status, model version (`<model_name>-<metadata version>`), number of cycles received.
- Alternatives considered: accepting already-scaled values; accepting gaps or unsorted cycles
  (sorting/imputing server-side); returning a confidence interval.
- Why: Clients should not need to know about our scaler, so the scaler lives inside the service.
  The rolling features and the `cycle` input assume consecutive cycles as in training, and silently
  repairing bad data would hide client bugs, so we reject it with a clear message. Prediction
  intervals were not built (the model gives a point estimate only); this is a known limitation.
- Verified: `tests/test_api.py` (15 tests) including a parity test on 4 real test engines, and a
  live uvicorn run: engine 91 (true RUL 38) -> 28.46 "critical", same as the offline model.

## D-19: Serving code layout and thresholds in config
- Phase: 7
- Decision: `FinalModel` (model + scaler + metadata, `predict_rul`) and `load_final` live in
  `models/registry.py`; the app is created by `create_app(final_dir)` so tests can inject a tiny
  synthetic model; health thresholds are `health.healthy_above: 80` and `health.critical_below: 30`
  in `configs/config.yaml`. PyTorch is imported lazily in `load_lstm`.
- Alternatives considered: global module-level model; hard-coded thresholds.
- Why: The factory + lifespan pattern keeps tests fast and independent of trained files, and the
  lazy torch import keeps the serving process light (checked by a test). Thresholds follow the spec
  and are validated.

## D-20: Dashboard architecture - API-only predictions, pages via sidebar
- Phase: 8
- Decision: `dashboard/app.py` (Streamlit) gets all predictions and model metadata from the API
  (`/health`, `/model`, `/predict`, `/predict/batch`); a new `GET /model` endpoint exposes the
  deployed model's name/version, input sensors, test metrics and status thresholds. Views are a
  sidebar radio (only the chosen view runs): Fleet overview, Engine drill-down, Model info, Upload.
  Logic lives in `dashboard/helpers.py` (tested in `tests/test_dashboard.py`, 10 tests, against the
  real FastAPI app through an injected HTTP client). Static artefacts (results table, SHAP image,
  raw test data for display) are read from files; the API URL comes from `TURBORUL_API_URL`
  (default http://127.0.0.1:8000).
- Alternatives considered: loading the model inside Streamlit (simpler, but breaks the "API is the
  single source of truth" rule in the spec); one long scrolling page; a database for predictions.
- Why: Follows the spec ("calls the API, not the model directly"), avoids training/serving skew,
  and makes the dashboard testable. The fleet view sends only each engine's last 20 cycles (all
  the model can use; tested equal to sending the full history).
- Verified: ran the real API + `streamlit run` and exercised all four views in a browser: fleet
  table (100 engines: 17 critical / 26 warning / 57 healthy, sorted by predicted RUL), drill-down
  for engines 81 and 34 (predicted vs true RUL curve, thresholds, sensor trends), model info
  (metrics, comparison table, SHAP bar chart), and upload (first 22 cycles of engine 91 -> 117.2
  cycles, healthy). The "bad file" messages are covered by unit tests, not exercised in the browser.

## D-21: Fast last-row feature computation for serving
- Phase: 8
- Decision: `FinalModel.predict_rul` computes the last row's features with NumPy
  (`features/tabular.last_row_features`) instead of calling `add_rolling_features`
  (pandas group-by rolling, still the reference used for training and evaluation).
- Alternatives considered: caching; batching in pandas; leaving it (87 ms/prediction).
- Why: The drill-down makes ~200 predictions per engine; at 87 ms that was ~20 s of waiting.
  Measured after the change: ~2.2 ms per prediction. Correctness: `test_fast_last_row_features_
  match_reference` compares all 225 features to the reference (rtol 1e-9), and the existing parity
  test still checks API output against the offline evaluation on 4 real engines.

## D-22: Packaging - what was built, and what was and was not verified
- Phase: 9
- Decision: One `Dockerfile` (python:3.11-slim + libgomp1, non-root user, editable install of the
  package, `requirements-serve.txt`) used by two compose services (`api`, `dashboard`) that differ
  only in the command; `models/final`, `configs`, `reports`, `examples` are copied into the image;
  `./data` is mounted read-only into the dashboard; MLflow runs from the official image on
  `./mlflow`. CI (`.github/workflows/ci.yml`): ruff, `black --check`, pytest on every push/PR, plus
  a job that builds the image and smoke-tests `/health`.
- Alternatives considered: separate images per service (duplicated layers); baking data into the
  image (large, and the NASA files are re-downloadable); a training service in compose.
- Verified (Docker Desktop, Windows host, 2026-11-29):
  - `docker compose build` succeeds; `docker compose up -d` starts all three services; the API
    container becomes healthy, the dashboard starts after it.
  - API in the container: `/health` ok, and `/predict` for test engine 91 returns 28.46 (critical),
    identical to the local and offline value (so the CPU-only XGBoost build gives the same result).
  - Dashboard in the container (opened in a browser): fleet overview renders all 100 engines
    (17 critical / 26 warning / 57 healthy), proving the `./data` mount and the service-name API
    URL work; no tracebacks in its log.
  - MLflow container: `/health` OK and the REST API returns the `turborul` experiment with all 8
    runs from the migrated database.
  - The CI commands, run in a clean `python:3.11-slim` Linux container from a copy of only the
    git-visible files (no data, no `.venv`) with `requirements-dev.txt`: ruff clean, black clean,
    59 passed, 1 skipped (the real-data parity test, skipped because `data/interim` is absent).
    The same commands also pass in a clean Windows venv. `docker compose config` and the workflow
    YAML both parse.
- Problem found and fixed while verifying: the first image was **2.36 GB**. `docker history` and
  `du` showed 417 MB of `nvidia` packages plus a 228 MB `xgboost`: on Linux the default `xgboost`
  wheel depends on NVIDIA GPU libraries (NCCL) that a CPU-only service never uses. Switching to
  `xgboost-cpu==3.2.0` on Linux (environment marker in `requirements-serve.txt`; Windows/macOS keep
  `xgboost`) gives the same `import xgboost` module and version, and the image is now **1.24 GB**.
  Remaining big items: pyarrow (170 MB), scipy (113 MB), pandas (84 MB), plotly (64 MB).
- NOT verified: the GitHub Actions workflow itself has not run (nothing was pushed), so "CI is
  green" on GitHub is unproven; its `docker` job (build + `docker run` + curl `/health`) is
  equivalent to what was run by hand but not executed as a workflow. Also not tested: `docker
  compose up` from a clone with no `data/` (the dashboard then shows a file-not-found error until
  `make data` is run, as documented), and ARM / macOS hosts.
- Known limitation: MLflow artefact paths stored in the database are host paths, so the container
  UI shows runs, params, metrics and curves but cannot open artefact files.

## D-23: MLflow store moved to `./mlflow/`
- Phase: 9
- Decision: `mlflow/mlflow.db` + `mlflow/mlruns/` (previously `mlflow.db` and `mlruns/` in the
  project root); `.gitignore` ignores `mlflow/`. The 8 existing runs were migrated by rewriting the
  artefact paths in the SQLite database; all 8 runs and their artefact folders were read back
  successfully afterwards.
- Alternatives considered: mount the whole project into the MLflow container; re-run all training.
- Why: A single self-contained folder can be mounted into the MLflow container without exposing
  the rest of the repository, and re-running ~10 minutes of training only to relocate a database
  was unnecessary.

## D-24: How certain are the model comparisons? (paired bootstrap) - and a correction
- Phase: 10
- Decision: Quantify test-set uncertainty with a paired bootstrap over the 100 test engines
  (10,000 resamples with replacement, the same resample for every model; section 6 of
  `notebooks/02_error_analysis.ipynb`). LSTM here = seed 42 (the only LSTM whose predictions are
  saved).
- Results (test RMSE): each model's own 95% interval is wide: xgb_default 15.32 [12.6, 18.1],
  xgb_tuned 15.94 [13.2, 18.7], lstm 15.07 [12.6, 17.4]. Differences: xgb_default - lstm = +0.26
  [-1.60, +2.17] (P(xgb better) 0.40); xgb_default - xgb_tuned = -0.61 [-1.17, -0.02] (P(default
  better) 0.98); xgb_tuned - lstm = +0.87 [-1.05, +2.89].
- Conclusions: (1) XGBoost vs LSTM cannot be separated on this test set, which supports choosing
  on explainability, serving cost and simplicity (D-16) rather than on test RMSE. (2) Tuning did
  not help and may have slightly hurt on test; the default stays.
- Correction of earlier text: D-12, D-15, D-16 and the README first said the gaps were "within
  noise" and that XGBoost's test RMSE was "inside the LSTM's seed-to-seed spread". The second
  statement was wrong (XGBoost's 15.32 is above all three LSTM seeds, 14.36-15.07), and the first
  was too generous for default vs tuned, whose bootstrap interval barely excludes zero. Those
  passages were rewritten to match the numbers above.
- Limits: the bootstrap only captures test-set sampling noise, not model-training randomness
  (XGBoost seeds were not varied), and the LSTM comparison uses one seed. Repeated engine-grouped
  cross-validation over all 100 labelled training engines would give a tighter comparison; not done.
