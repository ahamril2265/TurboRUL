# TurboRUL: predictive maintenance for turbofan engines

Predict the **Remaining Useful Life (RUL)** of a jet engine from its sensor history, and serve
the predictions through a validated REST API and a fleet-health dashboard.

| Fleet overview | Engine drill-down |
|---|---|
| ![Fleet overview](docs/images/dashboard_fleet.jpg) | ![Engine drill-down](docs/images/dashboard_drilldown.jpg) |
| **Model info** | **Upload your own engine** |
| ![Model info](docs/images/dashboard_model_info.jpg) | ![Upload](docs/images/dashboard_upload.jpg) |

## Problem

Machines degrade. Replacing parts too early wastes money, too late risks breakdown. Given the
multivariate sensor readings of an engine so far, predict how many operating cycles it has left,
so maintenance can be scheduled before failure.

## Data

[NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
turbofan degradation **simulation**, sub-dataset **FD001**: 100 training engines run to failure,
100 test engines cut off before failure (true RUL supplied separately), one operating condition,
one fault mode (high-pressure compressor degradation), 21 sensors.

## Approach

1. **EDA** ([notebook](notebooks/01_eda.ipynb)): 8 columns (`op_setting_3` and 7 sensors) are
   constant or take only two values and are dropped; 14 informative sensors are used as inputs.
   Evidence in decision D-4.
2. **Labels**: RUL = last cycle − current cycle, capped at 125 (a healthy engine's sensors show no
   degradation, so a larger target is not learnable).
3. **No leakage**: validation uses whole held-out engines, the scaler is fitted on training
   engines only, rolling features look at the past only. All three are enforced by tests.
4. **Models**: baselines (mean, linear, random forest) → XGBoost on rolling-window features
   (225 features, Optuna-tuned, SHAP explanations) → 2-layer LSTM on 30-cycle windows
   (3 seeds).
5. **One evaluation protocol** for every model, reproducible with one command, then error
   analysis ([notebook](notebooks/02_error_analysis.ipynb)).
6. **Serving**: FastAPI + Streamlit, Docker Compose, CI.

## Results

Official FD001 test set (last cycle of each of 100 engines, true RUL). Lower is better.

| Model | Val RMSE | Test RMSE | Test MAE | Test NASA score |
|---|---|---|---|---|
| Mean predictor | 41.72 | 43.10 | 35.90 | 34,053 |
| Linear regression | 20.23 | 21.86 | 17.59 | 1,299 |
| Random forest | 17.01 | 17.86 | 12.79 | 901 |
| **XGBoost (deployed)** | 13.01 | 15.32 | 11.16 | 394 |
| XGBoost, Optuna-tuned | 12.85 | 15.94 | 11.67 | 418 |
| LSTM (seed 42) | 11.52 | 15.07 | 11.10 | 421 |
| LSTM (mean of 3 seeds) | 11.48 | 14.75 ± 0.29 | 10.94 | 376 ± 37 |

Validation = 20 held-out training engines, all cycles. Full table:
[reports/results.md](reports/results.md).

**Reading the table honestly**

- XGBoost and the LSTM cannot be told apart on this test set. A paired bootstrap over the 100 test
  engines gives XGBoost minus LSTM = +0.26 RMSE with a 95% interval of [-1.6, +2.2], which contains
  zero (each model's own RMSE has an interval of roughly 12.6 to 18). The LSTM's 3-seed mean is
  nominally 0.6 better, but its seed spread (±0.29) is small next to that test-set uncertainty.
- Optuna tuning did not help: the tuned model is better on validation but, if anything, slightly
  worse on test (default minus tuned = -0.61, interval [-1.17, -0.02]).
- I deployed XGBoost because it is as accurate as far as the data can show, explainable with SHAP,
  a single 1.1 MB file, and needs no PyTorch in the serving image (decisions D-16 and D-24).
- Error is smallest near failure (RMSE 7.5 for engines with ≤ 30 cycles left, 3.4 for the LSTM)
  and largest mid-life (about 22-26 RMSE for 61-90 cycles left). Engines with a true RUL above
  the 125 cap carry an unavoidable error. Details: D-17.

## Architecture

```mermaid
flowchart LR
    RAW[("NASA files")] --> PRE["preprocess<br/>label, split by engine, scale"]
    PRE --> TRAIN["train: baselines, XGBoost, LSTM<br/>(MLflow tracking)"]
    TRAIN --> EVAL["evaluate<br/>one protocol, all models"]
    EVAL --> FINAL[("models/final")]
    FINAL --> API["FastAPI"]
    API --> DASH["Streamlit dashboard"]
```

More detail: [docs/architecture.md](docs/architecture.md).

## Run it

Requires Python 3.11. `make` is optional: every target is a plain `python -m ...` command (see the
[Makefile](Makefile)).

### Locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

make data        # download NASA data (~12 MB) and parse to Parquet
make features    # label, split by engine, scale
make train       # baselines, XGBoost (30 Optuna trials), LSTM x3 seeds (several minutes, CPU)
make evaluate    # re-evaluate saved models, refresh reports/results.md, export models/final
make test

make serve       # API:       http://localhost:8000/docs
make dashboard   # dashboard: http://localhost:8501  (start the API first)
```

To only try the API/dashboard, `make data` is enough, because a trained `models/final` bundle is
included in the repository.

### Docker

```bash
make data                  # once: the dashboard shows the raw test data, mounted read-only
docker compose up --build
```

| Service | URL |
|---|---|
| API (Swagger docs) | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow UI | http://localhost:5000 (shows runs from your local `make train`) |

### API example

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @request.json
```

`request.json`: `{"unit_id": "A1", "readings": [{"cycle": 1, "s2": 642.9, ... 14 sensors}, ... ]}`
with at least 20 consecutive cycles of raw sensor values. Response:
`{"unit_id": "A1", "predicted_rul": 28.46, "status": "critical", "model_version": "xgb_default-0.1.0", ...}`.
Status is `healthy` above 80 cycles, `critical` below 30, otherwise `warning` (configurable in
`configs/config.yaml`). A sample CSV for the dashboard upload is in
[examples/sample_engine.csv](examples/sample_engine.csv).

## Project structure

```
src/turborul/
  data/        download, parse, label (RUL + cap), split by engine
  features/    sensor selection, scaling, rolling features, sliding windows
  models/      baselines, XGBoost (+ Optuna, SHAP), LSTM, registry (save/load final model)
  evaluation/  metrics: RMSE, MAE, NASA score
  pipelines/   preprocess, train (baselines/xgb/lstm), evaluate
  api/         FastAPI app and pydantic schemas
  dashboard/   Streamlit app + testable helpers
configs/       config.yaml (paths, RUL cap, window, seed, health thresholds)
notebooks/     01_eda, 02_error_analysis
tests/         60 tests (leakage, labels, features, windows, metrics, API, dashboard)
docs/          decisions.md, learning-notes.md, architecture.md, interview-prep.md
reports/       results.md and figures
models/final/  the deployed model bundle (model + scaler + metadata)
```

## What I learned

- **Where the leakage hides.** Rows of one engine are near-duplicates, so a random row split would
  have made validation look far better than reality. Splitting by engine, fitting the scaler on
  training engines only and building features from the past only are each small decisions that
  decide whether the numbers mean anything.
- **A single metric hides structure.** The RMSE gap between models is small, but slicing the error
  by remaining life showed that the part that matters for maintenance (the last ~30 cycles) is
  already accurate, while mid-life is not.
- **Be suspicious of a "better" result on 100 samples.** Optuna improved validation and CV but not
  test; the LSTM's nominal advantage is far smaller than the test-set uncertainty (the bootstrap
  interval includes zero). Reporting mean ± std over
  seeds and refusing to pick a model on the test ranking was the honest approach.
- **Serving is its own engineering problem.** Training/serving skew needs a test (API output must
  equal offline output on real engines), and a 87 ms feature computation, fine in training, made
  the dashboard unusable until it was replaced by a 2 ms NumPy path that is tested against the
  original.

## Limitations

- Simulated data, one operating condition and one fault mode (FD001). Not validated on real
  sensors or on FD002-FD004.
- Point predictions only: no prediction intervals.
- The model needs 20 consecutive cycles of history and was trained on cycle numbers that start at
  1, so the `cycle` input must be the true operating age.
- The RUL cap (125) makes long-remaining-life engines unpredictable by construction.
- The Docker stack was run end-to-end on one Windows machine, but the GitHub Actions workflow has
  not been run yet; see D-22 in [docs/decisions.md](docs/decisions.md) for exactly what was verified.

## Future work

Multi-condition datasets (FD002/FD004) with per-condition normalisation; prediction intervals
(conformal prediction); streaming replay of test engines; drift monitoring on incoming sensor
distributions; a hosted demo.

## Documentation

[Decisions log](docs/decisions.md) ·
[Learning notes](docs/learning-notes.md) ·
[Architecture](docs/architecture.md) ·
[Interview prep](docs/interview-prep.md)
