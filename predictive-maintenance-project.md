# Project: TurboRUL — Predictive Maintenance for Turbofan Engines

> **Instruction to Claude Code:** This file is the full specification for the project. Build it **phase by phase** in the order given. The developer (ARM) is new to machine learning and is learning by building it, so read the "Working Agreement" section before writing any code and follow it throughout.

---

## 1. Project Summary

**One-liner:** Predict the **Remaining Useful Life (RUL)** of turbofan engines from multivariate sensor data, and serve those predictions through an API and a fleet-health dashboard.

**Problem statement:** Industrial machines (engines, motors, turbines) degrade over time. Replacing parts too early wastes money; replacing them too late causes breakdowns. Given a time series of sensor readings for an engine, predict how many operating cycles it has left before failure, so maintenance can be scheduled before failure.

**Why this project (portfolio angle):**
- Manufacturing and industrial IoT are major ML hiring domains in India.
- The developer is an EEE student with a data engineering background, so sensor or condition-monitoring work is a natural fit.
- It covers the full ML lifecycle: data pipeline → feature engineering → classical ML → deep learning → evaluation → experiment tracking → API → dashboard → Docker → CI.

**Owner:** ARM (GitHub: `ahamril2265`)
**Suggested repo name:** `turbo-rul-predictive-maintenance`

---

## 2. Working Agreement (for Claude Code)

The developer must be able to explain every part of this project in an interview. So:

1. **Explain before you build.** At the start of each phase, write a short plain-English explanation (5–15 lines) of the concepts that phase uses (e.g., "What is RUL?", "Why split by engine and not by row?", "What does an LSTM do?") into `docs/learning-notes.md`, under a heading for that phase.
2. **Log every decision.** Every non-trivial choice (window size, RUL cap, which sensors to drop, hyperparameters, metric choice) gets an entry in `docs/decisions.md` with this format:
   ```
   ## D-<number>: <decision title>
   - Phase: <n>
   - Decision: <what was chosen>
   - Alternatives considered: <what else could have been done>
   - Why: <reasoning, with evidence such as an EDA plot or a metric>
   ```
3. **Stop at the end of every phase.** Summarise what was built, show the key results (metrics/plots), list 3 "interview questions you should be able to answer now" with short answers, and wait for the developer to say "continue" before starting the next phase.
4. **Keep code readable over clever.** Use type hints, docstrings, and small functions. Add comments where an ML concept is applied.
5. **No data leakage.** Fit scalers and feature selections on training data only. Split validation by engine ID. Call out leakage risks explicitly in the learning notes.
6. **Reproducibility.** Fix random seeds, pin dependency versions, and make every result regenerable with one command.
7. **Run it, don't assume it.** After writing code, execute it and the tests, and report the real output and metrics. Never invent numbers.

---

## 3. Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**
- Source: NASA Prognostics Center of Excellence (PCoE) Data Repository. A mirror is also on Kaggle (search "NASA CMAPSS").
- If automatic download fails, ask the developer to download it manually and place the files in `data/raw/`.

**Files used (start with FD001 only):**
| File | Contents |
|---|---|
| `train_FD001.txt` | Full run-to-failure trajectories for 100 engines |
| `test_FD001.txt` | Trajectories cut off at some point before failure, for 100 engines |
| `RUL_FD001.txt` | True RUL for each test engine at its last recorded cycle |

**Columns (space-separated, no header, 26 columns):**
`unit_id, cycle, op_setting_1, op_setting_2, op_setting_3, s1 … s21`

**FD001 characteristics:** 1 operating condition, 1 fault mode (HPC degradation). This is the simplest subset, so it is the right place to start.

**Stretch:** FD002 to FD004 add multiple operating conditions and/or fault modes (see Phase 11).

---

## 4. Tech Stack

| Area | Tool |
|---|---|
| Language | Python 3.11 |
| Data | pandas, numpy, pyarrow (Parquet) |
| Visualisation | matplotlib, seaborn, plotly |
| Classical ML | scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Hyperparameter tuning | Optuna |
| Explainability | SHAP |
| Experiment tracking | MLflow (local file store) |
| Config | YAML + pydantic |
| Serving | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Testing | pytest |
| Lint/format | ruff, black |
| Packaging | Docker, docker-compose |
| CI | GitHub Actions |
| Env management | `uv` or `venv` + `requirements.txt` (pinned) |

The CPU is enough for this dataset; a GPU is optional.

---

## 5. Repository Structure

```
turbo-rul-predictive-maintenance/
├── README.md
├── Makefile                  # make data / features / train / evaluate / serve / dashboard / test
├── requirements.txt
├── pyproject.toml            # ruff/black/pytest config
├── Dockerfile
├── docker-compose.yml        # api + dashboard + mlflow
├── .github/workflows/ci.yml
├── configs/
│   └── config.yaml           # paths, RUL cap, window size, seeds, model params
├── data/
│   ├── raw/                  # original NASA files (gitignored)
│   ├── interim/              # parsed parquet
│   └── processed/            # features / windows ready for models
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_error_analysis.ipynb
├── src/turborul/
│   ├── __init__.py
│   ├── config.py             # load + validate config.yaml
│   ├── data/
│   │   ├── download.py
│   │   ├── load.py           # parse raw txt → DataFrame with named columns
│   │   └── labeling.py       # compute RUL + piecewise cap
│   ├── features/
│   │   ├── selection.py      # drop constant / low-variance sensors
│   │   ├── scaling.py        # fit on train, transform train/val/test
│   │   ├── tabular.py        # rolling stats for XGBoost
│   │   └── windows.py        # sliding windows for LSTM
│   ├── models/
│   │   ├── baselines.py
│   │   ├── xgb_model.py
│   │   ├── lstm_model.py
│   │   └── registry.py       # save/load model artefacts
│   ├── evaluation/
│   │   ├── metrics.py        # RMSE, MAE, NASA score
│   │   └── plots.py
│   ├── pipelines/
│   │   ├── train.py          # CLI entry: python -m turborul.pipelines.train --model xgb
│   │   └── evaluate.py
│   ├── api/
│   │   ├── main.py           # FastAPI app
│   │   └── schemas.py
│   └── dashboard/
│       └── app.py            # Streamlit app
├── tests/
│   ├── test_load.py
│   ├── test_labeling.py
│   ├── test_windows.py
│   ├── test_metrics.py
│   └── test_api.py
├── models/                   # saved artefacts (gitignored except a small final model)
├── reports/
│   ├── figures/
│   └── results.md            # final comparison table
└── docs/
    ├── learning-notes.md
    ├── decisions.md
    └── architecture.md       # diagram + explanation of the system
```

---

## 6. Implementation Phases

### Phase 0 — Project Setup
**Tasks**
- Create the repo structure above, `requirements.txt` with pinned versions, `pyproject.toml`, `.gitignore` (ignore `data/`, `mlruns/`, large models).
- `configs/config.yaml` with: data paths, `rul_cap: 125`, `window_size: 30`, `random_seed: 42`, `val_fraction: 0.2`.
- `config.py` that loads and validates the YAML with pydantic.
- Makefile targets (stubs are fine for now).
- Empty `docs/learning-notes.md` and `docs/decisions.md`.

**Done when:** `make test` runs (even with zero tests) and `python -c "import turborul"` works.

---

### Phase 1 — Data Ingestion & EDA
**Tasks**
- `download.py`: fetch C-MAPSS or check the files exist in `data/raw/`, with a clear error message if they don't.
- `load.py`: parse the space-separated files, drop trailing empty columns, assign column names, and save to `data/interim/*.parquet`.
- `notebooks/01_eda.ipynb`:
  - Number of engines, cycles per engine (distribution of engine lifetimes).
  - Describe each sensor; identify **constant or near-constant sensors** (for FD001 these are typically s1, s5, s6, s10, s16, s18, s19 and op_setting_3; verify from the data rather than assuming).
  - Plot several sensors vs. cycle for 5–10 engines to show degradation trends.
  - Correlation heatmap between sensors.
  - Save key figures to `reports/figures/`.

**Learning notes to write:** what a time series is, what the "run-to-failure" setup means, what the sensors physically represent at a high level, and why constant features carry no information.

**Done when:** EDA notebook runs top to bottom; decision entry written for which sensors to drop (with evidence).

---

### Phase 2 — Labeling & Preprocessing
**Tasks**
- `labeling.py`:
  - Train RUL = `max_cycle_of_unit − current_cycle`.
  - **Piecewise-linear cap:** `RUL = min(RUL, rul_cap)` (default 125). Explain the reason: early in life an engine is healthy and its sensors show no degradation, so predicting an exact large RUL is not meaningful.
  - Test labels: for each test unit, true RUL at its last cycle comes from `RUL_FD001.txt`.
- `selection.py`: drop the sensors chosen in Phase 1.
- `scaling.py`: Min-Max or Standard scaler **fit on the training split only**; persist the fitted scaler (joblib).
- **Validation split by engine:** hold out about 20% of training engines (`GroupShuffleSplit` on `unit_id`). Explain why a random row split leaks information.
- Unit tests: RUL never negative, cap applied, last cycle of every training unit has RUL 0, no unit appears in both train and val.

**Done when:** tests pass; processed data saved; decisions logged (cap value, scaler type, split strategy).

---

### Phase 3 — Metrics, Baselines & Experiment Tracking
**Tasks**
- `metrics.py`:
  - RMSE, MAE.
  - **NASA scoring function** (asymmetric; it penalises late predictions more than early ones):
    with `d = predicted_RUL − true_RUL`,
    `s = exp(−d/13) − 1` if `d < 0`, else `exp(d/10) − 1`; total score = sum over engines (lower is better).
  - Unit tests with hand-computed examples.
- Set up **MLflow** (local `mlruns/`) and a helper to log params, metrics, and artefacts for every run.
- Baselines:
  1. Predict the mean training RUL for everyone.
  2. Linear regression on the last-cycle sensor values.
  3. Random forest on the last-cycle sensor values.
- Evaluate on the validation engines and on the official test set (last cycle per test engine).

**Learning notes:** why a baseline matters, what RMSE vs. MAE tell you, and why the NASA score is asymmetric (a late maintenance call is more dangerous than an early one).

**Done when:** a results table for baselines appears in `reports/results.md` and in MLflow.

---

### Phase 4 — Feature Engineering + XGBoost
**Tasks**
- `tabular.py`: for each row (cycle), compute per-unit rolling features over windows of 5, 10, and 20 cycles: mean, std, min, max, and slope (linear-regression slope over the window). Add `cycle` as a feature. Use only past data (no look-ahead).
- `xgb_model.py`: XGBoost regressor trained on these features with early stopping on the engine-based validation set.
- **Optuna** tuning (about 30–50 trials) over depth, learning rate, n_estimators, subsample, and colsample_bytree, using GroupKFold by engine.
- **SHAP**: global feature importance plot + a SHAP explanation for one individual engine prediction. Save to `reports/figures/`.
- Log everything to MLflow.

**Learning notes:** what gradient boosting is (intuitively), what rolling features capture, overfitting and early stopping, cross-validation with groups, and how to read a SHAP plot.

**Target (indicative, not a hard requirement):** test RMSE around the high teens or better on FD001. Report the actual result honestly.

**Done when:** XGBoost beats all baselines on validation; results and SHAP plots saved.

---

### Phase 5 — Deep Learning: LSTM
**Tasks**
- `windows.py`: build sliding windows of shape `(window_size, n_features)` per engine (stride 1). The label is the (capped) RUL at the window's last cycle. For test engines, use only the **last** window; if an engine has fewer cycles than `window_size`, pad at the start (document the choice).
- `lstm_model.py` (PyTorch):
  - 2-layer LSTM (hidden size 64), dropout 0.2, then a dense head that outputs 1 value.
  - Loss: MSE. Optimiser: Adam. LR scheduler + early stopping on validation RMSE.
  - Deterministic seeds; save the best checkpoint.
- Optional comparison: a 1D-CNN model, or a CNN+LSTM hybrid.
- Log training curves (train/val loss per epoch) to MLflow and save the plot.

**Learning notes:** what a neural network is, why we use windows, what an LSTM remembers and why that suits sequences, epochs/batches, and what the training curves say about over- and underfitting.

**Target (indicative):** published LSTM results on FD001 are often around 13–16 RMSE. Report the actual result honestly; matching the literature is not required.

**Done when:** LSTM trained, evaluated on val and test, and compared with XGBoost in `reports/results.md`.

---

### Phase 6 — Evaluation & Error Analysis
**Tasks**
- `evaluate.py`: one command that evaluates all saved models on the test set and writes the comparison table (RMSE, MAE, NASA score) to `reports/results.md`.
- `notebooks/02_error_analysis.ipynb`:
  - Predicted vs. true RUL scatter for test engines.
  - Error distribution, split into early vs. late predictions.
  - RUL trajectory plot for 3–4 engines (prediction over time vs. true RUL).
  - Where does each model fail (very short vs. long remaining life)?
- Pick a **final model** and record the reasoning in `decisions.md`; consider accuracy, NASA score, explainability, and inference cost.

**Done when:** final comparison table + plots exist and the final model is chosen.

---

### Phase 7 — Inference API (FastAPI)
**Tasks**
- `registry.py`: load the final model + scaler + config at startup.
- Endpoints:
  - `GET /health` → status and model version.
  - `POST /predict` → input: a unit's recent sensor readings (list of cycles with all sensor fields); output: predicted RUL, a health status (`healthy` if RUL > 80, `warning` if 30–80, `critical` if < 30; thresholds in config), and model version.
  - `POST /predict/batch` → several units at once.
- Pydantic request/response schemas with validation (e.g., reject input with missing sensors or too few cycles, with clear error messages).
- `tests/test_api.py` using FastAPI's TestClient.
- Auto-generated docs at `/docs`.

**Done when:** `make serve` starts the API and the tests pass.

---

### Phase 8 — Fleet Health Dashboard (Streamlit)
**Tasks**
- `dashboard/app.py` that calls the API (not the model directly):
  - **Fleet overview:** table of all test engines with predicted RUL and colour-coded status, sorted by urgency.
  - **Engine drill-down:** select an engine to see its sensor trends over time and its predicted RUL trajectory.
  - **Model info:** current model, test metrics, and SHAP global importance image.
  - **Upload:** upload a CSV of sensor readings for a new engine and get a prediction.

**Done when:** `make dashboard` runs and all four views work against the running API.

---

### Phase 9 — Packaging, CI & Documentation
**Tasks**
- `Dockerfile` (slim Python base) and `docker-compose.yml` running: API, dashboard, MLflow UI.
- GitHub Actions `ci.yml`: install, ruff, black --check, pytest on every push/PR.
- `README.md`:
  - Problem, dataset, approach, architecture diagram (Mermaid), results table, screenshots of the dashboard, how to run (local + Docker), project structure, what I learned, future work.
- `docs/architecture.md`: data flow from raw files → features → training → registry → API → dashboard.

**Done when:** `docker compose up` brings up all services from a clean clone (after placing the data), CI is green, and the README is complete.

---

### Phase 10 — Interview Readiness
**Tasks**
- Create `docs/interview-prep.md` with:
  - A 60-second project pitch.
  - 20 likely interview questions about this project, with concise answers based on the actual decisions and results (e.g., "Why cap RUL at 125?", "How did you avoid data leakage?", "Why did XGBoost/LSTM win?", "How would you deploy this on real factory sensors?", "How would you detect model drift?").
  - A "limitations & honest caveats" section (simulated data, single operating condition, etc.).

---

### Phase 11 — Stretch Goals (optional, after the core is done)
- **Multi-condition data (FD002/FD004):** normalise per operating condition (cluster the 3 op settings with KMeans and scale within each cluster).
- **Uncertainty:** prediction intervals via conformal prediction or MC dropout; show them in the dashboard.
- **Streaming simulation:** replay test engines cycle by cycle (e.g., a simple producer writing to a queue or a file) and update predictions live.
- **Drift monitoring:** Evidently report comparing incoming sensor distributions to training data (links to a future MLOps project).
- **Cloud deploy:** deploy the API + dashboard to a free tier (Render / Hugging Face Spaces).

---

## 7. Definition of Done (whole project)

- [ ] One-command reproducibility: `make data features train evaluate`
- [ ] Baselines, XGBoost, and LSTM compared in `reports/results.md` with real numbers
- [ ] No data leakage (engine-based splits, train-only scaler fitting), with tests to enforce it
- [ ] All experiments logged in MLflow
- [ ] FastAPI service with validated schemas and tests
- [ ] Streamlit dashboard working against the API
- [ ] Docker compose runs the full stack
- [ ] CI green
- [ ] `docs/learning-notes.md`, `docs/decisions.md`, `docs/interview-prep.md` complete
- [ ] README with results, screenshots, and architecture diagram

---

## 8. Resume Bullet (fill in real numbers at the end)

> **TurboRUL — Predictive Maintenance System** | Python, XGBoost, PyTorch, MLflow, FastAPI, Streamlit, Docker
> - Built an end-to-end pipeline to predict Remaining Useful Life of turbofan engines from 21-sensor time-series data (NASA C-MAPSS), using engine-level validation to prevent leakage.
> - Engineered rolling-window features for XGBoost and trained an LSTM on sliding windows, reaching test RMSE of **__** (vs. **__** baseline) and NASA score of **__**.
> - Served predictions via a FastAPI service and a Streamlit fleet-health dashboard, tracked experiments in MLflow, and containerised the stack with Docker and GitHub Actions CI.
