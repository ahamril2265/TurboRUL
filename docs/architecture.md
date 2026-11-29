# Architecture

How data flows from the raw NASA files to a prediction on screen.

```mermaid
flowchart LR
    subgraph Offline["Offline (make data features train evaluate)"]
        RAW[("data/raw<br/>NASA C-MAPSS txt")] --> LOAD["load.py<br/>parse + name columns"]
        LOAD --> INT[("data/interim<br/>parquet")]
        INT --> PRE["preprocess.py<br/>RUL label + cap, drop sensors,<br/>split by engine, MinMax scaler (train only)"]
        PRE --> PROC[("data/processed<br/>train / val / test")]
        PRE --> SC[("scaler.joblib")]
        PROC --> TAB["tabular.py<br/>rolling features"]
        PROC --> WIN["windows.py<br/>sliding windows"]
        TAB --> XGB["XGBoost<br/>(+ Optuna, SHAP)"]
        WIN --> LSTM["LSTM (PyTorch)"]
        PROC --> BASE["baselines"]
        XGB & LSTM & BASE --> MLF[("MLflow<br/>params, metrics, curves")]
        XGB & LSTM & BASE --> EVAL["evaluate.py<br/>one protocol, all models"]
        EVAL --> RES[("reports/results.md")]
        EVAL --> FINAL[("models/final<br/>model + scaler + metadata")]
    end

    subgraph Online["Online (docker compose up)"]
        FINAL --> API["FastAPI<br/>/health /model /predict /predict/batch"]
        API --> DASH["Streamlit dashboard<br/>fleet, drill-down, model info, upload"]
        CLIENT["any other client"] --> API
    end
```

## Stages

| Stage | Code | Output |
|---|---|---|
| Ingest | `data/download.py`, `data/load.py` | `data/interim/*.parquet` (26 named columns) |
| Label + preprocess | `data/labeling.py`, `features/selection.py`, `data/split.py`, `features/scaling.py`, `pipelines/preprocess.py` | `data/processed/{train,val,test_full,test_last}`, `models/scaler_FD001.joblib` |
| Features | `features/tabular.py` (XGBoost), `features/windows.py` (LSTM) | in memory |
| Train | `pipelines/train.py`, `train_xgb.py`, `train_lstm.py` | `models/*`, MLflow runs |
| Evaluate + select | `pipelines/evaluate.py` | `reports/results.md`, `models/final/` |
| Serve | `api/main.py`, `models/registry.py` | HTTP API |
| Display | `dashboard/app.py`, `dashboard/helpers.py` | web UI (calls the API only) |

## Design rules that hold the system together

1. **Split by engine, fit on train only.** Rows of one engine are near-duplicates, so validation
   engines are held out whole, and the scaler is fitted on the training engines only (D-6, D-7).
2. **One scoring function.** Training scripts and `evaluate.py` share `metrics_from_predictions`;
   `evaluate.py` reloads the saved models and reproduces the logged numbers exactly (D-16).
3. **The API is the single source of truth for predictions.** It applies the scaler and the
   feature code, validates inputs, and is the only component that loads the model. The dashboard
   and any other client are plain HTTP clients (D-18, D-20).
4. **Training and serving share the feature definition.** `add_rolling_features` (pandas) is the
   reference; serving uses a faster NumPy version, `last_row_features`, and a test asserts they
   agree on all 225 features (D-21).
5. **Light serving image.** The API and dashboard need XGBoost, pandas and scikit-learn only. A
   test asserts that importing the API does not import PyTorch, SHAP or Optuna.

## Runtime topology (docker compose)

| Service | Image | Port | Notes |
|---|---|---|---|
| `api` | built from `Dockerfile` | 8000 | `models/final` baked into the image; healthcheck on `/health` |
| `dashboard` | same image, different command | 8501 | waits for a healthy API; `./data` mounted read-only; `TURBORUL_API_URL=http://api:8000` |
| `mlflow` | `ghcr.io/mlflow/mlflow` | 5000 | serves `./mlflow` (SQLite + artefacts written by local training) |

Training is deliberately **not** a container service: it is a batch job run on a developer
machine (`make train`); only the resulting small `models/final` bundle is deployed.

## Where each choice is justified

All non-trivial choices are in [decisions.md](decisions.md) (D-1 to D-21+) with the evidence;
concept explanations are in [learning-notes.md](learning-notes.md).
