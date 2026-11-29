PY ?= python

.PHONY: install data features train evaluate serve dashboard test lint format up down

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:        ## Phase 1: download (if needed) and parse raw NASA files to parquet
	$(PY) -m turborul.data.load

features:    ## Phase 2: label, split by engine, scale -> data/processed
	$(PY) -m turborul.pipelines.preprocess

train:       ## Phase 3-5: baselines, XGBoost (with Optuna) and LSTM
	$(PY) -m turborul.pipelines.train --model baselines
	$(PY) -m turborul.pipelines.train --model xgb
	$(PY) -m turborul.pipelines.train --model lstm

evaluate:    ## Phase 6: re-evaluate saved models, refresh reports/results.md, export final model
	$(PY) -m turborul.pipelines.evaluate

serve:       ## Phase 7: FastAPI on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn turborul.api.main:app --host 127.0.0.1 --port 8000

dashboard:   ## Phase 8: Streamlit on http://localhost:8501 (start `make serve` first)
	$(PY) -m streamlit run src/turborul/dashboard/app.py --server.port 8501

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests
	$(PY) -m black --check src tests

format:
	$(PY) -m ruff check --fix src tests
	$(PY) -m black src tests

up:          ## Phase 9: API + dashboard + MLflow UI in Docker (run `make data` once first)
	docker compose up --build

down:
	docker compose down
