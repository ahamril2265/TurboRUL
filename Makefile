PY ?= python

.PHONY: install data features train evaluate serve dashboard test lint format

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:        ## Phase 1: parse raw NASA files to parquet
	@echo "TODO (Phase 1): python -m turborul.data.load"

features:    ## Phase 2/4: build features and windows
	@echo "TODO (Phase 2/4)"

train:       ## Phase 3-5: python -m turborul.pipelines.train --model xgb
	@echo "TODO (Phase 3-5)"

evaluate:    ## Phase 6
	@echo "TODO (Phase 6)"

serve:       ## Phase 7: FastAPI
	@echo "TODO (Phase 7)"

dashboard:   ## Phase 8: Streamlit
	@echo "TODO (Phase 8)"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests
	$(PY) -m black --check src tests

format:
	$(PY) -m ruff check --fix src tests
	$(PY) -m black src tests
