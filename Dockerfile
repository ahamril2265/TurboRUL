# One small image used by both the API and the dashboard (the command differs, see compose).
# Only serving dependencies are installed: no PyTorch, SHAP, Optuna or MLflow.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# XGBoost needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so this layer is cached until requirements change.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Editable install keeps the package in /app/src, so the project root (configs/, models/, ...)
# resolves to /app exactly as it does locally.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .

COPY configs ./configs
COPY models/final ./models/final
COPY reports ./reports
COPY examples ./examples

# Run as an unprivileged user.
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "turborul.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
