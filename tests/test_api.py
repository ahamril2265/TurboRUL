import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

from turborul.api.main import create_app, health_status
from turborul.api.schemas import MIN_CYCLES, SensorReading
from turborul.config import PROJECT_ROOT, HealthConfig, load_config
from turborul.features.selection import FEATURE_COLS
from turborul.features.tabular import WINDOWS, feature_names
from turborul.models.registry import load_final

FEATURES = feature_names()


@pytest.fixture(scope="module")
def synthetic_dir(tmp_path_factory):
    """A tiny but structurally real final-model bundle (random data), so tests need no big files."""
    d = tmp_path_factory.mktemp("final")
    rng = np.random.default_rng(0)
    model = XGBRegressor(n_estimators=5, max_depth=3, random_state=0)
    model.fit(
        pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES),
        rng.uniform(0, 125, 200),
    )
    model.save_model(d / "model.json")
    scaler = MinMaxScaler().fit(pd.DataFrame(rng.uniform(0, 100, (50, 14)), columns=FEATURE_COLS))
    joblib.dump(scaler, d / "scaler.joblib")
    meta = {
        "model_name": "test_model",
        "version": "9.9.9",
        "rul_cap": 125,
        "sensors": FEATURE_COLS,
        "rolling_windows": list(WINDOWS),
        "min_cycles_required": max(WINDOWS),
        "features": FEATURES,
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    return d


@pytest.fixture(scope="module")
def client(synthetic_dir):
    with TestClient(create_app(final_dir=synthetic_dir)) as c:
        yield c


def _readings(n=25, start=1, seed=1):
    rng = np.random.default_rng(seed)
    return [
        {"cycle": start + i, **{s: float(rng.uniform(0, 100)) for s in FEATURE_COLS}}
        for i in range(n)
    ]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_version": "test_model-9.9.9",
        "model_name": "test_model",
    }


def test_predict_ok(client):
    r = client.post("/predict", json={"unit_id": "A1", "readings": _readings()})
    assert r.status_code == 200
    body = r.json()
    assert body["unit_id"] == "A1" and body["model_version"] == "test_model-9.9.9"
    assert 0 <= body["predicted_rul"] <= 125 and body["n_cycles_received"] == 25
    assert body["status"] == health_status(body["predicted_rul"], load_config().health)


def test_extra_columns_are_ignored(client):
    rows = [{**r, "op_setting_1": 0.1, "s1": 9.9} for r in _readings()]
    assert client.post("/predict", json={"readings": rows}).status_code == 200


def test_too_few_cycles_rejected(client):
    r = client.post("/predict", json={"readings": _readings(MIN_CYCLES - 1)})
    assert r.status_code == 422
    assert str(MIN_CYCLES) in json.dumps(r.json())


def test_missing_sensor_rejected_with_field_name(client):
    rows = _readings()
    del rows[3]["s7"]
    r = client.post("/predict", json={"readings": rows})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"][-1] == "s7" and err["loc"][-2] == 3


def test_non_numeric_sensor_rejected(client):
    rows = _readings()
    rows[0]["s2"] = "hot"
    assert client.post("/predict", json={"readings": rows}).status_code == 422


def test_gap_in_cycles_rejected(client):
    rows = _readings()
    rows[10]["cycle"] += 5
    r = client.post("/predict", json={"readings": rows})
    assert r.status_code == 422 and "consecutive" in json.dumps(r.json())


def test_batch_ok_and_validation(client):
    ok = {
        "units": [
            {"unit_id": 1, "readings": _readings(seed=1)},
            {"unit_id": 2, "readings": _readings(seed=2)},
        ]
    }
    r = client.post("/predict/batch", json=ok)
    assert r.status_code == 200
    assert [p["unit_id"] for p in r.json()["predictions"]] == [1, 2]
    dup = {
        "units": [{"unit_id": 1, "readings": _readings()}, {"unit_id": 1, "readings": _readings()}]
    }
    assert client.post("/predict/batch", json=dup).status_code == 422
    no_id = {"units": [{"readings": _readings()}]}
    assert client.post("/predict/batch", json=no_id).status_code == 422
    assert client.post("/predict/batch", json={"units": []}).status_code == 422


def test_health_status_boundaries():
    t = HealthConfig()  # healthy > 80, critical < 30
    assert health_status(80.1, t) == "healthy"
    assert health_status(80.0, t) == "warning"
    assert health_status(30.0, t) == "warning"
    assert health_status(29.9, t) == "critical"


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        HealthConfig(healthy_above=30, critical_below=80)


def test_schema_matches_model_sensors():
    assert set(SensorReading.model_fields) == set(FEATURE_COLS) | {"cycle"}


def test_only_last_cycles_matter(synthetic_dir):
    """Dropping older history must not change the prediction (longest window = 20 cycles)."""
    final = load_final(synthetic_dir)
    df = pd.DataFrame(_readings(60))
    assert final.predict_rul(df) == pytest.approx(final.predict_rul(df.tail(MIN_CYCLES)))


def test_missing_model_files_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="turborul.pipelines.evaluate"):
        load_final(tmp_path)


def test_api_does_not_import_heavy_libraries():
    code = (
        "import sys, turborul.api.main; "
        "print([m for m in ('torch', 'shap', 'optuna') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


REAL = {
    "model": PROJECT_ROOT / "models/final/model.json",
    "raw": PROJECT_ROOT / "data/interim/test_FD001.parquet",
    "preds": PROJECT_ROOT / "data/processed/preds_test_FD001.parquet",
}


@pytest.mark.skipif(not all(p.exists() for p in REAL.values()), reason="needs trained artefacts")
def test_api_matches_offline_pipeline_on_real_engines():
    """Raw sensors through the API must give the same RUL as the offline evaluation pipeline."""
    raw = pd.read_parquet(REAL["raw"])
    preds = pd.read_parquet(REAL["preds"])
    last = preds[preds.is_last].set_index("unit_id")["xgb_default"]
    with TestClient(create_app()) as c:
        for unit in (1, 17, 45, 91):
            rows = raw[raw.unit_id == unit].sort_values("cycle")[["cycle", *FEATURE_COLS]]
            r = c.post("/predict", json={"unit_id": unit, "readings": rows.to_dict("records")})
            assert r.status_code == 200, r.text
            assert r.json()["predicted_rul"] == pytest.approx(last[unit], abs=0.01)
