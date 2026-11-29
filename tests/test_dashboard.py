"""Dashboard logic tested against the real FastAPI app (no network, no Streamlit)."""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from turborul.api.main import create_app
from turborul.dashboard.helpers import (
    ApiClient,
    ApiError,
    fleet_overview,
    parse_uploaded_csv,
    rul_trajectory,
    true_rul_curve,
)
from turborul.features.selection import FEATURE_COLS


@pytest.fixture(scope="module")
def api(synthetic_dir):
    with TestClient(create_app(final_dir=synthetic_dir), base_url="http://testserver") as c:
        yield ApiClient(base_url="http://testserver", client=c)


def _engine(n=40, seed=0):
    rng = np.random.default_rng(seed)
    d = {s: rng.uniform(0, 100, n) for s in FEATURE_COLS}
    return pd.DataFrame({"cycle": np.arange(1, n + 1), **d})


def _fleet(n_units=5, n=30):
    return pd.concat(
        [_engine(n, i).assign(unit_id=i + 1) for i in range(n_units)], ignore_index=True
    )


def test_fleet_overview_sorted_by_urgency(api):
    df = fleet_overview(api, _fleet(), pd.Series({i: 50 + i for i in range(1, 6)}), 20)
    assert len(df) == 5 and df["predicted_rul"].is_monotonic_increasing
    assert {"engine", "predicted_rul", "status", "cycles_observed", "true_rul (reference)"} <= set(
        df
    )
    assert (df["cycles_observed"] == 30).all()


def test_fleet_splits_into_several_batches(api):
    df = fleet_overview(api, _fleet(n_units=130, n=20), None, 20)  # > 100 units -> 2 requests
    assert len(df) == 130


def test_fleet_prediction_uses_only_last_cycles(api):
    """Sending the whole history gives the same answer as the last 20 cycles (D-18)."""
    eng = _engine(60)
    full = api.predict(1, eng)["predicted_rul"]
    tail = fleet_overview(api, eng.assign(unit_id=1), None, 20).loc[0, "predicted_rul"]
    assert full == pytest.approx(tail)


def test_trajectory_covers_cycles_from_min_cycles(api):
    traj = rul_trajectory(api, _engine(45), 20)
    assert traj["cycle"].tolist() == list(range(20, 46))
    assert traj["predicted_rul"].between(0, 125).all()


def test_trajectory_too_short_is_empty(api):
    assert rul_trajectory(api, _engine(10), 20).empty


def test_true_rul_curve():
    c = true_rul_curve(_engine(10), true_rul_last=140, cap=125)
    assert c["true_rul"].iloc[-1] == 140 and c["true_rul"].iloc[0] == 149
    assert c["true_rul_capped"].max() == 125


def test_parse_upload_single_and_multi_engine():
    csv = _engine(25).to_csv(index=False)
    assert list(parse_uploaded_csv(io.StringIO(csv))) == ["uploaded engine"]
    multi = pd.concat([_engine(25).assign(unit_id=7), _engine(25, 1).assign(unit_id=8)])
    assert set(parse_uploaded_csv(io.StringIO(multi.to_csv(index=False)))) == {7, 8}


def test_parse_upload_clear_errors():
    with pytest.raises(ValueError, match="Missing required column.*s7"):
        parse_uploaded_csv(io.StringIO(_engine(25).drop(columns="s7").to_csv(index=False)))
    bad = _engine(25).astype({"s2": object})
    bad.loc[3, "s2"] = "n/a"
    with pytest.raises(ValueError, match="Non-numeric.*s2"):
        parse_uploaded_csv(io.StringIO(bad.to_csv(index=False)))
    with pytest.raises(ValueError, match="no rows"):
        parse_uploaded_csv(io.StringIO(",".join(["cycle", *FEATURE_COLS]) + "\n"))


def test_api_errors_become_readable_messages(api):
    with pytest.raises(ApiError, match="422.*at least 20"):
        api.predict(1, _engine(10))


def test_unreachable_api_gives_helpful_message():
    client = ApiClient(base_url="http://127.0.0.1:9", timeout=1)  # nothing listens on port 9
    with pytest.raises(ApiError, match="make serve"):
        client.health()
