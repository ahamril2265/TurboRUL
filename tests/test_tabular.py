import numpy as np
import pandas as pd
import pytest

from turborul.features.tabular import add_rolling_features, feature_names, last_row_features


def _df(n=30):
    rows = []
    rng = np.random.default_rng(0)
    for u in (1, 2):
        for c in range(1, n + 1):
            rows.append({"unit_id": u, "cycle": c, "a": 2.0 * c + 10 * u, "b": rng.normal()})
    return pd.DataFrame(rows)


def test_feature_names_match_output_columns():
    out = add_rolling_features(_df(), sensors=["a", "b"], windows=(5, 10))
    names = feature_names(["a", "b"], (5, 10))
    assert set(names) - {"cycle"} <= set(out.columns)
    assert len(names) == 2 + 1 + 2 * 2 * 5


def test_mean_and_extremes_hand_computed():
    out = add_rolling_features(_df(), sensors=["a"], windows=(5,))
    row = out[(out.unit_id == 1) & (out.cycle == 10)].iloc[0]
    window = [2.0 * c + 10 for c in range(6, 11)]
    assert row["a_mean5"] == pytest.approx(np.mean(window))
    assert row["a_min5"] == min(window) and row["a_max5"] == max(window)


def test_slope_of_linear_signal_is_exact():
    out = add_rolling_features(_df(), sensors=["a"], windows=(5, 20))
    full = out[out.cycle >= 20]
    assert np.allclose(full["a_slope5"], 2.0) and np.allclose(full["a_slope20"], 2.0)


def test_first_cycle_is_defined():
    out = add_rolling_features(_df(), sensors=["a"], windows=(5,))
    first = out[out.cycle == 1].iloc[0]
    assert first["a_std5"] == 0 and first["a_slope5"] == 0 and first["a_mean5"] == first["a"]


def test_no_look_ahead_future_rows_do_not_change_past_features():
    full = add_rolling_features(_df(), sensors=["a", "b"], windows=(5, 10))
    truncated = add_rolling_features(
        _df().query("cycle <= 15"), sensors=["a", "b"], windows=(5, 10)
    )
    cols = [c for c in full.columns if c not in ("unit_id", "cycle")]
    f = full.query("cycle <= 15").reset_index(drop=True)
    pd.testing.assert_frame_equal(f[cols], truncated[cols])


def test_windows_do_not_cross_engines():
    out = add_rolling_features(_df(), sensors=["a"], windows=(5,))
    # engine 2 cycle 1: mean must be its own value, not mixed with engine 1's last rows
    row = out[(out.unit_id == 2) & (out.cycle == 1)].iloc[0]
    assert row["a_mean5"] == row["a"]


def test_fast_last_row_features_match_reference():
    """The serving fast path must reproduce the training-time feature code exactly."""
    df = _df(30)
    df["c"] = np.random.default_rng(1).normal(size=len(df))
    sensors, windows = ["a", "b", "c"], (5, 10, 20)
    eng = df[df.unit_id == 2].reset_index(drop=True)
    ref = add_rolling_features(eng, sensors, windows).iloc[-1]
    fast = last_row_features(eng[sensors].to_numpy(), eng["cycle"].to_numpy(), sensors, windows)
    names = feature_names(sensors, windows)
    assert set(fast) == set(names)
    np.testing.assert_allclose(
        [fast[n] for n in names], ref[names].astype(float).to_numpy(), rtol=1e-9, atol=1e-9
    )
