import numpy as np
import pandas as pd
import pytest

from turborul.data.labeling import add_rul, add_test_labels
from turborul.data.split import split_by_engine
from turborul.features.scaling import apply_scaler, fit_scaler


def _toy(n_units=10, n_cycles=(5, 8)):
    rows = []
    for u in range(1, n_units + 1):
        n = n_cycles[u % 2]
        for c in range(1, n + 1):
            rows.append({"unit_id": u, "cycle": c, "s2": float(c * u), "s3": float(c)})
    return pd.DataFrame(rows)


def test_rul_last_cycle_is_zero_and_never_negative():
    df = add_rul(_toy())
    last = df.loc[df.groupby("unit_id")["cycle"].idxmax()]
    assert (last["rul"] == 0).all()
    assert (df["rul"] >= 0).all()


def test_rul_values_hand_computed():
    df = add_rul(pd.DataFrame({"unit_id": [1, 1, 1], "cycle": [1, 2, 3]}))
    assert df["rul"].tolist() == [2, 1, 0]


def test_rul_cap_applied():
    df = add_rul(_toy(), rul_cap=3)
    assert df["rul"].max() == 3
    assert (df["rul"] >= 0).all()


def test_test_labels_one_row_per_engine_at_last_cycle():
    test = _toy(3)
    rul = pd.DataFrame({"unit_id": [1, 2, 3], "true_rul": [10, 200, 5]})
    out = add_test_labels(test, rul, rul_cap=125)
    assert len(out) == 3
    assert out.set_index("unit_id")["cycle"].to_dict() == {1: 8, 2: 5, 3: 8}
    assert out["true_rul_capped"].tolist() == [10, 125, 5]


def test_test_labels_missing_rul_raises():
    with pytest.raises(ValueError):
        add_test_labels(_toy(3), pd.DataFrame({"unit_id": [1, 2], "true_rul": [1, 2]}))


def test_no_engine_in_both_train_and_val():
    df = _toy(50)
    tr, va = split_by_engine(df, 0.2, seed=42)
    assert set(tr["unit_id"]).isdisjoint(va["unit_id"])
    assert va["unit_id"].nunique() == 10
    assert len(tr) + len(va) == len(df)


def test_split_is_reproducible():
    df = _toy(50)
    a, _ = split_by_engine(df, 0.2, seed=42)
    b, _ = split_by_engine(df, 0.2, seed=42)
    assert a["unit_id"].unique().tolist() == b["unit_id"].unique().tolist()


def test_scaler_fit_on_train_only():
    train = pd.DataFrame({"s2": [0.0, 10.0]})
    val = pd.DataFrame({"s2": [20.0]})
    sc = fit_scaler(train, ["s2"])
    assert sc.data_max_[0] == 10.0  # val value 20 did not influence the fit
    assert np.isclose(apply_scaler(val, sc, ["s2"])["s2"].iloc[0], 2.0)  # outside [0,1]: expected
