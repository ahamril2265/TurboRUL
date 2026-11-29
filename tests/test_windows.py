import numpy as np
import pandas as pd

from turborul.features.windows import last_windows, make_windows


def _df():
    rows = []
    for u, n in ((1, 6), (2, 4)):
        for c in range(1, n + 1):
            rows.append({"unit_id": u, "cycle": c, "a": 100 * u + c, "b": -c, "rul": n - c})
    return pd.DataFrame(rows)


def test_shapes_and_stride_one():
    X, y, units = make_windows(_df(), ["a", "b"], window_size=3)
    assert X.shape == (10, 3, 2) and y.shape == (10,) and units.shape == (10,)
    assert X.dtype == np.float32


def test_window_content_and_label_at_last_cycle():
    X, y, units = make_windows(_df(), ["a", "b"], window_size=3)
    # engine 1, cycle 5 is row index 4: window = cycles 3,4,5
    assert X[4][:, 0].tolist() == [103, 104, 105]
    assert y[4] == 1  # rul at cycle 5 of a 6-cycle engine
    assert units[4] == 1


def test_edge_padding_repeats_first_row_not_zeros():
    X, _, _ = make_windows(_df(), ["a", "b"], window_size=3)
    assert X[0][:, 0].tolist() == [101, 101, 101]  # cycle 1: all padding = first row
    assert X[1][:, 0].tolist() == [101, 101, 102]


def test_windows_never_mix_engines():
    X, _, units = make_windows(_df(), ["a", "b"], window_size=3)
    # engine 2 (values 201..204): its first window must contain no engine-1 values (<200)
    assert (X[units == 2][:, :, 0] >= 200).all()


def test_last_windows_one_per_engine():
    X, units = last_windows(_df(), ["a", "b"], window_size=3)
    assert units.tolist() == [1, 2]
    assert X[0][:, 0].tolist() == [104, 105, 106]
    assert X[1][:, 0].tolist() == [202, 203, 204]


def test_row_order_independent_of_input_order():
    shuffled = _df().sample(frac=1, random_state=0)
    X1, y1, _ = make_windows(_df(), ["a", "b"], 3)
    X2, y2, _ = make_windows(shuffled, ["a", "b"], 3)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
