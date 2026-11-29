import math

import pytest

from turborul.evaluation.metrics import all_metrics, mae, nasa_score, rmse


def test_rmse_and_mae_hand_computed():
    # errors: +3, -4  -> rmse = sqrt((9+16)/2) = sqrt(12.5), mae = 3.5
    assert rmse([10, 20], [13, 16]) == pytest.approx(math.sqrt(12.5))
    assert mae([10, 20], [13, 16]) == pytest.approx(3.5)


def test_perfect_prediction_is_zero():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0
    assert nasa_score([1, 2, 3], [1, 2, 3]) == 0


def test_nasa_score_early_prediction():
    # d = -13  -> exp(1) - 1
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)


def test_nasa_score_late_prediction():
    # d = +10 -> exp(1) - 1
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)


def test_nasa_score_is_asymmetric():
    # same absolute error of 10: late must cost more than early
    assert nasa_score([50], [60]) > nasa_score([50], [40])


def test_nasa_score_sum_and_mean():
    y_t, y_p = [50, 50], [37, 60]
    total = 2 * (math.e - 1)
    assert nasa_score(y_t, y_p) == pytest.approx(total)
    assert nasa_score(y_t, y_p, mean=True) == pytest.approx(total / 2)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        rmse([1, 2], [1])


def test_all_metrics_keys():
    assert set(all_metrics([1, 2], [1, 3])) == {"rmse", "mae", "nasa_score", "nasa_score_mean"}
