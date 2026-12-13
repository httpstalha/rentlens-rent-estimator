import math

import pytest

from rentlens import metrics
from rentlens.model import RidgeRegressor


def test_ridge_recovers_linear_relationship():
    x = [[float(i), float(i % 3)] for i in range(60)]
    y = [5 + 2 * row[0] - 3 * row[1] for row in x]
    model = RidgeRegressor(0.01).fit(x, y)
    assert model.predict([10.0, 1.0]) == pytest.approx(22.0, abs=0.5)
    assert model.residual_std < 0.5


def test_ridge_shrinks_weights_with_large_lambda():
    x = [[float(i)] for i in range(30)]
    y = [3 * row[0] for row in x]
    small = RidgeRegressor(0.01).fit(x, y)
    big = RidgeRegressor(10000).fit(x, y)
    assert abs(big.weights[0]) < abs(small.weights[0])


def test_ridge_rejects_bad_input():
    with pytest.raises(ValueError):
        RidgeRegressor(-1)
    with pytest.raises(ValueError):
        RidgeRegressor().fit([], [])
    with pytest.raises(ValueError):
        RidgeRegressor().fit([[1.0], [1.0, 2.0]], [1.0, 2.0])


def test_predict_wrong_width():
    model = RidgeRegressor().fit([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        model.predict([1.0, 2.0])


def test_contributions_sum_to_prediction_minus_intercept():
    x = [[float(i), float(i * i % 7)] for i in range(40)]
    y = [1 + row[0] + 0.5 * row[1] for row in x]
    model = RidgeRegressor(0.1).fit(x, y)
    row = [9.0, 4.0]
    assert sum(model.contributions(row)) == pytest.approx(
        model.predict(row) - model.intercept
    )


@pytest.mark.parametrize("fn,expected", [
    (metrics.mae, 2 / 3), (metrics.rmse, math.sqrt(4 / 3)), (metrics.r2, -1.0),
])
def test_metrics_known_values(fn, expected):
    assert fn([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]) == pytest.approx(expected)


def test_mape_and_median_ape():
    assert metrics.mape([100.0, 200.0], [110.0, 180.0]) == pytest.approx(0.1)
    assert metrics.median_ape([100.0, 200.0, 100.0], [110.0, 180.0, 100.0]) == pytest.approx(0.1)


def test_metrics_reject_mismatch_and_zero():
    with pytest.raises(ValueError):
        metrics.mae([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        metrics.mape([0.0], [1.0])


def test_r2_perfect_and_constant():
    assert metrics.r2([1.0, 2.0], [1.0, 2.0]) == 1.0
    assert metrics.r2([5.0, 5.0], [5.0, 5.0]) == 1.0
