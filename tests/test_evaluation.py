"""Check point forecast errors in known units."""

import numpy as np
import pytest

from src.evaluation import mae, mse, rmse


def test_known_errors():
    """Subtract in floating point even when readings are unsigned."""
    actual = np.array([0, 6], dtype=np.uint8)
    predicted = np.array([3, 2], dtype=np.uint8)
    assert mae(actual, predicted) == 3.5
    assert mse(actual, predicted) == 12.5
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(12.5))


@pytest.mark.parametrize("metric", [mae, mse, rmse])
def test_perfect_forecast(metric):
    values = [[1, 4], [0, 3]]
    assert metric(values, values) == 0


@pytest.mark.parametrize("metric", [mae, mse, rmse])
@pytest.mark.parametrize("actual, predicted", [
    ([], []), ([1, 2], [1]), ([1, 2], [[1], [2]]),
    ([np.nan], [0]), ([0], [np.inf]),
])
def test_invalid_pairs(metric, actual, predicted):
    with pytest.raises(ValueError):
        metric(actual, predicted)
