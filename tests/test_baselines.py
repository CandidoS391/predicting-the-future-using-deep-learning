"""Verify rolling forecasts with synthetic histories."""

import numpy as np
import pytest

from src.baselines import moving_average, persistence, seasonal_persistence
from src.preprocessing import create_sequences


def test_aligned_one_step_forecasts():
    """A change at the first target can only influence later forecasts."""
    readings = np.arange(99)
    readings[96] = 500
    windows, targets = create_sequences(readings, 96)
    np.testing.assert_array_equal(targets, [500, 97, 98])
    np.testing.assert_array_equal(persistence(windows), [95, 500, 97])
    np.testing.assert_array_equal(moving_average(windows, 2), [94.5, 297.5, 298.5])
    np.testing.assert_array_equal(seasonal_persistence(windows), [0, 1, 2])


def test_feature_axis_and_custom_lag():
    """Aggregate only over time and count lag from the target."""
    windows = np.array([[[1, 2], [3, 6], [8, 10]]])
    np.testing.assert_array_equal(persistence(windows), [[8, 10]])
    np.testing.assert_array_equal(moving_average(windows, 3), [[4, 6]])
    np.testing.assert_array_equal(seasonal_persistence(windows, 2), [[3, 6]])


@pytest.mark.parametrize("forecast", [moving_average, seasonal_persistence])
@pytest.mark.parametrize("size", [0, -1, 4])
def test_invalid_history_length(forecast, size):
    with pytest.raises(ValueError):
        forecast([[1, 2, 3]], size)


@pytest.mark.parametrize("forecast", [moving_average, seasonal_persistence])
@pytest.mark.parametrize("size", [True, 1.5])
def test_non_integer_length(forecast, size):
    with pytest.raises(TypeError):
        forecast([[1, 2, 3]], size)


@pytest.mark.parametrize("windows", [[], [[]], [1, 2], [[np.nan]], [[np.inf]]])
def test_invalid_windows(windows):
    with pytest.raises(ValueError):
        persistence(windows)
