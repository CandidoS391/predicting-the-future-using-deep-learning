"""Check point forecast errors in known units."""

import numpy as np
import pytest

from src.evaluation import aligned_window_indices, mae, mse, rmse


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


@pytest.mark.parametrize("lengths", [(4, 96, 672), (96, 4), (4,), (96, 96)])
def test_aligned_window_indices(lengths):
    """Align by the longest requested history, independent of order."""
    times = np.datetime64("2014-01-01") + np.arange(700) * np.timedelta64(15, "m")
    labels, rows = aligned_window_indices(times, lengths)
    longest = max(lengths)
    np.testing.assert_array_equal(labels, times[longest:])
    for length in lengths:
        assert rows[length].start == longest - length
        assert rows[length][-1] == len(times) - length - 1
        np.testing.assert_array_equal(times[length:][rows[length]], labels)


def test_only_last_target_is_available():
    labels, rows = aligned_window_indices(np.arange(673), [4, np.int64(672)])
    np.testing.assert_array_equal(labels, [672])
    assert list(rows[4]) == [668]
    assert list(rows[672]) == [0]


@pytest.mark.parametrize("lengths", [[], [0], [1, -1], [1, 4], [5]])
def test_invalid_history_for_partition(lengths):
    with pytest.raises(ValueError):
        aligned_window_indices(np.arange(4), lengths)


@pytest.mark.parametrize("length", [True, 1.5, "4"])
def test_noninteger_alignment_history(length):
    with pytest.raises(TypeError):
        aligned_window_indices(np.arange(10), [length])


@pytest.mark.parametrize("times", [[], [[1, 2]], [1, 1, 2], [1, 3, 2]])
def test_invalid_timestamp_order_or_shape(times):
    with pytest.raises(ValueError):
        aligned_window_indices(times, [1])
