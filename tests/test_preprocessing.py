"""Tests for stride-one, single-step forecasting windows."""

import numpy as np
import pytest

from src.preprocessing import create_sequences


def test_univariate_windows_and_targets():
    windows, targets = create_sequences([2, 4, 8, 16, 32], 2)

    np.testing.assert_array_equal(windows, [[2, 4], [4, 8], [8, 16]])
    np.testing.assert_array_equal(targets, [8, 16, 32])


def test_multivariate_windows_and_targets_preserve_feature_order():
    data = np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.float32)

    windows, targets = create_sequences(data, np.int64(2))

    np.testing.assert_array_equal(
        windows, [[[1, 10], [2, 20]], [[2, 20], [3, 30]]]
    )
    np.testing.assert_array_equal(targets, [[3, 30], [4, 40]])
    assert windows.dtype == targets.dtype == data.dtype


def test_one_step_window_on_single_feature_column_keeps_feature_axis():
    windows, targets = create_sequences([[3], [5], [7]], 1)

    np.testing.assert_array_equal(windows, [[[3]], [[5]]])
    np.testing.assert_array_equal(targets, [[5], [7]])


def test_longest_valid_window_produces_one_sample():
    windows, targets = create_sequences([10, 20, 30], 2)

    np.testing.assert_array_equal(windows, [[10, 20]])
    np.testing.assert_array_equal(targets, [30])


def test_outputs_are_independent_of_the_input():
    data = np.arange(5)
    windows, targets = create_sequences(data, 2)

    assert not np.shares_memory(windows, data)
    assert not np.shares_memory(targets, data)
    np.testing.assert_array_equal(data, [0, 1, 2, 3, 4])


@pytest.mark.parametrize("sequence_length", [0, -1])
def test_rejects_non_positive_lengths(sequence_length):
    with pytest.raises(ValueError, match="must be positive"):
        create_sequences([1, 2, 3], sequence_length)


@pytest.mark.parametrize("sequence_length", [True, np.bool_(False), 2.0, "2", None])
def test_rejects_non_integer_lengths(sequence_length):
    with pytest.raises(TypeError, match="must be an integer"):
        create_sequences([1, 2, 3], sequence_length)


@pytest.mark.parametrize(
    ("data", "sequence_length"),
    [([], 1), ([1], 1), ([1, 2], 2), ([1, 2], 3), (np.empty((0, 2)), 1)],
)
def test_rejects_series_without_a_window_and_target(data, sequence_length):
    with pytest.raises(ValueError, match="smaller than the number of observations"):
        create_sequences(data, sequence_length)


@pytest.mark.parametrize("data", [1, np.zeros((2, 3, 4))])
def test_rejects_unsupported_input_dimensions(data):
    with pytest.raises(ValueError, match="data must have shape"):
        create_sequences(data, 1)


def test_rejects_zero_feature_columns():
    with pytest.raises(ValueError, match="at least one feature"):
        create_sequences(np.empty((3, 0)), 1)
