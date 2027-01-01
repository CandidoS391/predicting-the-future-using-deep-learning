"""Tests for time-series windowing, splitting, and normalization."""

import numpy as np
import pytest

from src.preprocessing import (
    TimeSeriesNormalizer,
    chronological_split,
    create_sequences,
)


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


def test_chronological_split_defaults_preserve_order_and_dtype():
    data = np.arange(20, dtype=np.int16)[::-1]

    train, validation, test = chronological_split(data)

    np.testing.assert_array_equal(train, data[:14])
    np.testing.assert_array_equal(validation, data[14:17])
    np.testing.assert_array_equal(test, data[17:])
    assert train.dtype == validation.dtype == test.dtype == data.dtype


def test_chronological_split_preserves_features_and_assigns_remainder_to_test():
    data = np.column_stack((np.arange(9), -np.arange(9))).astype(np.float32)

    train, validation, test = chronological_split(data, 0.5, 0.25, 0.25)

    assert (train.shape, validation.shape, test.shape) == ((4, 2), (2, 2), (3, 2))
    assert train.dtype == validation.dtype == test.dtype == data.dtype
    np.testing.assert_array_equal(train, data[:4])
    np.testing.assert_array_equal(validation, data[4:6])
    np.testing.assert_array_equal(test, data[6:])


def test_chronological_split_allows_one_observation_per_partition():
    third = 1 / 3
    train, validation, test = chronological_split([10, 20, 30], third, third, third)

    np.testing.assert_array_equal(train, [10])
    np.testing.assert_array_equal(validation, [20])
    np.testing.assert_array_equal(test, [30])


@pytest.mark.parametrize(
    "proportions",
    [
        (0.8, 0.1, 0.2),
        (0.6, 0.1, 0.1),
        (0.8, 0.2, 0),
        (0.8, -0.1, 0.3),
        (1, 0.1, 0.1),
        (True, 0.1, 0.1),
        ("0.8", 0.1, 0.1),
        (np.nan, 0.1, 0.1),
        (np.inf, 0.1, 0.1),
    ],
)
def test_chronological_split_rejects_invalid_proportions(proportions):
    with pytest.raises(ValueError, match="split proportions"):
        chronological_split(np.arange(20), *proportions)


@pytest.mark.parametrize(
    ("data", "proportions"),
    [([1, 2], (0.5, 0.25, 0.25)), (np.arange(10), (0.05, 0.5, 0.45))],
)
def test_chronological_split_rejects_empty_partitions(data, proportions):
    with pytest.raises(ValueError, match="each split"):
        chronological_split(data, *proportions)


@pytest.mark.parametrize("data", [42, [], np.empty((4, 0)), np.zeros((2, 3, 4))])
def test_chronological_split_rejects_invalid_series(data):
    with pytest.raises(ValueError, match="data must"):
        chronological_split(data)


@pytest.mark.parametrize(
    ("method", "expected_train", "expected_validation", "expected_test"),
    [
        ("minmax", [0, 1], [5, 6], [-5, -6]),
        ("standard", [-1, 1], [9, 11], [-11, -13]),
    ],
)
def test_normalizer_uses_only_training_statistics(
    method, expected_train, expected_validation, expected_test
):
    train, validation, test = chronological_split(
        [0, 2, 10, 12, -10, -12], 0.34, 0.34, 0.32
    )
    normalizer = TimeSeriesNormalizer(train, method)

    np.testing.assert_allclose(normalizer.transform(validation), expected_validation)
    np.testing.assert_allclose(normalizer.transform(test), expected_test)
    np.testing.assert_allclose(normalizer.transform(train), expected_train)


@pytest.mark.parametrize("method", ["minmax", "standard"])
@pytest.mark.parametrize(
    "data", [[1, 3, 5], [[1], [3], [5]], [[1, 10], [3, 11], [5, 13]]]
)
def test_normalizer_round_trip_preserves_shape(method, data):
    normalizer = TimeSeriesNormalizer(data, method)

    scaled = normalizer.transform(data)
    restored = normalizer.inverse_transform(scaled)

    assert scaled.shape == restored.shape == np.shape(data)
    np.testing.assert_allclose(restored, data)


@pytest.mark.parametrize(
    ("method", "scaled_train", "scaled_future"),
    [
        ("minmax", [[0, 0], [0, 1]], [[2, 2]]),
        ("standard", [[0, -1], [0, 1]], [[2, 3]]),
    ],
)
def test_normalizer_handles_constant_features(method, scaled_train, scaled_future):
    train = [[5, 10], [5, 20]]
    future = [[7, 30]]
    normalizer = TimeSeriesNormalizer(train, method)

    np.testing.assert_allclose(normalizer.transform(train), scaled_train)
    np.testing.assert_allclose(normalizer.transform(future), scaled_future)
    np.testing.assert_allclose(normalizer.inverse_transform(scaled_future), future)


def test_normalizer_allows_single_observation_training_data():
    normalizer = TimeSeriesNormalizer([5])

    np.testing.assert_allclose(normalizer.transform([[5], [7]]), [[0], [2]])
    np.testing.assert_allclose(normalizer.inverse_transform([0, 2]), [5, 7])


def test_normalizer_rejects_unknown_method():
    with pytest.raises(ValueError, match="method must"):
        TimeSeriesNormalizer([1, 2], "unknown")


@pytest.mark.parametrize(
    "data",
    [42, [], np.empty((4, 0)), np.zeros((2, 3, 4)), [np.nan], [np.inf], ["bad"]],
)
def test_normalizer_rejects_invalid_data_on_fit_and_transform(data):
    with pytest.raises(ValueError):
        TimeSeriesNormalizer(data)

    normalizer = TimeSeriesNormalizer([1, 2])
    with pytest.raises(ValueError):
        normalizer.transform(data)
    with pytest.raises(ValueError):
        normalizer.inverse_transform(data)


@pytest.mark.parametrize("method", ["minmax", "standard"])
def test_normalizer_rejects_feature_count_mismatches(method):
    normalizer = TimeSeriesNormalizer([[1, 10], [3, 20]], method)

    with pytest.raises(ValueError, match="same feature count"):
        normalizer.transform([1, 2])
    with pytest.raises(ValueError, match="same feature count"):
        normalizer.inverse_transform([[1, 2, 3]])


@pytest.mark.parametrize("method", ["minmax", "standard"])
def test_export_normalization_parameters(method):
    normalizer = TimeSeriesNormalizer([[2, 3], [2, 7]], method)
    values = np.array([[3, 8]])
    params = normalizer.parameters()
    if method == "standard":
        scaled = (values - params["mean"]) / params["scale"]
    else:
        scaled = values * params["scale"] + params["offset"]
    np.testing.assert_allclose(scaled, normalizer.transform(values))
    params["scale"][0] = 0
    assert normalizer.parameters()["scale"][0] == 1
