"""Preprocessing helpers for time-series forecasting."""

from math import isclose
from numbers import Real

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils.validation import check_array


def create_sequences(data, sequence_length):
    """Create stride-one windows and their next-step forecasting targets.

    For N observations and a window length L, use zero-based start indices
    i = 0, ..., N - L - 1. Window i is data[i : i + L], with the stop index
    excluded. Its target is data[i + L], the observation immediately after
    the window. For multivariate data, the target includes every feature.

    Args:
        data: Array-like observations ordered along axis 0. Use shape (N,)
            for a univariate series or (N, F) for F features.
        sequence_length: Positive integer window length L, with L < N.

    Returns:
        A tuple (X, y) of NumPy arrays. For shape (N,), X has shape
        (N - L, L) and y has shape (N - L,). For shape (N, F), X has
        shape (N - L, L, F) and y has shape (N - L, F).

    Raises:
        TypeError: If sequence_length is not an integer or is a boolean.
        ValueError: If data is not one- or two-dimensional, has no feature
            columns, or cannot provide a window and its next observation.
            Also raised if sequence_length is less than one.
    """
    if isinstance(sequence_length, (bool, np.bool_)) or not isinstance(
        sequence_length, (int, np.integer)
    ):
        raise TypeError("sequence_length must be an integer")
    sequence_length = int(sequence_length)
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")

    observations = np.asarray(data)
    if observations.ndim not in (1, 2):
        raise ValueError("data must have shape (N,) or (N, F)")
    if observations.ndim == 2 and observations.shape[1] == 0:
        raise ValueError("data must contain at least one feature")

    sample_count = observations.shape[0] - sequence_length
    if sample_count <= 0:
        raise ValueError(
            "sequence_length must be smaller than the number of observations"
        )

    windows = np.empty(
        (sample_count, sequence_length) + observations.shape[1:],
        dtype=observations.dtype,
    )
    for start in range(sample_count):
        windows[start] = observations[start : start + sequence_length]

    targets = observations[sequence_length:].copy()
    return windows, targets


def _time_series_array(data):
    """Convert ordered observations to a nonempty array with a time axis."""
    observations = np.asarray(data)
    if observations.ndim not in (1, 2):
        raise ValueError("data must have shape (N,) or (N, F)")
    if observations.shape[0] == 0:
        raise ValueError("data must contain at least one observation")
    if observations.ndim == 2 and observations.shape[1] == 0:
        raise ValueError("data must contain at least one feature")
    return observations


def chronological_split(data, train_size=0.7, validation_size=0.15, test_size=0.15):
    """Split observations into contiguous training, validation, and test sets.

    Args:
        data: Observations ordered from earliest to latest on axis 0, with
            shape (N,) or (N, F).
        train_size: Proportion allocated to training.
        validation_size: Proportion allocated to validation.
        test_size: Proportion allocated to testing.

    Returns:
        Three arrays in training, validation, and test order. Training and
        validation receive floor(N * proportion) rows each. Testing receives
        the remaining rows. Slices preserve the input dtype and feature shape
        and may share memory with the input array.

    Raises:
        ValueError: If the series shape is invalid, the proportions are not
            finite real numbers strictly between 0 and 1 that sum to 1
            within 1e-8, or any split would be empty.
    """
    observations = _time_series_array(data)
    proportions = (train_size, validation_size, test_size)
    if any(
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, Real)
        or not 0 < size < 1
        for size in proportions
    ):
        raise ValueError("split proportions must be real numbers between 0 and 1")
    if not isclose(sum(proportions), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("split proportions must sum to 1")

    observation_count = observations.shape[0]
    train_count = int(observation_count * train_size)
    validation_count = int(observation_count * validation_size)
    validation_end = train_count + validation_count
    if min(train_count, validation_count, observation_count - validation_end) < 1:
        raise ValueError("each split must contain at least one observation")

    return (
        observations[:train_count],
        observations[train_count:validation_end],
        observations[validation_end:],
    )


class TimeSeriesNormalizer:
    """Fit a feature-wise scaler using only the supplied training observations.

    Args:
        training_data: Finite numeric observations from the training split,
            shaped (N,) or (N, F).
        method: "minmax" for training-range scaling to [0, 1], or "standard"
            for centering and scaling by the training population standard
            deviation.

    A constant training feature uses a scale divisor of 1. Its training
    values map to zero and differences in future observations stay reversible.
    Min-max scaling leaves out-of-range values unclipped.
    """

    def __init__(self, training_data, method="standard"):
        if method == "minmax":
            self._scaler = MinMaxScaler()
        elif method == "standard":
            self._scaler = StandardScaler()
        else:
            raise ValueError("method must be 'minmax' or 'standard'")

        matrix, _ = self._as_feature_matrix(training_data)
        self._scaler.fit(matrix)

    @staticmethod
    def _as_feature_matrix(data):
        observations = _time_series_array(data)
        matrix = observations.reshape(len(observations), -1)
        return check_array(matrix, dtype="numeric"), observations.shape

    def _prepare_transform(self, data):
        matrix, shape = self._as_feature_matrix(data)
        if matrix.shape[1] != self._scaler.n_features_in_:
            raise ValueError("data must have the same feature count as training data")
        return matrix, shape

    def transform(self, data):
        """Scale (N,) or (N, F) observations with fitted training parameters.

        The returned floating-point array has the same shape as data.
        """
        matrix, shape = self._prepare_transform(data)
        return self._scaler.transform(matrix).reshape(shape)

    def inverse_transform(self, data):
        """Restore scaled (N,) or (N, F) observations to their original units.

        The returned floating-point array has the same shape as data.
        """
        matrix, shape = self._prepare_transform(data)
        return self._scaler.inverse_transform(matrix).reshape(shape)

    def parameters(self):
        """Return a serializable copy of the fitted feature-wise transform."""
        if isinstance(self._scaler, StandardScaler):
            return {
                "method": "standard",
                "mean": self._scaler.mean_.tolist(),
                "scale": self._scaler.scale_.tolist(),
            }
        return {
            "method": "minmax",
            "data_min": self._scaler.data_min_.tolist(),
            "data_max": self._scaler.data_max_.tolist(),
            "scale": self._scaler.scale_.tolist(),
            "offset": self._scaler.min_.tolist(),
        }
