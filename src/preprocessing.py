"""Preprocessing helpers for time-series forecasting."""

import numpy as np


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
