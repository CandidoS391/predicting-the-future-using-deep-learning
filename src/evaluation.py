"""Point forecast errors averaged over all samples and features."""

import numpy as np


def _errors(y_true, y_pred):
    """Require matched shapes to prevent accidental NumPy broadcasting."""
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if actual.shape != predicted.shape or actual.ndim not in (1, 2) or not actual.size:
        raise ValueError("expected matching nonempty arrays of shape (N,) or (N, F)")
    for values in (actual, predicted):
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError("expected finite real numbers")
    return actual.astype(np.float64) - predicted.astype(np.float64)


def mae(y_true, y_pred):
    """Return mean absolute error in the target units."""
    return float(np.mean(np.abs(_errors(y_true, y_pred))))


def mse(y_true, y_pred):
    """Return mean squared error in squared target units."""
    return float(np.mean(np.square(_errors(y_true, y_pred))))


def rmse(y_true, y_pred):
    """Return root mean squared error in the target units."""
    return float(np.sqrt(mse(y_true, y_pred)))


def aligned_window_indices(timestamps, history_lengths):
    """Return common target labels and window indices for a single partition.

    Supply N strictly increasing timestamps and positive integer histories.
    For maximum history H and history L, stride-one sample i targets i + L.
    Selecting samples H - L through N - L - 1 therefore gives the same
    N - H targets for every model. Each range can index a PyTorch Subset
    or select matching rows from NumPy windows, predictions and targets.
    """
    labels = np.asarray(timestamps)
    if labels.ndim != 1 or not labels.size:
        raise ValueError("timestamps must be a nonempty one-dimensional sequence")
    if not np.all(labels[1:] > labels[:-1]):
        raise ValueError("timestamps must be strictly increasing")

    lengths = tuple(history_lengths)
    if not lengths:
        raise ValueError("at least one history length is required")
    for length in lengths:
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
            raise TypeError("history lengths must be integers")
        if not 1 <= length < len(labels):
            raise ValueError("each history must leave at least one target")
    lengths = [int(length) for length in lengths]
    longest = max(lengths)
    indices = {
        length: range(longest - length, len(labels) - length)
        for length in lengths
    }
    return timestamps[longest:], indices
