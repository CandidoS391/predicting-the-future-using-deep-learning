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
