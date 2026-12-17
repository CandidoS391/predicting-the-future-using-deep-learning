"""One-step forecasts from oldest-to-newest create_sequences windows."""

import numpy as np


def _windows(data):
    """Validate a nonempty batch of finite, real-valued histories."""
    windows = np.asarray(data)
    if windows.ndim not in (2, 3) or not windows.size:
        raise ValueError("expected nonempty windows of shape (N, L) or (N, L, F)")
    if windows.dtype.kind not in "iuf" or not np.isfinite(windows).all():
        raise ValueError("windows must contain finite real numbers")
    return windows


def persistence(windows):
    """Repeat the last reading of each window, returning (N,) or (N, F)."""
    return _windows(windows)[:, -1].copy()


def moving_average(windows, window_size):
    """Average the last window_size readings per sample and feature.

    Input shape (N, L) or (N, L, F) yields shape (N,) or (N, F).
    """
    histories = _windows(windows)
    if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)):
        raise TypeError("window_size must be an integer")
    window_size = int(window_size)
    if not 1 <= window_size <= histories.shape[1]:
        raise ValueError("window_size must be between 1 and the history length")
    return histories[:, -window_size:].mean(axis=1, dtype=np.float64)


def seasonal_persistence(windows, lag=96):
    """Return the reading lag steps before each target, shaped (N,) or (N, F).

    On a regular quarter-hour grid, lag 96 selects yesterday's same slot.
    """
    histories = _windows(windows)
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)):
        raise TypeError("lag must be an integer")
    lag = int(lag)
    if not 1 <= lag <= histories.shape[1]:
        raise ValueError("lag must be between 1 and the history length")
    return histories[:, -lag].copy()
