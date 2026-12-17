"""Lazy next-step windows for PyTorch data loaders."""

from numbers import Integral

import numpy as np
import torch
from torch.utils.data import Dataset


class SlidingWindowDataset(Dataset):
    """Store one partition and slice each history and target on demand.

    Supply finite observations of shape (N,) or (N, F) in time order.
    A history length L produces N - L pairs of float32 tensors with shapes
    (L, F) and (F,), using F = 1 for a univariate series. Treat the returned
    views as read-only since adjacent samples share storage.
    """

    def __init__(self, data, sequence_length):
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, Integral):
            raise TypeError("sequence_length must be an integer")
        values = np.asarray(data)
        if values.ndim not in (1, 2) or not values.size:
            raise ValueError("expected nonempty data of shape (N,) or (N, F)")
        if values.dtype.kind not in "iuf":
            raise ValueError("data must contain real numbers")
        self.sequence_length = int(sequence_length)
        if not 1 <= self.sequence_length < len(values):
            raise ValueError("sequence_length must be positive and smaller than N")
        self.data = torch.tensor(values.reshape(len(values), -1), dtype=torch.float32)
        if not torch.isfinite(self.data).all():
            raise ValueError("data must be finite in float32")

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, index):
        """Return observations [index, index + L) and the next observation."""
        if not 0 <= index < len(self):
            raise IndexError("window index out of range")
        stop = index + self.sequence_length
        return self.data[index:stop], self.data[stop]
