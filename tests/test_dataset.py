"""Check lazy windows against the established chronological preprocessing."""

import numpy as np
import pytest
import torch

from src.dataset import SlidingWindowDataset
from src.preprocessing import chronological_split, create_sequences


@pytest.mark.parametrize("features", [1, 2])
def test_lazy_windows_match_reference(features):
    values = np.arange(8 * features).reshape(8, features)
    windows, targets = create_sequences(values, 3)
    dataset = SlidingWindowDataset(values.squeeze(), np.int64(3))
    assert len(dataset) == 5
    for i, (history, target) in enumerate(dataset):
        assert history.dtype == target.dtype == torch.float32
        np.testing.assert_array_equal(history.numpy(), windows[i])
        np.testing.assert_array_equal(target.numpy(), targets[i])
        assert history.data_ptr() == dataset.data[i].data_ptr()
        assert target.data_ptr() == dataset.data[i + 3].data_ptr()


def test_validation_timestamp_alignment():
    train, validation, _ = chronological_split(np.arange(140256))
    dataset = SlidingWindowDataset(validation, 96)
    assert len(dataset) == 20942
    history, target = dataset[0]
    assert history[0].item() == len(train)
    assert history[-1].item() == len(train) + 95
    assert target.item() == len(train) + 96
    assert dataset[len(dataset) - 1][1].item() == validation[-1]


@pytest.mark.parametrize("index", [-1, 1])
def test_single_window_bounds(index):
    dataset = SlidingWindowDataset([1, 2, 3], 2)
    assert len(dataset) == 1
    with pytest.raises(IndexError):
        dataset[index]


@pytest.mark.parametrize("values", [
    [], [[], []], np.zeros((2, 1, 1)), [1, np.inf], [np.nan, 1], ["a", "b"],
])
def test_invalid_data(values):
    with pytest.raises(ValueError):
        SlidingWindowDataset(values, 1)


@pytest.mark.parametrize("length", [0, -1, 3])
def test_invalid_length(length):
    with pytest.raises(ValueError):
        SlidingWindowDataset([1, 2, 3], length)


@pytest.mark.parametrize("length", [True, 1.5])
def test_noninteger_length(length):
    with pytest.raises(TypeError):
        SlidingWindowDataset([1, 2, 3], length)
