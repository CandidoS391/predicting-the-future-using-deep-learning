"""Verify LSTM regression, gradients and the shared training pipeline."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SlidingWindowDataset
from src.lstm import LSTM
from src.rnn import VanillaRNN
from src.training import fit, load_best_checkpoint, validate


def test_architecture_and_parameter_counts():
    model = LSTM(hidden_size=16)
    assert isinstance(model.lstm, nn.LSTM)
    assert model.lstm.batch_first
    assert not model.lstm.bidirectional
    assert isinstance(model.linear, nn.Linear)
    assert (model.linear.in_features, model.linear.out_features) == (16, 1)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1233
    reference = VanillaRNN(hidden_size=16)
    assert sum(p.numel() for p in reference.parameters() if p.requires_grad) == 321


@pytest.mark.parametrize("length", [4, 96, 672])
def test_single_window_preserves_batch_and_output_dimensions(length):
    model = LSTM(hidden_size=4)
    prediction = model(torch.ones(1, length, 1))
    assert prediction.shape == (1, 1)
    assert torch.isfinite(prediction).all()


def test_stacked_forward_uses_final_hidden_state_and_resets_windows():
    torch.manual_seed(42)
    model = LSTM(input_size=2, hidden_size=5, num_layers=2, output_size=3)
    windows = torch.randn(4, 6, 2)
    zeros = torch.zeros(2, 4, 5)
    output, (hidden, cell) = model.lstm(windows, (zeros, zeros))
    assert output.shape == (4, 6, 5)
    assert hidden.shape == cell.shape == (2, 4, 5)
    predictions = model(windows)
    assert predictions.shape == (4, 3)
    torch.testing.assert_close(predictions, model.linear(hidden[-1]))
    torch.testing.assert_close(predictions[:1], model(windows[:1]))


def test_gradients_reach_early_inputs_and_all_trainable_parameters():
    torch.manual_seed(42)
    model = LSTM(input_size=2, hidden_size=4, num_layers=2)
    windows = torch.randn(3, 5, 2, requires_grad=True)
    loss = nn.functional.mse_loss(model(windows), torch.ones(3, 1))
    loss.backward()
    assert torch.isfinite(windows.grad).all()
    assert windows.grad[:, 0].abs().sum() > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_clipped_training_and_checkpoint_recovery(tmp_path):
    torch.manual_seed(42)
    train = DataLoader(SlidingWindowDataset([0, 1, 2, 1, 0, 1], 2), batch_size=2)
    validation = DataLoader(SlidingWindowDataset([2, 1, 0, 1, 2], 2), batch_size=2)
    model = LSTM(hidden_size=4)
    initial = model.lstm.weight_hh_l0.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    path = tmp_path / "lstm.pt"
    history = fit(model, train, validation, optimizer, epochs=2,
                  checkpoint_path=path, max_grad_norm=1.0)
    restored = LSTM(hidden_size=4)
    selected = load_best_checkpoint(restored, path)
    assert selected == min(history, key=lambda row: row["val_loss"])
    assert not torch.equal(initial, restored.lstm.weight_hh_l0)
    loss, predictions, targets = validate(restored, validation)
    assert loss == pytest.approx(selected["val_loss"])
    assert predictions.shape == targets.shape == (3, 1)
    assert targets.tolist() == [[0], [1], [2]]


@pytest.mark.parametrize("shape", [(4, 1), (2, 0, 1), (2, 3, 1, 1)])
def test_invalid_windows(shape):
    with pytest.raises(ValueError, match="batched windows"):
        LSTM()(torch.ones(shape))


@pytest.mark.parametrize("option", ["input_size", "hidden_size", "num_layers", "output_size"])
def test_zero_dimension(option):
    with pytest.raises(ValueError):
        LSTM(**{option: 0})
