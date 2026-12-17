"""Verify CPU updates, ordered inference and regression loss aggregation."""

import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import SlidingWindowDataset
from src.rnn import VanillaRNN
from src.training import train_one_epoch, validate


def test_train_then_validate():
    torch.manual_seed(42)
    model = VanillaRNN(hidden_size=4)
    loader = DataLoader(SlidingWindowDataset([0, 1, 2, 3, 4], 2), batch_size=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.rnn.weight_ih_l0.detach().clone()
    model.eval()
    loss = train_one_epoch(model, loader, optimizer)
    assert model.training and 0 <= loss < float("inf")
    assert not torch.equal(before, model.rnn.weight_ih_l0)

    trained = [p.detach().clone() for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    loss, predictions, targets = validate(model, loader)
    assert not model.training and not predictions.requires_grad
    assert predictions.shape == targets.shape == (3, 1)
    assert targets.tolist() == [[2], [3], [4]]
    assert loss == pytest.approx((predictions - targets).square().mean().item())
    for original, parameter in zip(trained, model.parameters()):
        assert torch.equal(original, parameter)
        assert parameter.grad is None


def test_partial_batch_weighting():
    model = VanillaRNN(hidden_size=2)
    torch.nn.init.zeros_(model.linear.weight)
    torch.nn.init.zeros_(model.linear.bias)
    loader = DataLoader(SlidingWindowDataset([0, 0, 0, 3], 1), batch_size=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    assert train_one_epoch(model, loader, optimizer) == pytest.approx(3)
    assert validate(model, loader)[0] == pytest.approx(3)


def test_reject_broadcasting_and_empty_loader():
    model = VanillaRNN(output_size=2)
    with pytest.raises(ValueError, match="identical shapes"):
        validate(model, DataLoader(SlidingWindowDataset([0, 1], 1)))
    with pytest.raises(ValueError, match="at least one"):
        validate(model, [])


def test_nonfinite_loss():
    model = VanillaRNN()
    batch = (torch.zeros(1, 2, 1), torch.full((1, 1), float("nan")))
    with pytest.raises(FloatingPointError):
        validate(model, [batch])
