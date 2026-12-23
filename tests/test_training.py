"""Verify CPU updates, ordered inference and regression loss aggregation."""

import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import SlidingWindowDataset
from src.rnn import VanillaRNN
from src.training import fit, load_best_checkpoint, train_one_epoch, validate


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


def test_fit_restores_earlier_minimum(tmp_path):
    """Fit toward 2 while validation favors the first update to 1."""
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    x = torch.ones(1, 1)
    path = tmp_path / "checkpoints" / "best.pt"
    history = fit(
        model, [(x, 2 * x)], [(x, x)], optimizer, epochs=3, checkpoint_path=path
    )
    assert [row["epoch"] for row in history] == [1, 2, 3]
    assert [row["train_loss"] for row in history] == [4, 1, 0.25]
    assert [row["val_loss"] for row in history] == [0, 0.25, 0.5625]
    assert model.weight.item() == 1.75
    selected = load_best_checkpoint(model, path)
    assert selected == history[0]
    assert not model.training
    assert validate(model, [(x, x)])[0] == 0


def test_fit_keeps_first_tie(tmp_path):
    model = VanillaRNN(hidden_size=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    loader = DataLoader(SlidingWindowDataset([1, 2, 3], 2))
    path = tmp_path / "best.pt"
    history = fit(model, loader, loader, optimizer, epochs=2, checkpoint_path=path)
    assert history[0]["val_loss"] == history[1]["val_loss"]
    assert load_best_checkpoint(model, path)["epoch"] == 1


@pytest.mark.parametrize("limit, expected", [(None, 20), (0.5, 0.5)])
def test_fit_clips_before_optimizer_step(tmp_path, limit, expected):
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    x = torch.ones(1, 1)
    fit(model, [(x, 10 * x)], [(x, x)], optimizer, epochs=1,
        checkpoint_path=tmp_path / "best.pt", max_grad_norm=limit)
    assert model.weight.item() == pytest.approx(expected)


@pytest.mark.parametrize("epochs", [0, -1, True, 1.5])
def test_invalid_epochs(tmp_path, epochs):
    with pytest.raises(ValueError, match="epochs"):
        fit(VanillaRNN(), [], [], None, epochs=epochs,
            checkpoint_path=tmp_path / "best.pt")


@pytest.mark.parametrize("limit", [0, -1, True, float("nan"), float("inf")])
def test_invalid_clip_limit(limit):
    model = VanillaRNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="max_grad_norm"):
        train_one_epoch(model, [], optimizer, max_grad_norm=limit)
