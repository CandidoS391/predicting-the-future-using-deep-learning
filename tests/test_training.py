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


@pytest.fixture
def linear_run(tmp_path):
    """Supply a scalar regression task with hand-checkable SGD updates."""
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    x = torch.ones(1, 1)
    return model, optimizer, [(x, 2 * x)], [(x, x)], tmp_path / "best.pt"


@pytest.mark.parametrize("restore_best, expected", [(False, 1.75), (True, 1.0)])
def test_patience_and_optional_restoration(linear_run, restore_best, expected):
    model, optimizer, train, val, path = linear_run
    history = fit(model, train, val, optimizer, epochs=10, checkpoint_path=path,
                  patience=2, restore_best=restore_best)
    assert [row["epoch"] for row in history] == [1, 2, 3]
    assert [row["learning_rate"] for row in history] == [0.25] * 3
    assert model.weight.item() == expected
    assert load_best_checkpoint(model, path) == history[0]


def test_small_improvements_still_save_best_checkpoint(linear_run):
    """A gain equal to min_delta does not reset patience."""
    model, optimizer, train, _, path = linear_run
    history = fit(model, train, train, optimizer, epochs=8, checkpoint_path=path,
                  patience=1, min_delta=0.75, restore_best=True)
    assert [row["val_loss"] for row in history] == [1, 0.25]
    assert model.weight.item() == 1.5
    assert load_best_checkpoint(model, path) == history[1]


def test_patience_resets_on_cumulative_improvement(linear_run):
    """Loss decreases 1 -> 0.25 -> 0.0625, crossing 0.8 on epoch 3."""
    model, optimizer, train, _, path = linear_run
    history = fit(model, train, train, optimizer, epochs=8, checkpoint_path=path,
                  patience=2, min_delta=0.8)
    assert len(history) == 5
    assert load_best_checkpoint(model, path) == history[-1]


def test_plateau_uses_validation_and_records_rate_before_step(linear_run):
    """Validation worsens while training loss falls, triggering reductions."""
    model, optimizer, train, val, path = linear_run
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=0
    )
    history = fit(model, train, val, optimizer, epochs=4, checkpoint_path=path,
                  scheduler=scheduler)
    assert [row["learning_rate"] for row in history] == [0.25, 0.25, 0.125, 0.0625]
    assert optimizer.param_groups[0]["lr"] == 0.03125


def test_cosine_steps_once_per_completed_epoch(linear_run):
    model, optimizer, train, val, path = linear_run
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    history = fit(model, train * 2, val, optimizer, epochs=8, checkpoint_path=path,
                  scheduler=scheduler, patience=2, restore_best=True)
    assert len(history) == 3
    assert [row["learning_rate"] for row in history] == pytest.approx(
        [0.25, 0.21338835, 0.125]
    )
    assert scheduler.last_epoch == len(history)
    assert validate(model, val)[0] == pytest.approx(history[0]["val_loss"])


def test_multiple_learning_rates_are_snapshots(tmp_path):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD([
        {"params": [model.weight], "lr": 0.1},
        {"params": [model.bias], "lr": 0.2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    batch = [(torch.ones(1, 1), torch.ones(1, 1))]
    history = fit(model, batch, batch, optimizer, epochs=2,
                  checkpoint_path=tmp_path / "best.pt", scheduler=scheduler)
    assert history[0]["learning_rates"] == [0.1, 0.2]
    assert history[1]["learning_rates"] == pytest.approx([0.05, 0.1])
    assert history[0]["learning_rate"] == 0.1


@pytest.mark.parametrize("options, error", [
    ({"patience": 0}, ValueError),
    ({"patience": -1}, ValueError),
    ({"patience": True}, ValueError),
    ({"patience": 1.5}, ValueError),
    ({"min_delta": -0.1}, ValueError),
    ({"min_delta": float("nan")}, ValueError),
    ({"min_delta": float("inf")}, ValueError),
    ({"min_delta": False}, ValueError),
    ({"restore_best": "false"}, TypeError),
    ({"scheduler": "cosine"}, TypeError),
])
def test_invalid_fit_options_before_training(linear_run, options, error):
    model, optimizer, train, val, path = linear_run
    with pytest.raises(error):
        fit(model, train, val, optimizer, epochs=2, checkpoint_path=path, **options)
    assert model.weight.item() == 0
    assert not path.exists()


def test_scheduler_configuration_must_match_training(linear_run):
    model, optimizer, train, val, path = linear_run
    other = torch.optim.SGD(model.parameters(), lr=0.1)
    for scheduler in (
        torch.optim.lr_scheduler.CosineAnnealingLR(other, T_max=2),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=0),
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max"),
    ):
        with pytest.raises(ValueError):
            fit(model, train, val, optimizer, epochs=2, checkpoint_path=path,
                scheduler=scheduler)
    assert not path.exists()
