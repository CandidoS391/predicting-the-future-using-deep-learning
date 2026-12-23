"""Mini-batch training and ordered validation for next-step regression."""

from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import torch
from torch.nn.functional import mse_loss


def _run_epoch(model, loader, optimizer=None, max_grad_norm=None):
    """Average squared errors over all elements, including partial batches."""
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    predictions, targets = [], []
    squared_error = 0.0
    count = 0
    for windows, actual in loader:
        windows, actual = windows.to(device), actual.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        predicted = model(windows)
        if predicted.shape != actual.shape:
            raise ValueError("predictions and targets must have identical shapes")
        loss = mse_loss(predicted, actual)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite batch loss")
        if training:
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm, error_if_nonfinite=True
                )
            optimizer.step()
        else:
            predictions.append(predicted.cpu())
            targets.append(actual.cpu())
        squared_error += loss.item() * actual.numel()
        count += actual.numel()

    if not count:
        raise ValueError("loader must yield at least one target")
    return squared_error / count, predictions, targets


def train_one_epoch(model, loader, optimizer, *, max_grad_norm=None):
    """Update model weights for one pass and return mean training MSE.

    Supply (batch, time, features) windows and (batch, outputs) targets.
    Set max_grad_norm to a positive global L2 limit to clip each update.
    Move the model to the desired device before constructing the optimizer.
    """
    if optimizer is None:
        raise ValueError("training requires an optimizer")
    if max_grad_norm is not None and (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, Real)
        or not isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be finite and positive")
    loss, _, _ = _run_epoch(model, loader, optimizer, max_grad_norm)
    return loss


@torch.no_grad()
def validate(model, loader):
    """Return MSE, predictions and targets without updating weights.

    Both CPU tensors have shape (samples, outputs) in loader order.
    Use shuffle=False and drop_last=False for timestamp alignment.
    """
    loss, predictions, targets = _run_epoch(model, loader)
    return loss, torch.cat(predictions), torch.cat(targets)


def fit(model, train_loader, val_loader, optimizer, *, epochs, checkpoint_path,
        max_grad_norm=None):
    """Train for a fixed epoch count and save the lowest validation MSE.

    Pass re-iterable loaders and a dedicated checkpoint path for this run.
    Return a list of dictionaries with one-based epoch, train_loss and
    val_loss. Ties retain the earlier epoch. The model ends at the last
    epoch, so reload the selected weights before reporting metrics.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    for epoch in range(1, int(epochs) + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, max_grad_norm=max_grad_norm
        )
        val_loss, _, _ = validate(model, val_loader)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        if val_loss < best_loss:
            torch.save({**row, "model_state_dict": model.state_dict()}, path)
            best_loss = val_loss
    return history


def load_best_checkpoint(model, checkpoint_path):
    """Restore weights on the model's device and return epoch and loss metadata."""
    device = next(model.parameters()).device
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.pop("model_state_dict"))
    model.eval()
    return checkpoint
