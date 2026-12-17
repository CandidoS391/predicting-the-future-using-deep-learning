"""Mini-batch training and ordered validation for next-step regression."""

import torch
from torch.nn.functional import mse_loss


def _run_epoch(model, loader, optimizer=None):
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
            optimizer.step()
        else:
            predictions.append(predicted.cpu())
            targets.append(actual.cpu())
        squared_error += loss.item() * actual.numel()
        count += actual.numel()

    if not count:
        raise ValueError("loader must yield at least one target")
    return squared_error / count, predictions, targets


def train_one_epoch(model, loader, optimizer):
    """Update model weights for one pass and return mean training MSE.

    Supply (batch, time, features) windows and (batch, outputs) targets.
    Move the model to the desired device before constructing the optimizer.
    """
    if optimizer is None:
        raise ValueError("training requires an optimizer")
    loss, _, _ = _run_epoch(model, loader, optimizer)
    return loss


@torch.no_grad()
def validate(model, loader):
    """Return MSE, predictions and targets without updating weights.

    Both CPU tensors have shape (samples, outputs) in loader order.
    Use shuffle=False and drop_last=False for timestamp alignment.
    """
    loss, predictions, targets = _run_epoch(model, loader)
    return loss, torch.cat(predictions), torch.cat(targets)
