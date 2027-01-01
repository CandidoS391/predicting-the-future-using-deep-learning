"""Mini-batch training and ordered validation for next-step regression."""

from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import torch
from torch.nn.functional import mse_loss
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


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


def _check_training_options(optimizer, patience, min_delta, scheduler, restore_best):
    """Reject invalid settings before changing weights or writing checkpoints."""
    if patience is not None and (
        isinstance(patience, bool) or not isinstance(patience, Integral) or patience < 1
    ):
        raise ValueError("patience must be a positive integer or None")
    if (
        isinstance(min_delta, bool) or not isinstance(min_delta, Real)
        or not isfinite(min_delta) or min_delta < 0
    ):
        raise ValueError("min_delta must be finite and nonnegative")
    if not isinstance(restore_best, bool):
        raise TypeError("restore_best must be a boolean")
    if optimizer is None:
        raise ValueError("training requires an optimizer")
    if scheduler is not None:
        if not isinstance(scheduler, (ReduceLROnPlateau, CosineAnnealingLR)):
            raise TypeError("scheduler must be ReduceLROnPlateau or CosineAnnealingLR")
        if scheduler.optimizer is not optimizer:
            raise ValueError("scheduler must use the training optimizer")
        if isinstance(scheduler, ReduceLROnPlateau) and scheduler.mode != "min":
            raise ValueError("plateau scheduler must minimize validation loss")
        if isinstance(scheduler, CosineAnnealingLR) and scheduler.T_max <= 0:
            raise ValueError("T_max must be positive")


def fit(model, train_loader, val_loader, optimizer, *, epochs, checkpoint_path,
        max_grad_norm=None, patience=None, min_delta=0.0, scheduler=None,
        restore_best=False):
    """Train for up to epochs passes and checkpoint the lowest validation MSE.

    Pass re-iterable loaders and a dedicated checkpoint path for this run.
    With patience enabled, stop after that many consecutive epochs without
    a validation MSE decrease greater than min_delta since the last reset.
    The checkpoint retains the earliest minimum regardless of min_delta.

    Optionally supply a ReduceLROnPlateau or CosineAnnealingLR instance bound
    to optimizer. Step it after validation. Return one dictionary per completed
    epoch with epoch, train_loss, val_loss and the first group's learning_rate
    used during that epoch. For multiple groups, also record learning_rates.
    Set restore_best to reload the selected model weights before returning.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    _check_training_options(optimizer, patience, min_delta, scheduler, restore_best)
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    reference_loss = float("inf")
    stale_epochs = 0
    for epoch in range(1, int(epochs) + 1):
        rates = [float(group["lr"]) for group in optimizer.param_groups]
        train_loss = train_one_epoch(
            model, train_loader, optimizer, max_grad_norm=max_grad_norm
        )
        val_loss, _, _ = validate(model, val_loader)
        row = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "learning_rate": rates[0],
        }
        if len(rates) > 1:
            row["learning_rates"] = rates
        history.append(row)
        if val_loss < best_loss:
            torch.save({**row, "model_state_dict": model.state_dict()}, path)
            best_loss = val_loss

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        # Small gains count toward the next reset without hiding a new minimum.
        if patience is not None:
            if val_loss < reference_loss - min_delta:
                reference_loss = val_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

    if restore_best:
        load_best_checkpoint(model, path)
    return history


def load_best_checkpoint(model, checkpoint_path):
    """Restore weights on the model's device and return epoch and loss metadata."""
    device = next(model.parameters()).device
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.pop("model_state_dict"))
    model.eval()
    return checkpoint
