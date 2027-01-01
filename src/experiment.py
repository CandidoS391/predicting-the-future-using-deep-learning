"""One local experiment record per recurrent forecasting fit."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from .data_loader import SHA256, URL
from .evaluation import mae, mse, rmse


ROOT = Path(__file__).resolve().parents[1]


def _provenance():
    """Record Git state when available, including a Kaggle fallback."""
    git = {"commit": None, "working_tree": "unknown"}
    if (ROOT / ".git").exists():
        def query(*args):
            return subprocess.run(
                ["git", "--no-optional-locks", *args], cwd=ROOT, check=True,
                text=True, capture_output=True, timeout=5,
            ).stdout.strip()

        try:
            git["commit"] = query("rev-parse", "--verify", "HEAD")
            git["working_tree"] = "dirty" if query("status", "--porcelain") else "clean"
        except (OSError, subprocess.SubprocessError):
            pass

    packages = {}
    for package in ("numpy", "pandas", "torch", "scikit-learn", "matplotlib",
                    "ipykernel", "nbclient", "pytest"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"git": git, "dependencies": packages}


def _bounds(index):
    """Describe a nonempty ordered interval using inclusive end labels."""
    if (not isinstance(index, pd.DatetimeIndex) or index.empty or index.hasnans
            or not index.is_monotonic_increasing or not index.is_unique):
        raise ValueError("expected nonempty strictly increasing timestamps")
    return {"start": index[0].isoformat(), "end": index[-1].isoformat(),
            "count": len(index)}


def electricity_metadata(client, timestamps, train_size, validation_size, normalizer):
    """Describe UCI 321 using partition row counts and training scaler parameters.

    Only timestamp labels are needed for the held-out partition.
    """
    _bounds(timestamps)
    stop = train_size + validation_size
    if not 0 < train_size < stop < len(timestamps):
        raise ValueError("expected three nonempty chronological partitions")
    return {
        "name": "ElectricityLoadDiagrams20112014", "uci_id": 321,
        "url": URL, "sha256": SHA256, "client": client,
        "units": "kW", "interval_minutes": 15, "horizon_steps": 1,
        "split": "chronological",
        "splits": {
            "train": _bounds(timestamps[:train_size]),
            "validation": _bounds(timestamps[train_size:stop]),
            "test": _bounds(timestamps[stop:]),
        },
        "normalization": {"fitted_on": "train", **normalizer.parameters()},
    }


def _json_value(value):
    """Convert common experiment settings without stringifying arbitrary objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"unsupported experiment value: {type(value).__name__}")


def _encode(record):
    """Validate and encode before creating an output file."""
    return json.dumps(record, default=_json_value, allow_nan=False, indent=2) + "\n"


def _write_new(path, text):
    """Fail if the requested artifact already exists."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(text)


class ExperimentLogger:
    """Snapshot one fit and export its aligned one-step validation results.

    Supply the model, initialized optimizer, training config, dataset metadata
    and exact validation DatetimeIndex before training. Give checkpoint_path
    to fit and call finish after scoring the selected model in original units.
    """

    def __init__(self, output_dir=ROOT / "runs", *, model, optimizer, config,
                 dataset, validation_index, scheduler=None):
        started = datetime.now(timezone.utc)
        self.run_id = f"forecast-run-{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
        self.directory = Path(output_dir).expanduser() / self.run_id
        self.checkpoint_path = self.directory / "best.pt"
        self.architecture = type(model).__name__
        targets = _bounds(validation_index)
        self.validation_index = validation_index.copy(deep=True)
        device = next(model.parameters()).device
        groups = [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ]
        record = {
            "run_id": self.run_id, "started_at": started.isoformat(),
            "architecture": self.architecture, "model_structure": repr(model),
            "trainable_parameters": sum(p.numel() for p in model.parameters()
                                        if p.requires_grad),
            "hyperparameters": config,
            "optimizer": {"name": type(optimizer).__name__, "param_groups": groups},
            "scheduler": type(scheduler).__name__ if scheduler is not None else None,
            "dataset": dataset,
            "validation_targets": targets,
            "environment": {
                "python": platform.python_version(), "pytorch": torch.__version__,
                "platform": platform.platform(), "device": str(device),
                "cuda": torch.version.cuda, "threads": torch.get_num_threads(),
            },
            "provenance": _provenance(),
        }
        encoded = _encode(record)
        self.directory.mkdir(parents=True, exist_ok=False)
        _write_new(self.directory / "config.json", encoded)

    def finish(self, history, actual, predictions, *, training_seconds):
        """Write fit history and aligned kW Series once, publishing summary last."""
        summary_path = self.directory / "summary.json"
        if summary_path.exists():
            raise FileExistsError(summary_path)
        if not isfinite(training_seconds) or training_seconds < 0:
            raise ValueError("training_seconds must be finite and nonnegative")
        for series in (actual, predictions):
            if (not isinstance(series, pd.Series)
                    or not series.index.equals(self.validation_index)):
                raise ValueError("expected Series on the exact validation timestamps")
        epochs = pd.DataFrame(history)
        columns = ["epoch", "train_loss", "val_loss", "learning_rate"]
        if (epochs.empty or not set(columns).issubset(epochs)
                or epochs.epoch.tolist() != list(range(1, len(epochs) + 1))
                or not np.isfinite(epochs[columns].to_numpy()).all()):
            raise ValueError("expected finite, consecutive epoch history from fit")
        best = min(history, key=lambda row: row["val_loss"])
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["epoch"] != best["epoch"]
                or checkpoint["val_loss"] != best["val_loss"]
                or "model_state_dict" not in checkpoint):
            raise ValueError("checkpoint does not match the best validation epoch")

        metrics = {
            "mae_kw": mae(actual, predictions), "mse_kw2": mse(actual, predictions),
            "rmse_kw": rmse(actual, predictions),
        }
        summary = {
            "run_id": self.run_id, "architecture": self.architecture,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "training_seconds": training_seconds, "completed_epochs": len(history),
            "selected_epoch": best["epoch"], "validation_loss": best["val_loss"],
            "best_checkpoint": self.checkpoint_path.name, "evaluation_split": "validation",
            "validation_targets": _bounds(self.validation_index), "metrics": metrics,
        }
        encoded = _encode(summary)
        # Match the float64 metric arithmetic when formatting float32 outputs.
        forecasts = pd.DataFrame({
            "timestamp": self.validation_index,
            "actual_kw": actual.to_numpy(dtype=np.float64),
            "predicted_kw": predictions.to_numpy(dtype=np.float64),
        })
        _write_new(self.directory / "history.csv", epochs.to_csv(index=False))
        _write_new(self.directory / "predictions.csv", forecasts.to_csv(index=False))
        _write_new(summary_path, encoded)
        return summary
