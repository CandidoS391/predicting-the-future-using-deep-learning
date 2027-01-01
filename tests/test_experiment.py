"""Check local forecasting records with small synthetic training runs."""

import csv
import json
from uuid import UUID

import numpy as np
import pandas as pd
import pytest
import torch

from src import experiment
from src.experiment import ExperimentLogger, electricity_metadata
from src.preprocessing import TimeSeriesNormalizer
from src.training import fit, load_best_checkpoint


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Simulate a runtime with no Git checkout."""
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    return dict(
        output_dir=tmp_path / "custom" / "records",
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.25),
        config={"seed": np.int64(42), "epochs": 3, "model": {"input_size": 1}},
        dataset={"name": "synthetic"},
        validation_index=pd.date_range("2014-01-01", periods=2, freq="15min"),
    )


def test_experiment_round_trip(settings):
    """Check an earlier best checkpoint, ordered predictions and raw kW metrics."""
    logger = ExperimentLogger(**settings)
    model, optimizer = settings["model"], settings["optimizer"]
    x = torch.ones(2, 1)
    history = fit(model, [(x, 2 * x)], [(x, x)], optimizer, epochs=3,
                  checkpoint_path=logger.checkpoint_path)
    selected = load_best_checkpoint(model, logger.checkpoint_path)
    assert selected["epoch"] == 1
    actual = pd.Series([3., 5.], index=settings["validation_index"])
    prediction = pd.Series(model(x).detach().numpy()[:, 0], index=actual.index)
    summary = logger.finish(history, actual, prediction, training_seconds=1.25)
    directory = logger.directory
    assert {p.name for p in directory.iterdir()} == {
        "config.json", "history.csv", "summary.json", "predictions.csv", "best.pt"
    }
    config = json.loads((directory / "config.json").read_text())
    assert config["run_id"] == summary["run_id"] == directory.name
    assert config["provenance"]["git"] == {"commit": None, "working_tree": "unknown"}
    assert config["provenance"]["dependencies"]["torch"]
    assert config["environment"]["python"]
    assert config["hyperparameters"]["seed"] == 42
    assert config["optimizer"]["param_groups"][0]["lr"] == 0.25
    assert config["trainable_parameters"] == 1
    assert config["validation_targets"]["start"] == actual.index[0].isoformat()
    assert json.loads((directory / "summary.json").read_text()) == summary
    assert summary["training_seconds"] == 1.25
    assert summary["completed_epochs"] == 3
    assert summary["selected_epoch"] == 1
    assert summary["metrics"] == pytest.approx(
        {"mae_kw": 3, "mse_kw2": 10, "rmse_kw": np.sqrt(10)}
    )
    pd.testing.assert_frame_equal(pd.read_csv(directory / "history.csv"),
                                  pd.DataFrame(history))
    saved = pd.read_csv(directory / "predictions.csv", parse_dates=["timestamp"])
    assert pd.DatetimeIndex(saved.timestamp).equals(actual.index)
    np.testing.assert_array_equal(saved.actual_kw, actual)
    np.testing.assert_array_equal(saved.predicted_kw, prediction)
    before = {p: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(FileExistsError):
        logger.finish(history, actual, actual, training_seconds=0)
    assert all(p.read_bytes() == content for p, content in before.items())


def test_repeated_configuration_is_isolated(settings):
    first = ExperimentLogger(**settings)
    second = ExperimentLogger(**settings)
    assert first.directory.parent == second.directory.parent == settings["output_dir"]
    assert first.run_id != second.run_id
    assert first.checkpoint_path != second.checkpoint_path
    settings["config"]["model"]["input_size"] = 9
    assert json.loads((first.directory / "config.json").read_text())[
        "hyperparameters"
    ]["model"]["input_size"] == 1


def test_directory_collision_preserves_existing_files(settings, monkeypatch):
    class FixedDateTime:
        @staticmethod
        def now(zone):
            return pd.Timestamp("2026-01-01", tz=zone)

    monkeypatch.setattr(experiment, "datetime", FixedDateTime)
    monkeypatch.setattr(experiment, "uuid4", lambda: UUID(int=0))
    logger = ExperimentLogger(**settings)
    logger.checkpoint_path.write_bytes(b"previous run")
    with pytest.raises(FileExistsError):
        ExperimentLogger(**settings)
    assert logger.checkpoint_path.read_bytes() == b"previous run"


def test_reject_invalid_records(settings):
    logger = ExperimentLogger(**settings)
    actual = pd.Series([1, 2], index=settings["validation_index"])
    with pytest.raises(ValueError, match="timestamps"):
        logger.finish([], actual, actual.iloc[::-1], training_seconds=0)
    with pytest.raises(ValueError, match="training_seconds"):
        logger.finish([], actual, actual, training_seconds=np.nan)
    with pytest.raises(ValueError, match="history"):
        logger.finish([], actual, actual, training_seconds=0)
    history = [dict(epoch=1, train_loss=1., val_loss=1., learning_rate=0.25)]
    with pytest.raises(FileNotFoundError):
        logger.finish(history, actual, actual, training_seconds=0)
    torch.save({"epoch": 2, "val_loss": 1., "model_state_dict": {}},
               logger.checkpoint_path)
    with pytest.raises(ValueError, match="checkpoint"):
        logger.finish(history, actual, actual, training_seconds=0)
    assert not (logger.directory / "summary.json").exists()


def test_training_only_metadata_and_split_boundaries():
    index = pd.date_range("2014-01-01", periods=10, freq="15min")
    normalizer = TimeSeriesNormalizer([1, 3, 1, 3])
    metadata = electricity_metadata("MT_331", index, 4, 3, normalizer)
    assert metadata["normalization"] == {
        "method": "standard", "fitted_on": "train", "mean": [2.], "scale": [1.]
    }
    for name, part in zip(("train", "validation", "test"),
                          (index[:4], index[4:7], index[7:]), strict=True):
        assert metadata["splits"][name] == {
            "start": part[0].isoformat(), "end": part[-1].isoformat(),
            "count": len(part),
        }
    with pytest.raises(ValueError):
        electricity_metadata("MT_331", index, 4, 6, normalizer)


def test_float32_predictions_reproduce_metrics(settings):
    logger = ExperimentLogger(**settings)
    x = torch.ones(2, 1)
    history = fit(settings["model"], [(x, x)], [(x, x)], settings["optimizer"],
                  epochs=1, checkpoint_path=logger.checkpoint_path)
    actual = pd.Series([201., 250.], index=settings["validation_index"])
    forecast = pd.Series([219.73903, 223.29572], index=actual.index, dtype="float32")
    summary = logger.finish(history, actual, forecast, training_seconds=0)
    with (logger.directory / "predictions.csv").open(newline="") as stream:
        saved = np.array([float(row["predicted_kw"]) for row in csv.DictReader(stream)])
    np.testing.assert_array_equal(saved, forecast)
    assert ((actual - saved) ** 2).mean() == summary["metrics"]["mse_kw2"]
