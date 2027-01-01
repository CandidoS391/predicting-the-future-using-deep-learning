# Python Modules

This package holds reusable Python code for time-series forecasting. Keep shared preprocessing and other logic here so scripts, unit tests, and future notebooks can use the same functions.

- `__init__.py` marks `src` as a Python package.
- `preprocessing.py` provides `create_sequences(data, sequence_length)` for stride-one, single-step forecasting. Each window uses the immediately following observation as its target.

For `N` observations and window length `L`, the function produces `N - L` samples and requires `1 <= L < N`. A one-dimensional series returns windows of shape `(N - L, L)` and targets of shape `(N - L,)`. Input shaped `(N, F)` preserves the feature axis, yielding windows of shape `(N - L, L, F)` and targets of shape `(N - L, F)`. For RNN or LSTM inputs that require a feature axis, pass univariate data as `(N, 1)`.

## Load electricity demand

`from src.data_loader import load_electricity` exposes the loader for [UCI dataset 321](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014). Call `load_electricity()` to cache the official ZIP in Git-ignored `data/electricity.zip`. UCI provides an archive without a tabular API URL. The loader checks its SHA-256 digest and streams the text member through Pandas in 4,096-row chunks. A changed upstream release requires reviewing the digest and schema.

The resulting DataFrame contains 140,256 quarter-hour rows and 370 client columns of float32 kW readings (about 198 MiB of values). Its index preserves Portuguese local interval-end labels. The loader preserves zeros, including possible inactivity periods. See the [EDA notebook](../notebooks/01_exploratory_data_analysis.ipynb) for clock-change handling and training-only analysis.

## Run a preprocessing example

From the repository root, use the project virtual environment to import the module and call the function.

```sh
.venv/bin/python - <<'PY'
from src.preprocessing import create_sequences

windows, targets = create_sequences([10, 20, 30, 40], sequence_length=2)
print(windows.tolist())  # [[10, 20], [20, 30]]
print(targets.tolist())  # [30, 40]
PY
```

## Split and normalize before windowing

`chronological_split` takes observations in time order and returns contiguous training, validation, and test partitions. The default proportions are 70%, 15%, and 15%. Each must be positive, and they must sum to 1. Training and validation counts are rounded down, and the test set gets the remaining observations. Every partition must contain at least one observation.

Fit `TimeSeriesNormalizer` on the training partition only. Reuse it for validation and test data with the same features in the same order.

- `method="minmax"` applies `(x - min) / (max - min)` per feature using the training range. Future values can fall outside `[0, 1]`.
- `method="standard"` applies `(x - mean) / std` per feature using the training mean and population standard deviation.
- Both methods use a divisor of 1 for constant training features. Training values for those features map to zero, and future values remain reversible. Both preserve the input shape and return floating-point arrays.

Run this example from the repository root.

```sh
.venv/bin/python - <<'PY'
from src.preprocessing import (
    TimeSeriesNormalizer,
    chronological_split,
    create_sequences,
)

data = [[value] for value in range(12)]
train, validation, test = chronological_split(data, 0.5, 0.25, 0.25)
normalizer = TimeSeriesNormalizer(train, method="minmax")
train_scaled, validation_scaled, test_scaled = (
    normalizer.transform(partition) for partition in (train, validation, test)
)

X_train, y_train = create_sequences(train_scaled, sequence_length=2)
X_validation, y_validation = create_sequences(validation_scaled, sequence_length=2)
X_test, y_test = create_sequences(test_scaled, sequence_length=2)
print(normalizer.inverse_transform(y_test).tolist())  # [[11.0]]
PY
```

Creating windows separately keeps each window and its target inside one partition. Choose a window length shorter than every partition you plan to window.

## Forecast and evaluate one step ahead

Pass the windows from `create_sequences` to `src.baselines`. Each function returns an array matching the target shape, either `(N,)` or `(N, F)` for N forecasts and F features.

- `persistence(windows)` repeats the latest observation.
- `moving_average(windows, window_size)` averages the specified number of trailing observations per feature.
- `seasonal_persistence(windows, lag=96)` repeats the observation one day earlier on the quarter-hour grid. Both lag and averaging width must fit the history.

Use `mae`, `mse` and `rmse` from `src.evaluation` on finite arrays with identical shapes. They compare by position and average across samples and features. Check timestamp alignment first and reverse any scaling before scoring. For power readings, MAE and RMSE are in kW and MSE is in kW².

## Align one-step forecasts with different history lengths

Call `aligned_window_indices(validation_index, history_lengths)` from `src.evaluation` with strictly increasing labels from one partition on the original regular grid. Include all required histories, including the 96 slots needed for daily persistence. The function returns the common target labels and a dictionary of sample ranges keyed by history length.

For N observations, maximum history H and model history L, sample i predicts observation i + L. Use `rows[L]` from the returned dictionary to select samples starting at H − L and ending at N − L − 1. This gives every model the same N − H targets, including the final reading. Apply these ranges to stride-one windows from the same partition before validation, using `Subset(dataset, rows[L])` for lazy windows or `windows[rows[L]]` for NumPy arrays. The first H observations remain available as input history.

## Train and validate a vanilla RNN or LSTM

- `dataset.SlidingWindowDataset(data, sequence_length)` accepts one scaled partition of shape `(N,)` or `(N, F)`. It stores a single float32 tensor and returns views of shape `(L, F)` and `(F,)` for each of the `N - L` examples. Treat the views as read-only. Storage for the dataset scales with `N × F`. A DataLoader assembles only the current batch of windows.
- `rnn.VanillaRNN` accepts `(batch, L, input_size)`. Configure `hidden_size`, `num_layers` and `nonlinearity` for the recurrent layers. Each window starts with zero hidden state. A linear layer maps the last layer's final state to `(batch, output_size)`. Set both feature counts to F when predicting every input feature.
- `lstm.LSTM(input_size=1, hidden_size=32, num_layers=1, output_size=1)` accepts the same batch-first windows. Each window starts with zero hidden and cell states. The linear head maps the top layer's final hidden state to `(batch, output_size)`. Both architectures work with the same data loaders, optimizer and training functions.
- `training.train_one_epoch(model, loader, optimizer, max_grad_norm=None)` returns the mean squared error across all target elements, including the last partial batch. Move the model to the desired device before constructing the optimizer.
- `training.validate(model, loader)` switches to evaluation mode and disables gradients. It returns MSE and two CPU tensors containing predictions and targets in loader order. Keep validation ordered with `shuffle=False` and `drop_last=False`.

Pass a positive finite `max_grad_norm` to clip the global L2 gradient norm between backpropagation and each optimizer step. The default leaves gradients unchanged.

For multiple epochs, supply re-iterable loaders and a dedicated path per experiment.

```python
from src.training import fit, load_best_checkpoint, validate

path = "checkpoints/rnn_example.pt"
history = fit(model, train_loader, val_loader, optimizer, epochs=3,
              checkpoint_path=path, max_grad_norm=1.0)
selected = load_best_checkpoint(model, path)
loss, predictions, targets = validate(model, val_loader)
```

Each history row records `epoch` (starting at 1), `train_loss`, `val_loss` and `learning_rate`. This is the first optimizer group's rate at the start of the epoch. For multiple groups, `learning_rates` also contains all rates in group order. Training MSE reflects updates throughout the epoch. Validation MSE uses the weights at epoch end. A strictly lower validation loss replaces the checkpoint, retaining the earliest tie. Each new run starts its own comparison and overwrites the specified file on the first epoch. The checkpoint contains model weights and the selected history row. It omits optimizer state. Load it into a matching model for evaluation. The helper returns the selected row.

### Optional training controls

By default `fit` runs the entire epoch budget at the optimizer's set rate and leaves the final weights in memory. The existing manual checkpoint load above still works.

- `patience=None` disables early stopping. A positive integer stops training after that many consecutive epochs without a decrease greater than `min_delta` (default 0) in standardized validation MSE. The first epoch sets the reference. Smaller decreases accumulate against this reference until the threshold is exceeded. Checkpoint selection always uses the actual minimum.
- `scheduler=None` disables scheduling. Pass a fresh PyTorch scheduler bound to the training optimizer for each run. After validation, `ReduceLROnPlateau` receives validation MSE in minimum mode and `CosineAnnealingLR` advances one step. Changes apply to the next epoch. Plateau patience and early stopping patience are independent.
- `restore_best=True` reloads the selected weights into the model in evaluation mode after either early stopping or normal completion. The optimizer and scheduler remain at their final states. Use `len(history)` for completed epochs and `min(history, key=lambda row: row["val_loss"])["epoch"]` for the selected epoch.

For example, to enable a plateau schedule with enough patience to observe a reduced rate, use a fresh model and optimizer.

```python
from torch.optim.lr_scheduler import ReduceLROnPlateau

scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
history = fit(
    model, train_loader, val_loader, optimizer, epochs=10,
    checkpoint_path="checkpoints/plateau_example.pt", max_grad_norm=1.0,
    patience=4, min_delta=0.001, scheduler=scheduler, restore_best=True,
)
```

The [RNN notebook](../notebooks/03_rnn_forecasting.ipynb) fits the existing normalizer on training data, constructs separate training and validation datasets, and restores predictions to kW before scoring. The training loss is in standardized units.

The [LSTM notebook](../notebooks/04_lstm_forecasting.ipynb) uses one feature, one recurrent layer, 16 hidden units and one output for both models. PyTorch stores input and recurrent weight matrices and two bias vectors for each LSTM transformation. This gives `4 × 16 × (1 + 16 + 2) = 1,216` recurrent parameters for the LSTM and 304 for the vanilla RNN. The linear head adds 17 parameters to each. The counts are independent of sequence length.

## Record a forecasting experiment

Create one `experiment.ExperimentLogger` per fit, before the first optimizer step. Supply the actual model, optimizer, scheduler, hyperparameters and aligned validation index. `electricity_metadata(client, timestamps, train_size, validation_size, normalizer)` takes the full interval-end index, partition **row counts** and a training-fitted normalizer. Its `parameters()` method exports a copy of the fitted transform. Standard scaling uses the recorded mean and divisor. Min-max scaling uses `x * scale + offset`.

The recurrent notebooks use the following sequence with their configured inputs.

```python
from time import perf_counter
from src.experiment import ExperimentLogger
from src.training import fit, load_best_checkpoint

run = ExperimentLogger(
    output_dir, model=model, optimizer=optimizer, scheduler=scheduler,
    config=hyperparameters, dataset=dataset, validation_index=actual.index,
)
started = perf_counter()
history = fit(model, train_loader, val_loader, optimizer, scheduler=scheduler,
              checkpoint_path=run.checkpoint_path, **fit_options)
seconds = perf_counter() - started
if not fit_options.get("restore_best"):
    load_best_checkpoint(model, run.checkpoint_path)
```

After inference and inverse scaling, call `run.finish(history, actual, forecast, training_seconds=seconds)`. Supply two kW Series in the exact validation timestamp order. The logger checks that the checkpoint identifies the minimum-loss epoch, computes errors from the supplied Series and returns the summary. See the [artifact list](../notebooks/README.md#experiment-outputs).

The logger creates the directory exclusively and refuses to replace existing exports. Only pass its checkpoint path to that run's fit. Git metadata records the checked-out commit and working tree status. A dirty tree may include changes absent from that commit. Without a checkout or Git executable, the commit can be null and the status unknown. No optimizer or scheduler state is saved for resumption.

## Run unit tests

Run the preprocessing tests from the repository root.

```sh
.venv/bin/python -m pytest tests/test_preprocessing.py
```

To run the full test suite, omit the file path.

```sh
.venv/bin/python -m pytest
```

See the [testing README](../tests/README.md) for details on what the suite covers.
