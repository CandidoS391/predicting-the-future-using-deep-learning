# Python Modules

This package holds reusable Python code for time-series forecasting. Keep shared preprocessing and other logic here so scripts, unit tests, and future notebooks can use the same functions.

- `__init__.py` marks `src` as a Python package.
- `preprocessing.py` provides `create_sequences(data, sequence_length)` for stride-one, single-step forecasting. Each window uses the immediately following observation as its target.

For `N` observations and window length `L`, the function produces `N - L` samples and requires `1 <= L < N`. A one-dimensional series returns windows of shape `(N - L, L)` and targets of shape `(N - L,)`. Input shaped `(N, F)` preserves the feature axis, yielding windows of shape `(N - L, L, F)` and targets of shape `(N - L, F)`. For RNN or LSTM inputs that require a feature axis, pass univariate data as `(N, 1)`.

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
