# Unit Tests

Use pytest to check the behavior of reusable modules in `src/`. `test_preprocessing.py` uses synthetic data to verify window values and target alignment, chronological split boundaries, and normalization and inverse transforms. Holdout cases with shifted values verify that normalization uses training statistics exclusively. The suite also checks output shapes, constant features, and invalid inputs.

`test_data_loader.py` uses a synthetic ZIP and mocked downloads to check locale-specific parsing, client order, grid integrity, cache reuse, corruption recovery, and failed checksums. The tests run offline.

`test_baselines.py` checks next-step alignment, daily and custom lags, trailing averages, feature axes and invalid histories. `test_evaluation.py` checks hand-calculated errors, unsigned inputs, perfect predictions and rejection of mismatched shapes and nonfinite values. Alignment cases cover unequal histories, repeated lengths, invalid timestamps and partitions with at most one eligible target.

`test_dataset.py` compares lazy windows with `create_sequences` and checks storage sharing, boundaries and validation alignment across 4-, 96- and 672-slot histories and all three conventional baselines. `test_rnn.py` verifies the regression head, batch independence and tensor shapes. `test_lstm.py` checks architecture, parameter counts, output dimensions for all three histories, independent windows, stacked hidden states, gradient flow and checkpoint recovery. `test_training.py` checks CPU updates, validation without gradients, partial batches, invalid losses, epoch history, checkpoint restoration, tied validation losses and optional gradient clipping. It also verifies early stopping, cumulative improvements, automatic restoration, plateau and cosine scheduler timing, per-group learning rates and invalid options. These tests require PyTorch and use synthetic inputs.

`test_experiment.py` checks unique run directories, collision handling, export integrity, validation timestamp order, split metadata, checkpoint selection and behavior outside Git. The preprocessing tests verify exported normalization parameters. Tests use temporary directories and synthetic data.

Run the suite from the repository root using the project virtual environment.

```sh
.venv/bin/python -m pytest
```

## Run individual tests

From the repository root, choose one command to run all tests in a single file.

```sh
.venv/bin/python -m pytest tests/test_data_loader.py
.venv/bin/python -m pytest tests/test_preprocessing.py
.venv/bin/python -m pytest tests/test_baselines.py
.venv/bin/python -m pytest tests/test_evaluation.py
.venv/bin/python -m pytest tests/test_experiment.py
.venv/bin/python -m pytest tests/test_dataset.py
.venv/bin/python -m pytest tests/test_rnn.py
.venv/bin/python -m pytest tests/test_lstm.py
.venv/bin/python -m pytest tests/test_training.py
```

To run one test function, append `::` and its name to the file path.

```sh
.venv/bin/python -m pytest tests/test_preprocessing.py::test_univariate_windows_and_targets
```

For a parameterized function, this runs every case. To select one case, first list the test IDs without running the tests.

```sh
.venv/bin/python -m pytest --collect-only -q tests/test_baselines.py
```

Copy the full ID, including the bracketed case, and quote it so the shell passes it unchanged.

```sh
.venv/bin/python -m pytest 'tests/test_baselines.py::test_invalid_history_length[0-moving_average]'
```
