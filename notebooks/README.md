# Notebooks

The [electricity demand notebook](01_exploratory_data_analysis.ipynb) explores Artur Trindade's [UCI dataset 321](https://doi.org/10.24432/C58C86) (2015, CC BY 4.0). It checks the full grid for data-quality issues, then uses the training split for activity screening, temporal profiles, lag correlations, frequency analysis and cross-client comparisons.

Candidate targets and history lengths are provisional. Model training and evaluation in Kaggle Notebooks remain planned.

The [baseline notebook](02_baseline_forecasting.ipynb) forecasts MT_331 one quarter-hour ahead. It uses the default 70/15/15 split, fits standardization on training data and builds 96-slot histories separately within validation and test. All methods score the same interval ends after the first 96 slots of each partition. Earlier observed readings become available as time advances. Validation MAE selects the moving average width from 2, 4, 8, 16 and 96 slots. The final test comparison includes errors in original units and a plot of the first 48 forecast hours.

The [vanilla RNN notebook](03_rnn_forecasting.ipynb) defaults to three smoke epochs on the first 256 training windows (batch size 32, 24 Adam updates per history). It uses one tanh layer with 16 hidden units and a linear output. The RNN notebook leaves the test partition unused.

The [LSTM comparison](04_lstm_forecasting.ipynb) trains a fresh LSTM and vanilla RNN for each selected history. It runs independently of notebook 03 and requires no existing checkpoints. The defaults run six bounded fits, each with the same 16 hidden units, optimizer settings, seed, window order and number of updates. The LSTM has 1,233 trainable parameters and the RNN has 321. The comparison controls hidden width, so the models have different capacities.

### Shared recurrent experiment settings

Set `sequence_lengths` to a subset of `(4, 96, 672)`. The longest selected history, including the daily baseline's 96 slots, determines the first validation target. The default comparison skips 672 validation readings and scores 20,366 interval ends from 2013-10-26 17:00 through 2014-05-26 20:15. Omitting 672 restores the validation period in notebook 02. Both checkpoint selection and final validation use the shared interval. Compare against the baseline rows recomputed in each notebook, which retain the two-slot moving average selected in notebook 02.

Set `preset` in the configuration cell before running the notebook. Keep `"smoke"` for Codespaces. Its validation errors check the pipeline only. The optional `"full"` preset uses all available training windows for each history for 20 epochs with batches of 128 and is intended for a future Kaggle run. Neither loader shuffles. Seed 42 initializes Python, NumPy and PyTorch. The default learning rate is 0.001 and the global gradient norm limit is 1.0. Set `max_grad_norm = None` to disable clipping.

Both curves show standardized MSE. The notebook reloads the lowest-validation-loss weights, verifies the loss and target alignment, then reports validation MAE and RMSE in kW and MSE in kW². Notebook 03 uses `checkpoints/MT_331_rnn_<preset>_<seed>_L<length>_H<longest>.pt`. Notebook 04 stores each model separately in `checkpoints/lstm_comparison/MT_331_<model>_<preset>_<seed>_L<length>_H<longest>.pt`. Both paths are under the repository root or Kaggle's writable working directory. Repeating the same configuration replaces that file. Keep checkpoints local and exclude them from published outputs.

## Run in GitHub Codespaces

Install requirements with `.venv/bin/python -m pip install -r requirements.txt` from the repository root. Open the chosen notebook in VS Code, select the repository's `.venv` kernel and choose **Run All**. The first run downloads the raw ZIP (about 249 MiB) into Git-ignored `data/`. Later runs verify the cached ZIP and parse it in chunks.

To execute the baseline notebook and save its outputs from the repository root, run the following command. Substitute `04_lstm_forecasting.ipynb` for the LSTM comparison, `03_rnn_forecasting.ipynb` for the RNN smoke test or `01_exploratory_data_analysis.ipynb` for the EDA run.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path("notebooks/02_baseline_forecasting.ipynb")
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=300).execute()
nbformat.write(notebook, path)
PY
```

## Run the recurrent smoke tests in Kaggle Notebooks

1. Import `03_rnn_forecasting.ipynb` or `04_lstm_forecasting.ipynb` and attach a single project copy as a private input. Preserve the `src/` directory with its Python files, including `__init__.py`, from the same revision. Exclude the virtual environment and data cache.
2. Use the Kaggle environment's PyTorch installation. The repository requirements pin a CPU wheel for Codespaces. The notebook selects CUDA when available and otherwise runs on CPU.
3. Enable Internet for the checksum-verified UCI download and run all cells. The notebook discovers the package under `/kaggle/input` and caches the ZIP under `/kaggle/working/data`. Exclude the archive and weights from any published outputs.
4. Check the training count and validation timestamps above. Device and package differences can affect numeric results. Only the Codespaces CPU run has been verified end to end.

## Run the EDA in Kaggle Notebooks

1. Download [the EDA notebook](01_exploratory_data_analysis.ipynb) from GitHub using **Download raw file**.
2. Create a [Kaggle Notebook](https://www.kaggle.com/code), choose **File → Import Notebook**, and upload the `.ipynb` file.
3. Use **Add Input** to upload `src/data_loader.py` and `src/preprocessing.py` together as a private Kaggle dataset. Keep the files together in one folder. Use the same repository revision as the notebook.
4. Enable **Internet** in the [session options](https://www.kaggle.com/docs/notebooks) for the UCI download. A CPU session is sufficient for this analysis.
5. In the Kaggle copy, replace the beginning of the first code cell through `sys.path.insert(0, str(root))` with the block below. This replaces the Codespaces check and copies the modules from the read-only input into a writable location so the loader can cache the ZIP.

   ```python
   from pathlib import Path
   import shutil
   import sys

   source = next(Path("/kaggle/input").rglob("data_loader.py")).parent
   root = Path("/kaggle/temp/electricity")
   (root / "src").mkdir(parents=True, exist_ok=True)
   (root / "src" / "__init__.py").touch()
   for name in ("data_loader.py", "preprocessing.py"):
       shutil.copyfile(source / name, root / "src" / name)
   sys.path.insert(0, str(root))
   ```

6. Keep the imports starting at `import numpy as np` and the call to `load_electricity()`. Replace the Codespaces version print with `print("Kaggle · Python", sys.version.split()[0])`.
7. Choose **Run All**. The first cell should report 140,256 rows and 370 clients. Use **Save Version** to keep the notebook and its outputs.

The raw ZIP is cached under `/kaggle/temp/electricity/data/` for the session. A fresh session downloads it again. Edits in Kaggle stay in that copy until you bring them back to the repository.
