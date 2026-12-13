# Notebooks

The [electricity demand notebook](01_exploratory_data_analysis.ipynb) explores Artur Trindade's [UCI dataset 321](https://doi.org/10.24432/C58C86) (2015, CC BY 4.0). It checks the full grid for data-quality issues, then uses the training split for activity screening, temporal profiles, lag correlations, frequency analysis and cross-client comparisons.

In Codespaces, select the repository's `.venv` kernel and run all cells in order. The first run downloads the raw ZIP (about 249 MiB) into Git-ignored `data/`. Later runs verify the cached ZIP and parse it in chunks. To execute and save outputs from the repository root, run

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path("notebooks/01_exploratory_data_analysis.ipynb")
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=300).execute()
nbformat.write(notebook, path)
PY
```

Candidate targets and history lengths are provisional. Model training and evaluation in Kaggle Notebooks remain planned.
