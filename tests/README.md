# Unit Tests

Use pytest to check the behavior of reusable modules in `src/`. `test_preprocessing.py` uses synthetic data to verify window values and target alignment, chronological split boundaries, and normalization and inverse transforms. Holdout cases with shifted values verify that normalization uses training statistics exclusively. The suite also checks output shapes, constant features, and invalid inputs.

`test_data_loader.py` uses a synthetic ZIP and mocked downloads to check locale-specific parsing, client order, grid integrity, cache reuse, corruption recovery, and failed checksums. The tests run offline.

Run the suite from the repository root using the project virtual environment.

```sh
.venv/bin/python -m pytest
```
