# Predicting the Future Using Deep Learning

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

## Overview

This project explores the application of deep learning to time-series forecasting and sequential data modeling. The primary focus is on recurrent neural networks (RNNs) and long short-term memory networks (LSTMs), investigating their ability to learn temporal dependencies and predict future observations from historical data; in this case using the UCI 2011-2014 Electricity Load Diagrams dataset, we attempt to forecast future electricity consumption with observations made in the dataset, as well as through recurrent neural network (RNN) and long short-term memory netowrk (LSTM) architecture.

The repository serves as a personal experimentation environment for developing a deeper understanding of recurrent architectures, their mathematical foundations, and their practical applications.

## Objectives

- Explore the mathematical foundations of recurrent neural networks.
- Implement and experiment with RNN and LSTM architectures.
- Investigate methods for preprocessing and representing sequential data.
- Evaluate deep learning models for time-series forecasting.
- Investigate the limitations of recurrent architectures in learning temporal dependencies.
- Compare different forecasting methodologies and model configurations.

## Development Environment

- Python
- GitHub Codespaces
- Kaggle Notebooks
- Visual Studio Code

The repository's dev container configures Python 3.14, a `.venv` environment, and VS Code extensions for development in GitHub Codespaces. Kaggle Notebooks are planned for future experiments.

For an existing Codespace, install the project requirements from the repository root with `.venv/bin/python -m pip install -r requirements.txt`. This selects the CPU build of PyTorch. For Kaggle, use the [notebook instructions](notebooks/README.md) to retain its accelerator support.

## Project Status

This project is currently in its initial development phase. Additional documentation, implementations, datasets, and experimental results will be introduced as the project progresses.

The [vanilla RNN notebook](notebooks/03_rnn_forecasting.ipynb) runs a small training and validation check on MT_331 with 4, 96 and 672 quarter-hour observations per window. It recomputes all three conventional baselines on the same validation timestamps as the RNNs. It plots training and validation losses and reloads the epoch with the lowest validation MSE. Full training and RNN test evaluation remain pending.

The [LSTM comparison](notebooks/04_lstm_forecasting.ipynb) runs both recurrent architectures from scratch with the same histories, training settings and validation timestamps. It reports parameter counts and compares the restored models against the conventional baselines. Smoke runs check execution and alignment. Full training and LSTM test evaluation remain pending.

Both recurrent notebooks report completed and selected epochs and plot the learning rate alongside the loss history. [Early stopping and learning rate schedules](notebooks/README.md#shared-recurrent-experiment-settings) are opt-in. The default runs keep the fixed epoch budget and constant learning rate.

Each recurrent fit creates a [local experiment record](notebooks/README.md#experiment-outputs) in a unique Git-ignored directory. It includes the initial settings, per-epoch losses and rates, selected weights, timestamped validation predictions and metrics.

## Repository Structure

```text
.
├── .devcontainer/
│   └── devcontainer.json
├── .gitignore
├── AGENTS.md
├── README.md
├── requirements.txt
├── notebooks/
│   ├── .gitkeep
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_baseline_forecasting.ipynb
│   ├── 03_rnn_forecasting.ipynb
│   ├── 04_lstm_forecasting.ipynb
│   └── README.md
├── report/
│   └── README.md
├── src/
│   ├── README.md
│   ├── __init__.py
│   ├── baselines.py
│   ├── data_loader.py
│   ├── dataset.py
│   ├── evaluation.py
│   ├── experiment.py
│   ├── lstm.py
│   ├── preprocessing.py
│   ├── rnn.py
│   └── training.py
└── tests/
    ├── README.md
    ├── test_baselines.py
    ├── test_data_loader.py
    ├── test_dataset.py
    ├── test_evaluation.py
    ├── test_experiment.py
    ├── test_lstm.py
    ├── test_preprocessing.py
    ├── test_rnn.py
    └── test_training.py
```

- `.devcontainer/` configures the Python environment and VS Code extensions for Codespaces.
- `src/` contains the UCI electricity loader, preprocessing utilities, forecasting baselines, error metrics and a shared PyTorch pipeline for vanilla RNNs and LSTMs. [Module documentation](src/README.md)
- `tests/` covers retrieval, parsing, caching, preprocessing, forecasts, error metrics and training and validation for both recurrent architectures. [Testing instructions](tests/README.md)
- `notebooks/` contains an initial analysis of UCI electricity demand, candidate targets and input sequence lengths. It also includes a [one-step baseline comparison for MT_331](notebooks/02_baseline_forecasting.ipynb). [Notebook instructions](notebooks/README.md)

## Development Workflow

Develop reusable Python modules in GitHub Codespaces, verify them with pytest, and track changes in GitHub. The preprocessing tests use synthetic data. Kaggle Notebooks are planned for experiments that reuse versioned Python modules.

# Authorship
This project is created by Candido Seneriches IV with the help of Codex
- [LinkedIn](https://www.linkedin.com/feed/)

### License

This project's source code is licensed under the MIT License.
See [LICENSE](LICENSE) for details.

Third-party datasets and dependencies remain subject to their
respective licensing terms.

## References

### Datasets

- Trindade, A. (2015). [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86) [Dataset]. UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
