# Predicting the Future Using Deep Learning

## Overview

This project explores the application of deep learning to time-series forecasting and sequential data modeling. The primary focus is on recurrent neural networks (RNNs) and long short-term memory networks (LSTMs), investigating their ability to learn temporal dependencies and predict future observations from historical data.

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

## Project Status

This project is currently in its initial development phase. Additional documentation, implementations, datasets, and experimental results will be introduced as the project progresses.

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
│   └── README.md
├── report/
│   └── README.md
├── src/
│   ├── README.md
│   ├── __init__.py
│   └── preprocessing.py
└── tests/
    ├── README.md
    └── test_preprocessing.py
```

- `.devcontainer/` configures the Python environment and VS Code extensions for Codespaces.
- `src/` holds reusable Python modules, including sliding-window preprocessing. [Module documentation](src/README.md)
- `tests/` holds pytest unit tests for sliding-window preprocessing. [Testing instructions](tests/README.md)
- `notebooks/` is reserved for exploratory work and experiments. [Notebook plans](notebooks/README.md)

## Development Workflow

Develop reusable Python modules in GitHub Codespaces, verify them with pytest, and track changes in GitHub. The preprocessing tests use synthetic data. Kaggle Notebooks are planned for experiments that reuse versioned Python modules.

# Authorship
This project is created by Candido Seneriches IV with the help of Codex
- [LinkedIn](https://www.linkedin.com/feed/)
