"""Check the final state regression head and independent window processing."""

import pytest
import torch

from src.rnn import VanillaRNN


def test_final_hidden_state_and_batch_independence():
    model = VanillaRNN(input_size=2, hidden_size=5, num_layers=2,
                       output_size=3, nonlinearity="relu")
    windows = torch.randn(4, 6, 2)
    assert isinstance(model.rnn, torch.nn.RNN)
    assert isinstance(model.linear, torch.nn.Linear)
    output, _ = model.rnn(windows)
    forecast = model(windows)
    assert forecast.shape == (4, 3)
    torch.testing.assert_close(forecast, model.linear(output[:, -1]))
    torch.testing.assert_close(forecast[:1], model(windows[:1]))


def test_single_forecast_preserves_dimensions():
    assert VanillaRNN()(torch.ones(1, 96, 1)).shape == (1, 1)


@pytest.mark.parametrize("shape", [(3, 1), (1, 0, 1)])
def test_invalid_windows(shape):
    with pytest.raises(ValueError):
        VanillaRNN()(torch.ones(shape))
