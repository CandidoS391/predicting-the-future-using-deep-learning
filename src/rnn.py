"""Vanilla recurrent regression for one-step forecasting."""

from torch import nn


class VanillaRNN(nn.Module):
    """Predict output_size values from the last hidden state of each window.

    input_size counts features per time step. hidden_size sets the state
    width and num_layers controls the number of stacked recurrent layers.
    nonlinearity is 'tanh' or 'relu'. Each window starts with zero state.
    """

    def __init__(self, input_size=1, hidden_size=32, num_layers=1,
                 output_size=1, nonlinearity="tanh"):
        super().__init__()
        if input_size < 1 or output_size < 1:
            raise ValueError("input_size and output_size must be positive")
        self.rnn = nn.RNN(
            input_size, hidden_size, num_layers=num_layers,
            nonlinearity=nonlinearity, batch_first=True,
        )
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, windows):
        """Map (batch, time, input_size) to (batch, output_size)."""
        if windows.ndim != 3 or windows.shape[1] == 0:
            raise ValueError("expected batched windows with a nonempty time axis")
        _, hidden = self.rnn(windows)
        return self.linear(hidden[-1])
