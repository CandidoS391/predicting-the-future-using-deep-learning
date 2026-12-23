"""Long short-term memory regression for one-step forecasting."""

from torch import nn


class LSTM(nn.Module):
    """Predict the next observation from a batch of independent windows.

    input_size is the number of features per time step. hidden_size sets
    the width of the hidden and cell states in each of num_layers stacked
    layers. output_size is the number of regression targets per window.
    """

    def __init__(self, input_size=1, hidden_size=32, num_layers=1, output_size=1):
        super().__init__()
        if input_size < 1 or output_size < 1:
            raise ValueError("input_size and output_size must be positive")
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, windows):
        """Map (batch, time, input_size) to (batch, output_size).

        Both states start at zero for each window. Use the top layer's
        final hidden state as the input to the linear regression head.
        """
        if windows.ndim != 3 or windows.shape[1] == 0:
            raise ValueError("expected batched windows with a nonempty time axis")
        _, (hidden, _) = self.lstm(windows)
        return self.linear(hidden[-1])
