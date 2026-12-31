"""The LSTM that learns normal behaviour, one per channel."""

import copy

import numpy as np
import torch
from torch import nn

from anomaly.data import HORIZON, WINDOW

BATCH = 64
EPOCHS = 35
PATIENCE = 10
MIN_DELTA = 0.0003


class Predictor(nn.Module):
    def __init__(self, features, hidden=80, dropout=0.3):
        super().__init__()
        self.first = nn.LSTM(features, hidden, batch_first=True)
        self.second = nn.LSTM(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, HORIZON)

    def forward(self, x):
        x, _ = self.first(x)
        x, _ = self.second(self.drop(x))
        return self.out(self.drop(x[:, -1]))


def _windows(series):
    """Every (input window, next HORIZON readings) pair, as views without copying."""
    data = torch.from_numpy(np.ascontiguousarray(series, dtype=np.float32))
    all_windows = data.unfold(0, WINDOW + HORIZON, 1).transpose(1, 2)
    return all_windows[:, :WINDOW], all_windows[:, WINDOW:, 0]


def train(fit, val, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    x, y = _windows(fit)
    val_x, val_y = _windows(val)
    model = Predictor(fit.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    best, best_state, waited = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(x), generator=order).split(BATCH):
            optimiser.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(_forward(model, val_x), val_y).item()
        if val_loss < best - MIN_DELTA:
            best, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


def _forward(model, x):
    return torch.cat([model(x[i:i + 256]) for i in range(0, len(x), 256)])


def predict(model, series):
    """One-step-ahead prediction of the reading at every index from WINDOW on."""
    data = torch.from_numpy(np.ascontiguousarray(series, dtype=np.float32))
    inputs = data[:-1].unfold(0, WINDOW, 1).transpose(1, 2)
    with torch.no_grad():
        return _forward(model, inputs)[:, 0].numpy()
