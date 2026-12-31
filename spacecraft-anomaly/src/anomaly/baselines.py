"""Simple detectors the LSTM has to beat."""

import numpy as np

from anomaly.data import WINDOW
from anomaly.detect import BUFFER, dilate, runs


def range_flags(fit, test):
    """Flag readings outside the range seen while fitting (same region as the LSTM)."""
    readings = test[WINDOW:, 0]
    low, high = fit[:, 0].min(), fit[:, 0].max()
    marked = dilate((readings < low) | (readings > high), BUFFER)
    return [(s, e, 1.0) for s, e in runs(marked)]


def _design(series):
    """Past readings, the latest commands and a constant, for each index from WINDOW on."""
    past = np.lib.stride_tricks.sliding_window_view(series[:-1, 0], WINDOW)
    commands = series[WINDOW - 1:-1, 1:]
    return np.hstack([past, commands, np.ones((len(past), 1))]).astype(np.float64)


def linear_predict(fit, series, ridge=1e-3):
    """Ridge-regularised linear autoregression, fitted on the fit split."""
    x, y = _design(fit), fit[WINDOW:, 0].astype(np.float64)
    weights = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    return _design(series) @ weights


def random_flags(flags, length, rng):
    """The same number and lengths of intervals, placed at random without overlap."""
    sizes = rng.permutation([e - s + 1 for s, e, *_ in flags])
    free = length - int(sizes.sum())
    offsets = np.sort(rng.integers(0, free + 1, size=len(sizes)))
    used, out = 0, []
    for offset, size in zip(offsets, sizes):
        start = int(offset) + used
        out.append((start, start + int(size) - 1, 0.0))
        used += int(size)
    return out
