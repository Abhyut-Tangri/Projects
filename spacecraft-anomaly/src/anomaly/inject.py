"""Synthetic faults. Sizes are in the data's scaled units and were fixed up front."""

import numpy as np

SPIKE_SIZE = 0.5
SPIKE_STEPS = 5
DRIFT_SIZE = 0.5


def spike(series):
    """Return (copy with a short jump, (start, end))."""
    out = series.copy()
    start = len(out) // 2
    end = start + SPIKE_STEPS - 1
    out[start:end + 1, 0] += SPIKE_SIZE
    return out, (start, end)


def drift(series):
    """Return (copy with a slow ramp over the second half, (start, end))."""
    out = series.copy()
    start, end = len(out) // 2, len(out) - 1
    out[start:, 0] += np.linspace(0, DRIFT_SIZE, len(out) - start, dtype=out.dtype)
    return out, (start, end)
