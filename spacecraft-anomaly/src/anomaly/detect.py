"""Turn prediction errors into flagged intervals. Nothing here reads labels.

The dynamic threshold follows Hundman et al. (2018) and the telemanom code,
without its one-off exception for channel C-2.
"""

import numpy as np

from anomaly.data import WINDOW

STEP = 70
HISTORY = 30
SPAN = int(STEP * HISTORY * 0.05)
BUFFER = 100
PRUNE = 0.13
MAX_Z = 12.0


def smooth(errors, span=SPAN):
    """Exponentially weighted mean (same as pandas ewm(span).mean())."""
    decay = 1 - 2 / (span + 1)
    out = np.empty(len(errors))
    total = weight = 0.0
    for i, value in enumerate(errors):
        total = value + decay * total
        weight = 1 + decay * weight
        out[i] = total / weight
    return out


def dilate(mask, buffer):
    """Also mark `buffer` steps on each side of every marked step."""
    index = np.flatnonzero(mask)
    edges = np.zeros(len(mask) + 1, dtype=int)
    np.add.at(edges, np.maximum(index - buffer, 0), 1)
    np.add.at(edges, np.minimum(index + buffer + 1, len(mask)), -1)
    return np.cumsum(edges[:-1]) > 0


def runs(mask):
    """Inclusive (start, end) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2])]


def _best_epsilon(e, mean, sd):
    best, epsilon = -np.inf, mean + MAX_Z * sd
    if sd == 0 or mean == 0:
        return epsilon
    for z in np.arange(2.5, MAX_Z, 0.5):
        candidate = mean + z * sd
        above = e >= candidate
        below = e[~above]
        if not above.any() or not len(below):
            continue
        marked = dilate(above, BUFFER - 1)
        sequences = [r for r in runs(marked) if r[1] > r[0]]
        score = ((mean - below.mean()) / mean + (sd - below.std()) / sd) / (
            len(sequences) ** 2 + marked.sum()
        )
        if score >= best and len(sequences) <= 5 and marked.sum() < len(e) * 0.5:
            best, epsilon = score, candidate
    return epsilon


def _prune(e, marked, non_anomalous_max):
    """Drop sequences whose peak barely stands above the next highest error."""
    sequences = [r for r in runs(marked) if r[1] > r[0]]
    if not sequences:
        return marked
    peaks = np.array([e[s:end + 1].max() for s, end in sequences])
    ordered = np.append(np.sort(peaks)[::-1], non_anomalous_max)
    remove = set()
    for i in range(len(ordered) - 1):
        if (ordered[i] - ordered[i + 1]) / ordered[i] < PRUNE:
            remove.update(np.flatnonzero(peaks == ordered[i]).tolist())
        else:
            remove = set()
    if not remove:
        return marked
    kept = np.zeros_like(marked)
    for i, (start, end) in enumerate(sequences):
        if i not in remove:
            kept[start:end + 1] = marked[start:end + 1]
    return kept


def dynamic_flags(predicted, actual):
    """Return [(start, end, severity)] in indices of `predicted`."""
    errors = np.abs(predicted - actual)
    n = len(errors)
    smoothed = smooth(errors)
    smoothed[:WINDOW] = smoothed[:2 * WINDOW].mean()
    history = HISTORY
    windows = int((n - STEP * history) / STEP)
    while windows < 0:
        history -= 1
        windows = int((n - STEP * history) / STEP)
    ignore = 0 if n < 1800 else WINDOW if n < 2500 else 2 * WINDOW

    found = np.zeros(n, dtype=bool)
    severity = np.zeros(n)
    for w in range(windows + 1):
        start = w * STEP
        end = n if w == windows else HISTORY * STEP + start
        e, values = smoothed[start:end], actual[start:end]
        mean, sd = e.mean(), e.std()
        high, low = np.percentile(values, [95, 5])
        spread = high - low
        if not (sd > 0.05 * values.std() or e.max() > 0.05 * spread) or e.max() <= 0.05:
            continue
        window_found = np.zeros(len(e), dtype=bool)
        for series in (e, 2 * mean - e):  # also catch unusually large drops
            epsilon = _best_epsilon(series, mean, sd)
            marked = dilate((series >= epsilon) & (series > 0.05 * spread), BUFFER)
            if w == 0:
                marked[:ignore] = False
            else:
                marked[:max(len(e) - STEP, 0)] = False
            if not marked.any():
                continue
            rest = series[~(marked | found[start:start + len(e)])]
            marked = _prune(series, marked, rest.max() if len(rest) else -1e6)
            window_found |= marked
            scale = mean + sd
            if scale > 0:
                here = severity[start:start + len(e)]
                here[marked] = np.maximum(here[marked], np.abs(series - epsilon)[marked] / scale)
        found[start:start + len(e)] |= window_found
    return [(s, e, float(severity[s:e + 1].max())) for s, e in runs(found) if e > s]


def fixed_flags(predicted, actual, val_predicted, val_actual):
    """Flag smoothed errors larger than any seen on validation data."""
    limit = smooth(np.abs(val_predicted - val_actual)).max()
    smoothed = smooth(np.abs(predicted - actual))
    marked = dilate(smoothed > limit, BUFFER)
    return [
        (s, e, float((smoothed[s:e + 1].max() - limit) / (limit or 1.0)))
        for s, e in runs(marked)
    ]
