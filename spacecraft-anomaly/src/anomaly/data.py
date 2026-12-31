"""Loading, checking and splitting the telemetry."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = {"SMAP": 25, "MSL": 55}
WINDOW = 250
HORIZON = 10
FIT_FRACTION = 0.8


class DataError(ValueError):
    pass


@dataclass(frozen=True)
class Label:
    spacecraft: str
    intervals: tuple  # ((start, end), ...) inclusive test indices, sorted
    classes: tuple  # one of "point" / "contextual" per interval


def _merge(items):
    """Union overlapping (start, end, class) items; the earliest class wins."""
    merged = []
    for start, end, kind in sorted(items):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, kind])
    return merged


def load_labels(path):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            numbers = [int(n) for n in row["anomaly_sequences"].replace("[", " ")
                       .replace("]", " ").replace(",", " ").split()]
            kinds = [k.strip() for k in row["class"].strip("[]").split(",")]
            if len(numbers) != 2 * len(kinds) or set(kinds) - {"point", "contextual"}:
                raise DataError(f"{row['chan_id']}: malformed label row")
            entry = rows.setdefault(row["chan_id"], (row["spacecraft"], []))
            entry[1].extend(zip(numbers[::2], numbers[1::2], kinds))
    labels = {}
    for channel, (spacecraft, items) in rows.items():
        merged = _merge(items)
        labels[channel] = Label(
            spacecraft,
            tuple((s, e) for s, e, _ in merged),
            tuple(k for _, _, k in merged),
        )
    return labels


def load_array(path, channel, spacecraft):
    path = Path(path)
    if not path.is_file():
        raise DataError(f"{channel}: missing file {path}")
    array = np.load(path, allow_pickle=False)
    if array.ndim != 2 or array.shape[1] != FEATURES[spacecraft]:
        raise DataError(
            f"{channel}: expected (time, {FEATURES[spacecraft]}), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise DataError(f"{channel}: contains NaN or infinite values")
    return array.astype(np.float32)


def check_intervals(channel, label, length):
    for start, end in label.intervals:
        if not 0 <= start <= end < length:
            raise DataError(
                f"{channel}: interval ({start}, {end}) is outside test data of length {length}"
            )


def split_train(train):
    """First 80% to fit, last 20% to validate, in time order."""
    cut = int(len(train) * FIT_FRACTION)
    return train[:cut], train[cut:]


def skip_reason(train, test):
    fit, val = split_train(train)
    for name, segment in (("fit", fit), ("validation", val), ("test", test)):
        if len(segment) < WINDOW + HORIZON:
            return f"{name} segment has {len(segment)} steps, needs {WINDOW + HORIZON}"
    return None
