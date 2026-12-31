"""Score flagged intervals against expert labels. No point adjustment."""

from collections import Counter

import numpy as np


def _mask(intervals, length):
    mask = np.zeros(length, dtype=bool)
    for start, end, *_ in intervals:
        mask[start:end + 1] = True
    return mask


def _overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def count(flags, intervals, classes, length):
    """Raw counts for one channel; add Counters together to pool channels."""
    out = Counter(test_steps=length, flags=len(flags))
    for interval, kind in zip(intervals, classes):
        hit = any(_overlaps(interval, f) for f in flags)
        out["found"] += hit
        out["missed"] += not hit
        out[f"{kind}_total"] += 1
        out[f"{kind}_found"] += hit
    out["false_alarms"] = sum(not any(_overlaps(f, i) for i in intervals) for f in flags)
    flagged, labeled = _mask(flags, length), _mask(intervals, length)
    out["point_tp"] = int((flagged & labeled).sum())
    out["flagged_steps"] = int(flagged.sum())
    out["labeled_steps"] = int(labeled.sum())
    return out


def _ratio(top, bottom):
    return top / bottom if bottom else None


def _f1(precision, recall):
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def summarise(c):
    """Event scores, point-by-point F1 and how much of the data got flagged."""
    precision = _ratio(c["found"], c["found"] + c["false_alarms"])
    recall = _ratio(c["found"], c["found"] + c["missed"])
    point_precision = _ratio(c["point_tp"], c["flagged_steps"])
    point_recall = _ratio(c["point_tp"], c["labeled_steps"])
    return {
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "point_f1": _f1(point_precision, point_recall),
        "flagged_fraction": _ratio(c["flagged_steps"], c["test_steps"]),
        "false_alarms_per_10k": _ratio(1e4 * c["false_alarms"], c["test_steps"]),
        "recall_point": _ratio(c["point_found"], c["point_total"]),
        "recall_contextual": _ratio(c["contextual_found"], c["contextual_total"]),
    }
