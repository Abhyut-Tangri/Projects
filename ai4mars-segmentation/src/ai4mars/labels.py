"""Ignore-mask handling and label statistics."""
from __future__ import annotations

import warnings

import numpy as np

IGNORE = 255
VALID = (0, 1, 2, 3)
CLASS_NAMES = ("soil", "bedrock", "sand", "big_rock")


def apply_ignore_masks(label, rover=None, range_=None):
    """Return (mask uint8 (H, W) in {0,1,2,3,255}, n_overwritten).

    Pixels where rover==1 or range_==1 (beyond 30 m) become 255. Values outside
    {0,1,2,3,255} become 255. n_overwritten counts *labeled* pixels forced to
    255 by the range mask; a warning is emitted when it is > 0.
    """
    label = np.asarray(label)
    if label.ndim != 2:
        raise ValueError(f"label must be 2-D, got {label.shape}")
    for name, m in (("rover", rover), ("range", range_)):
        if m is not None and np.asarray(m).shape != label.shape:
            raise ValueError(f"{name} mask shape {np.asarray(m).shape} != label shape {label.shape}")
    out = np.where(np.isin(label, VALID), label, IGNORE).astype(np.uint8)
    if rover is not None:
        out[np.asarray(rover) == 1] = IGNORE
    n_over = 0
    if range_ is not None:
        far = np.asarray(range_) == 1
        n_over = int(((out != IGNORE) & far).sum())
        out[far] = IGNORE
        if n_over:
            warnings.warn(f"range mask overwrote {n_over} labeled pixels", stacklevel=2)
    return out, n_over


def class_counts(mask):
    """Pixel counts for classes 0..3 and ignore, as a dict (absent class -> 0)."""
    cnt = np.bincount(np.asarray(mask).ravel(), minlength=256)
    d = {n: int(cnt[i]) for i, n in enumerate(CLASS_NAMES)}
    d["ignore"] = int(cnt[IGNORE])
    return d
