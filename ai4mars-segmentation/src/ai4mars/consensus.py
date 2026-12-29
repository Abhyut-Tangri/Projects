"""Per-pixel vote consensus over crowdsourced AI4Mars masks.

Each volunteer mask is uint8 (H, W) in {0 soil, 1 bedrock, 2 sand, 3 big rock};
255 means *this labeler did not label the pixel* (not a vote for ignore).
A pixel gets a class only if enough labelers labeled it and one class wins
clearly enough; otherwise it is 255 (ignore).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

IGNORE = 255
NUM_CLASSES = 4
# Exact-tie preference: rover safety says missing sand/big rock is worse than a
# false alarm, so hazards win ties (sand, big rock, then bedrock, soil).
HAZARD_TIE_ORDER = (2, 3, 1, 0)


@dataclass(frozen=True)
class ConsensusConfig:
    min_voters: int = 3        # labelers that must have labeled the pixel
    min_fraction: float = 2 / 3  # winning class share of those voters (>=); matches the release


def vote_consensus(masks: Iterable[np.ndarray], cfg: ConsensusConfig = ConsensusConfig()):
    """Return (mask uint8 (H, W) in {0,1,2,3,255}, info dict).

    Streams over `masks`, so memory is O(4*H*W) regardless of labeler count.
    Values outside {0,1,2,3} are treated as "not labeled".
    """
    counts = None
    n = 0
    for m in masks:
        m = np.asarray(m)
        if m.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {m.shape}")
        if counts is None:
            counts = np.zeros((NUM_CLASSES,) + m.shape, dtype=np.uint16)
        elif m.shape != counts.shape[1:]:
            raise ValueError(f"mask shape {m.shape} != {counts.shape[1:]}")
        for c in range(NUM_CLASSES):
            counts[c] += (m == c)
        n += 1
    if counts is None:
        raise ValueError("no masks given")

    voters = counts.sum(axis=0, dtype=np.uint32)
    top = counts.max(axis=0)
    # Winner: argmax with ties resolved by HAZARD_TIE_ORDER (first max wins).
    order = list(HAZARD_TIE_ORDER)
    winner = np.asarray(order, dtype=np.uint8)[counts[order].argmax(axis=0)]
    ok = (voters >= cfg.min_voters) & (top >= np.ceil(cfg.min_fraction * voters - 1e-9))
    out = np.where(ok, winner, IGNORE).astype(np.uint8)
    out[voters == 0] = IGNORE
    return out, {"n_labelers": n, "n_pixels": out.size,
                 "n_labeled": int((out != IGNORE).sum())}
