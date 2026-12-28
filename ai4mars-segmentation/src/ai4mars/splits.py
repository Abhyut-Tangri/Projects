"""Sequence-grouped train/val/test split. Whole sequences move together."""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path


def make_splits(train_items, test_items, val_fraction=0.15, tolerance=0.03, seed=42):
    """Split by sequence ID.

    train_items / test_items: iterables of (key, sequence_id).
    Test is kept as given. Train images whose sequence appears in test are
    dropped. The rest is divided into train/val by whole sequences.
    Returns dict(train=[...], val=[...], test=[...], dropped=[...]) of keys.
    """
    train_items, test_items = list(train_items), list(test_items)
    test_seqs = {s for _, s in test_items}
    dropped = [k for k, s in train_items if s in test_seqs]
    kept = [(k, s) for k, s in train_items if s not in test_seqs]
    if train_items and not kept:
        raise ValueError("no train data remains after removing sequences shared with test")

    groups = defaultdict(list)
    for k, s in kept:
        groups[s].append(k)
    seqs = sorted(groups)
    random.Random(seed).shuffle(seqs)

    target = val_fraction * len(kept)
    val, train, n_val = [], [], 0
    for s in seqs:
        # add to val while that moves us closer to the target
        if abs(n_val + len(groups[s]) - target) < abs(n_val - target):
            val += groups[s]
            n_val += len(groups[s])
        else:
            train += groups[s]
    if kept:
        got = len(val) / len(kept)
        if abs(got - val_fraction) > tolerance:
            raise ValueError(f"val fraction {got:.3f} outside {val_fraction}±{tolerance}")
    out = {"train": sorted(train), "val": sorted(val),
           "test": sorted(k for k, _ in test_items), "dropped": sorted(dropped)}
    assert_no_overlap(out, dict(train_items) | dict(test_items))
    return out


def assert_no_overlap(splits, key_to_seq):
    seen = {}
    for name in ("train", "val", "test"):
        for k in splits[name]:
            s = key_to_seq[k]
            if seen.setdefault(s, name) != name:
                raise AssertionError(f"sequence {s} in both {seen[s]} and {name}")


def write_manifest(path, splits, key_to_seq):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "split", "sequence_id"])
        for name in ("train", "val", "test"):
            for k in splits[name]:
                w.writerow([k, name, key_to_seq[k]])
