"""Build the sequence-grouped split manifest.

python -m ai4mars.build_splits --stats data/processed/train_consensus_stats.csv \
    --test-masks DIR --out data/processed/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .naming import parse_mask_name
from .splits import make_splits, write_manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, type=Path)
    ap.add_argument("--test-masks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    a = ap.parse_args(argv)

    train, empty = [], []
    for r in csv.DictReader(open(a.stats)):
        labeled = 1024 * 1024 - int(r["ignore"])
        (train if labeled > 0 else empty).append((r["key"], r["sequence_id"]))
    test = {}
    for p in a.test_masks.glob("*.png"):
        n = parse_mask_name(p.name)
        test[n.key] = n.sequence_id
    splits = make_splits(train, list(test.items()), a.val_fraction, seed=a.seed)
    key_to_seq = dict(train) | test
    write_manifest(a.out, splits, key_to_seq)
    print({k: len(v) for k, v in splits.items()}, "| all-ignore excluded:", len(empty))


if __name__ == "__main__":
    main()
