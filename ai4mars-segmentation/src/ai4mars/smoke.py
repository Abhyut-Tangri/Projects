"""Load a few real batches and check shapes/dtypes/values.

python -m ai4mars.smoke --split train --batches 5
"""
from __future__ import annotations

import argparse
import warnings

import torch
from torch.utils.data import DataLoader

from .dataset import SegmentationDataset
from .layout import build_samples, read_manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--merged-root", default="data/merged")
    ap.add_argument("--consensus-dir", default="data/processed/train_consensus")
    a = ap.parse_args(argv)
    samples = build_samples(read_manifest(a.manifest), a.split, a.merged_root, a.consensus_dir)
    ds = SegmentationDataset(samples, train=a.split == "train", size=a.size)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=a.split == "train", num_workers=0)
    seen = set()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for i, (img, m) in enumerate(dl):
            if i >= a.batches:
                break
            assert img.dtype == torch.float32 and img.shape[1:] == (3, a.size, a.size), img.shape
            assert m.dtype == torch.int64 and m.shape[1:] == (a.size, a.size), m.shape
            seen |= set(m.unique().tolist())
            print(f"batch {i}: image {tuple(img.shape)} {img.dtype} mask {tuple(m.shape)} {m.dtype}")
    assert seen <= {0, 1, 2, 3, 255}, seen
    print(f"{a.split}: {len(ds)} samples | mask values seen {sorted(seen)} | warnings {len(w)}")


if __name__ == "__main__":
    main()
