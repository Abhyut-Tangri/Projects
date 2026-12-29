"""Time the training DataLoader.  python -m ai4mars.bench_loader --workers 0 4"""
from __future__ import annotations

import argparse
import time

from torch.utils.data import DataLoader

from .dataset import SegmentationDataset
from .layout import build_samples, read_manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args(argv)
    s = build_samples(read_manifest("data/processed/manifest.csv"), "train", "data/merged",
                      "data/processed/train_consensus")
    ds = SegmentationDataset(s, train=True, size=a.size)
    for w in a.workers:
        dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=w, persistent_workers=w > 0)
        it = iter(dl)
        next(it)  # warm up workers
        t, n = time.time(), 0
        for i, (x, _) in enumerate(it):
            n += x.shape[0]
            if i + 1 >= a.batches:
                break
        rate = n / (time.time() - t)
        print(f"workers={w}: {rate:.1f} img/s (~{len(ds) / rate / 60:.1f} min/epoch)")


if __name__ == "__main__":
    main()
