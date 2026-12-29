"""Compare our vote-consensus masks with the release's shipped merged train labels.

python -m ai4mars.compare_labels --n 1500
Reports labeled coverage and, on pixels both label, per-class agreement.
"""
from __future__ import annotations

import argparse
import csv
import random

import numpy as np
from PIL import Image

from .labels import CLASS_NAMES
from .layout import ncam_root


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--merged-root", default="data/merged")
    ap.add_argument("--consensus-dir", default="data/processed/train_consensus")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    keys = [r["key"] for r in csv.DictReader(open(a.manifest)) if r["split"] in ("train", "val")]
    random.Random(a.seed).shuffle(keys)
    root = ncam_root(a.merged_root)
    conf = np.zeros((4, 4), np.int64)      # rows: shipped class, cols: ours
    ours_only = np.zeros(4, np.int64)      # we label, shipped is ignore
    ship_only = np.zeros(4, np.int64)      # shipped labels, we ignore
    for k in keys[: a.n]:
        ours = np.array(Image.open(f"{a.consensus_dir}/{k}.png"))
        ship = np.array(Image.open(root / "labels" / "train" / f"{k}.png"))
        for c in range(4):
            ours_only[c] += ((ours == c) & (ship == 255)).sum()
            ship_only[c] += ((ship == c) & (ours == 255)).sum()
            for d in range(4):
                conf[c, d] += ((ship == c) & (ours == d)).sum()
    both = conf.sum()
    print(f"images compared: {min(a.n, len(keys))}")
    print(f"agreement on pixels both label: {np.trace(conf) / both:.4f}  ({both:,} px)")
    print(f"{'class':9} {'shipped px':>13} {'recall(ours)':>13} {'precision':>10} {'only ours':>11} {'only shipped':>13}")
    for c, n in enumerate(CLASS_NAMES):
        sp, op = conf[c].sum(), conf[:, c].sum()
        print(f"{n:9} {sp + ship_only[c]:13,} {conf[c, c] / max(sp, 1):13.3f} {conf[c, c] / max(op, 1):10.3f}"
              f" {ours_only[c]:11,} {ship_only[c]:13,}")


if __name__ == "__main__":
    main()
