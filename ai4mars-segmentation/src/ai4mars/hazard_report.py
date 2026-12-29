"""Measure how much sand / big-rock label area survives a nearest downscale.

python -m ai4mars.hazard_report --n 2000 --size 512
"""
from __future__ import annotations

import argparse
import csv
import random

import numpy as np
from PIL import Image

from .dataset import hazard_survival


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--consensus-dir", default="data/processed/train_consensus")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    keys = [r["key"] for r in csv.DictReader(open(a.manifest)) if r["split"] == "train"]
    random.Random(a.seed).shuffle(keys)
    tot = {"sand": [0, 0], "big_rock": [0, 0]}
    lost = {"sand": 0, "big_rock": 0}
    present = {"sand": 0, "big_rock": 0}
    for k in keys[: a.n]:
        res = hazard_survival(np.array(Image.open(f"{a.consensus_dir}/{k}.png")), a.size)
        for c, v in res.items():
            tot[c][0] += v["before"]
            tot[c][1] += v["after_equiv"]
            if v["before"]:
                present[c] += 1
                lost[c] += v["after_equiv"] == 0
    print(f"{min(a.n, len(keys))} train masks, resize 1024 -> {a.size} (nearest)")
    for c, (b, af) in tot.items():
        print(f"{c:9} px before {b:>12,} | after (area-equiv) {af:>12,} | net {100 * (af - b) / max(b, 1):+.2f}% "
              f"| images with class {present[c]:>5} | class vanished in {lost[c]}")


if __name__ == "__main__":
    main()
