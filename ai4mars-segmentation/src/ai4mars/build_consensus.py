"""Build consensus masks for the AI4Mars MSL Navcam train set.

python -m ai4mars.build_consensus --src DIR --out DIR [--min-voters 3 --min-fraction 0.667]
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .consensus import ConsensusConfig, vote_consensus
from .naming import parse_mask_name


def group_masks(src: Path):
    """Return {key: (sequence_id, sol, [paths])}; raises on any unparseable name."""
    remove = set()
    rm = src / "remove.txt"
    if rm.exists():
        remove = {l.strip().rsplit(".", 1)[0] for l in rm.read_text().splitlines() if l.strip()}
    groups: dict[str, list] = defaultdict(list)
    meta = {}
    dropped = set()
    for p in sorted(src.glob("*.png")):
        n = parse_mask_name(p.name)
        if n.key in remove:
            dropped.add(n.key)
            continue
        groups[n.key].append(p)
        meta[n.key] = (n.sequence_id, n.sol)
    return groups, meta, dropped


def _work(args):
    key, paths, out_dir, cfg = args
    masks = (np.array(Image.open(p)) for p in paths)
    mask, info = vote_consensus(masks, cfg)
    Image.fromarray(mask, mode="L").save(Path(out_dir) / f"{key}.png")
    cnt = np.bincount(mask.ravel(), minlength=256)
    return key, info["n_labelers"], [int(cnt[c]) for c in (0, 1, 2, 3, 255)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-voters", type=int, default=3)
    ap.add_argument("--min-fraction", type=float, default=2 / 3)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    cfg = ConsensusConfig(a.min_voters, a.min_fraction)
    groups, meta, dropped = group_masks(a.src)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(k, v, str(a.out), cfg) for k, v in groups.items()]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_work, jobs, chunksize=8), 1):
            rows.append(r)
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    with open(a.out.parent / (a.out.name + "_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "sequence_id", "sol", "n_labelers", "soil", "bedrock", "sand", "big_rock", "ignore"])
        for key, n, c in sorted(rows):
            w.writerow([key, meta[key][0], meta[key][1], n, *c])
    print(f"done: {len(rows)} masks, {len(dropped)} images dropped via remove.txt")


if __name__ == "__main__":
    main()
