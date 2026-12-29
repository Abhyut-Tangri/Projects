"""Map manifest rows to files in the extracted AI4Mars merged release (MSL ncam)."""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

from .dataset import Sample

GOLD_LEVELS = ("min1", "min2", "min3")


def ncam_root(merged_root: str | Path) -> Path:
    return Path(merged_root) / "ai4mars-dataset-merged-0.6" / "msl" / "ncam"


def read_manifest(path: str | Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sample_for(key: str, split: str, merged_root, consensus_dir, gold_level: str = "min2") -> Sample:
    """Files for one image. train/val labels come from our consensus masks; test
    labels are the expert gold masks at `gold_level` (>=N of 3 experts agree)."""
    if gold_level not in GOLD_LEVELS:
        raise ValueError(f"gold_level must be one of {GOLD_LEVELS}, got {gold_level!r}")
    r = ncam_root(merged_root)
    if split in ("train", "val"):
        mask = Path(consensus_dir) / f"{key}.png"
    elif split == "test":
        mask = r / "labels" / "test" / f"masked-gold-{gold_level}-100agree" / f"{key}_merged.png"
    else:
        raise ValueError(f"unknown split {split!r}")
    rng = r / "images" / "rng-30m" / f"{key.replace('EDR', 'RNG')}.png"
    if not rng.exists():
        warnings.warn(f"no range mask for {key}; far-field pixels will not be forced to ignore")
        rng = None
    return Sample(image=r / "images" / "edr" / f"{key}.JPG", mask=mask,
                  rover=r / "images" / "mxy" / f"{key.replace('EDR', 'MXY')}.png", range=rng)


def build_samples(manifest, split: str, merged_root, consensus_dir, gold_level: str = "min2"):
    return [sample_for(r["key"], split, merged_root, consensus_dir, gold_level)
            for r in manifest if r["split"] == split]
