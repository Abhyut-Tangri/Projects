"""PyTorch Dataset for AI4Mars segmentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from .labels import CLASS_NAMES, IGNORE, apply_ignore_masks

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Sample:
    image: Path
    mask: Path
    rover: Path | None = None   # binary, 1 = rover hardware
    range: Path | None = None   # binary, 1 = beyond 30 m


def build_transform(train: bool, size: int = 512) -> A.Compose:
    """Train: random resized crop + flip. Eval: resize only. Masks use nearest
    interpolation and padding fills masks with 255 (never 0)."""
    pad = A.PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT,
                        fill=0, fill_mask=IGNORE)
    tail = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    if train:
        geo = [A.RandomResizedCrop(size=(size, size), scale=(0.5, 1.0), ratio=(0.75, 1.333),
                                   interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
               A.HorizontalFlip(p=0.5)]
    else:
        geo = [A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST)]
    return A.Compose([pad, *geo, *tail])


def _read_gray_or_rgb(path: Path) -> np.ndarray:
    if not Path(path).exists():
        raise FileNotFoundError(f"missing file: {path}")
    return np.array(Image.open(path).convert("RGB"))  # grayscale -> 3 identical channels


def _read_mask(path: Path | None):
    if path is None:
        return None
    if not Path(path).exists():
        raise FileNotFoundError(f"missing file: {path}")
    return np.array(Image.open(path))


class SegmentationDataset(Dataset):
    """Yields (image float32 (3,H,W), mask int64 (H,W) in {0,1,2,3,255})."""

    def __init__(self, samples, train: bool, size: int = 512):
        self.samples = list(samples)
        self.size = size
        self.tf = build_transform(train, size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = _read_gray_or_rgb(s.image)
        mask, _ = apply_ignore_masks(_read_mask(s.mask), _read_mask(s.rover), _read_mask(s.range))
        out = self.tf(image=img, mask=mask)
        return out["image"].float(), out["mask"].to(torch.int64)


def hazard_survival(mask, size: int = 512):
    """Labeled sand / big-rock pixels before and after nearest downscale (as a
    fraction of full-res area). Shows how many thin hazard labels resizing loses."""
    mask = np.asarray(mask)
    small = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    scale = (mask.shape[0] * mask.shape[1]) / (size * size)
    res = {}
    for c in (2, 3):
        before = int((mask == c).sum())
        after = int((small == c).sum() * scale)
        res[CLASS_NAMES[c]] = {"before": before, "after_equiv": after}
    return res
