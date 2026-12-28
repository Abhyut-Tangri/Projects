# Proposal

## Why

Training a terrain segmenter on AI4Mars needs clean `{0,1,2,3,255}` masks, splits that don't leak near-identical Navcam frames, and a PyTorch loader. None exists yet (GitHub issue #4). The public release ships pre-merged labels, not per-labeler masks, so "consensus" is a normalization step.

## What Changes

- Normalize shipped labels to `{0 soil, 1 bedrock, 2 sand, 3 big rock, 255 ignore}`: force rover-mask and \>30 m range-mask pixels to 255, with a counted warning when a labeled pixel is overwritten.
- Make the agreement level (`min1`/`min2`/`min3`) configurable; log per-class pixel counts per level.
- Split by sequence ID: shipped test set kept as test, shipped train split into train/val (\~85/15, seeded, saved manifest), train images sharing a sequence with test dropped, zero overlap asserted.
- Add a PyTorch `Dataset` with Albumentations: 512x512 resize (configurable), nearest-neighbor masks, mask padding 255, ImageNet normalization.
- Out of scope: model training.

## Capabilities

### New Capabilities

- `terrain-label-normalization`: converts shipped labels plus rover/range masks into final ignore-aware masks.
- `sequence-grouped-splits`: leakage-free train/val/test split keyed on sequence ID.
- `segmentation-dataset`: PyTorch Dataset yielding normalized image and `int64` mask tensors.

### Modified Capabilities

## Impact

Pipeline stage: **data** only. New Python package and `pytest` tests inside `ai4mars-segmentation/`. Depends on PyTorch, Albumentations, OpenCV, NumPy. Assumptions to verify after download: folder layout, `minN` availability per split, filename/sequence-ID format, train/test sequence overlap, image counts.
