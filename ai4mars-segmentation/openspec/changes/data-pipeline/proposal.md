# Proposal

## Why

Training a terrain segmenter on AI4Mars needs clean `{0,1,2,3,255}` masks, splits that don't leak near-identical Navcam frames, and a PyTorch loader (GitHub issue #4). The release ships the raw per-labeler masks (median 10 per image), so we build the consensus ourselves.

## What Changes

- Per-pixel vote consensus over the unmerged volunteer masks: at least 3 voters and a winning share of at least 2/3 (the release's rule); otherwise 255. A 255 in a volunteer mask means "not labeled", not a vote.
- Force rover-mask and >30 m range-mask pixels to 255, warning when labeled pixels are overwritten.
- Test labels are the expert gold masks (`min1`/`min2`/`min3`, default `min2`).
- Split by sequence ID: the 322 expert-labeled images are test; train images sharing a sequence with test are dropped; all-ignore images are excluded; the rest is split ~85/15 by whole sequences (seeded, manifest saved).
- A PyTorch `Dataset` with Albumentations: 512x512, nearest-neighbor masks, mask padding 255, ImageNet normalization.
- Out of scope: model training.

## Capabilities

### New Capabilities
- `terrain-label-consensus`: builds final ignore-aware masks from volunteer votes, rover/range masks and expert test labels.
- `sequence-grouped-splits`: leakage-free train/val/test split keyed on sequence ID.
- `segmentation-dataset`: PyTorch Dataset yielding normalized image and `int64` mask tensors.

### Modified Capabilities

## Impact

Pipeline stage: **data** only. New package `src/ai4mars/` and `pytest` tests inside `ai4mars-segmentation/`. Depends on PyTorch, Albumentations, OpenCV, NumPy, Pillow. Raw data (about 18 GB) lives in the gitignored `data/`.
