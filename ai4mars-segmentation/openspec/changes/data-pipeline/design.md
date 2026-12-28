# Design

## Context

See proposal.md for motivation. The repo is a bare scaffold; no data is downloaded yet. The public AI4Mars release (Zenodo) ships pre-merged train labels (2-of-3 labeler agreement), expert test labels, and per-image rover and >30 m range binary masks, at 1024x1024. Several layout details are unverified until download (see Open Questions). Target hardware is Apple Silicon (MPS) or a single GPU.

## Goals / Non-Goals

**Goals:**
- A small, pure-function core (normalize, parse, split) that is unit-testable on synthetic arrays with no dataset present.
- Reproducible, auditable splits (seed plus manifest).
- Fit local memory: 512x512 samples, no full-dataset preload.

**Non-Goals:**
- Model training, loss, or IoU code.
- Downloading the dataset.
- Reconstructing per-labeler masks.

## Decisions

- **Normalization instead of voting.** Shipped labels are already merged, so we map, mask and select an agreement level rather than build a voting function. Alternative: a synthetic N-mask voter, rejected as unused code.
- **Pure functions over classes.** `normalize_labels(label, rover, range_) -> (mask, n_overwritten)`, `parse_sequence_id(name)`, and `make_splits(...)` take and return plain arrays and lists. The Dataset only wires them to files. This keeps most tests free of image I/O.
- **Sequence ID as the only group key.** It is parsed from the filename with no external lookup. Alternative: Sol, which needs a clock-to-Sol table. A parse failure raises; there is no random fallback.
- **Greedy whole-group packing for val.** Shuffle groups with the seed, then add groups to val until the target share is reached, within a tolerance. Alternative: per-image random split, rejected because it leaks.
- **Test kept as shipped; overlapping train images dropped.** Keeps results comparable to published numbers and the test set untouched, at the cost of some training data.
- **Albumentations with explicit mask handling.** `mask_interpolation=NEAREST` and padding `fill_mask=255`. Verified by a test that checks the set of output values.
- **Resize to 512, configurable.** Cheaper than 1024 crops. The hazard-survival check quantifies the thin-label cost.
- **Layout:** `src/ai4mars/{labels,splits,dataset}.py`, tests in `tests/`, config in a small dataclass or YAML. Images are read lazily per item.

## Risks / Trade-offs

- [Filename or sequence-ID format differs from assumption] -> Parser is isolated and tested against real filenames once downloaded; unparseable files fail loudly.
- [`minN` labels not shipped for every split] -> Unavailable level raises a clear error; defaults are chosen from what exists.
- [Dropping train images that overlap test shrinks training data] -> Count is reported; revisit if the loss is large.
- [Nearest downscaling drops thin sand or big-rock regions] -> Survival check reports it; fall back to full-resolution crops if material.
- [A few huge sequences skew the 85/15 ratio] -> Tolerance of ±3 points, error with the achieved ratio.
- [Far-field labels exist and are overwritten] -> Counted warning exposes how often.

## Open Questions

- Exact folder layout, `minN` availability per split, and image counts (16,064 vs about 18,100 in different sources). Resolve on download; may adjust paths but not the requirements.
- Whether train and test overlap by sequence. Handled by the drop rule either way.
