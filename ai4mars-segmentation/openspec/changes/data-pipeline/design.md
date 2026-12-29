# Design

## Context

See proposal.md for motivation. Verified on the downloaded release (Zenodo 15995036, v0.6):
- MSL Navcam train: 16,064 images with per-labeler masks (median 10 labelers, max 319, 114 with fewer than 3). Test: 322 images with expert gold masks at `min1`/`min2`/`min3` agreement.
- Per-labeler masks are `uint8 (1024, 1024)`, `{0,1,2,3}` plus 255 meaning "not labeled by this labeler".
- Rover mask is `images/mxy`, range mask is `images/rng-30m`, both binary with 1 = ignore; no labeled pixel in the shipped masked labels falls under either.
- Class balance after consensus: soil 22.8%, bedrock 30.9%, sand 8.1%, big rock 0.95%, ignore 37.2%.
- Target hardware: Apple Silicon (MPS) or single GPU.

## Goals / Non-Goals

**Goals:**
- Small pure functions (consensus, ignore masks, filename parsing, splitting) testable on synthetic arrays.
- Reproducible, auditable splits (seed plus manifest).
- Local-memory friendly: 512x512 samples, lazy file reads, streaming vote accumulation.

**Non-Goals:**
- Model training, loss, or IoU code.
- Other rovers or cameras in the archive (Perseverance, MER, Mastcam).

## Decisions

- **Vote consensus, 3 voters and a 2/3 share.** A sweep on 120 images showed (3, 2/3) labels 1.02x the release's pixels with 0 missing and 0 class mismatches; 0.5 labeled 1.15x. Chosen for comparability with published numbers. Cost: about 40% fewer big-rock pixels than the lenient rule (8.9M vs 15.2M on 1,500 images). Alternative kept available: a lower `min_fraction`, where hazards win exact ties.
- **Streaming accumulation.** Votes are counted in a `(4, H, W)` `uint16` array, one pass over the masks, so an image with 319 labelers costs the same memory as one with 10.
- **Ignore masks at full resolution, before resize.** Then nearest resize cannot smear 255 across a boundary.
- **Test labels from expert gold, default `min2`.** The expert set is the evaluation benchmark; we never re-derive it from volunteer votes.
- **Sequence ID as the only split key.** Parsed from the filename (`F<site/drive><NCAM|CCAM|AUT_><seq>`); no lookup table. Test names carry no Sol, so Sol cannot key all splits. Unparseable names raise.
- **Whole-sequence split.** Seeded shuffle of sequences, greedy fill of val toward 15% within ±3 points. Train images sharing a sequence with test are dropped (9 images, 6 sequences). All-ignore images (117) are excluded.
- **512x512 resize.** Measured on 2,000 real masks: sand and big-rock area change by 0.01% or less; big rock vanishes entirely in 11 of 365 images (384 px: 20).
- **Albumentations:** `mask_interpolation=NEAREST`, `fill_mask=255`, `RandomResizedCrop` plus flip for train, plain resize for eval.
- **Layout:** `src/ai4mars/{naming,consensus,labels,splits,layout,dataset}.py` with CLI modules for building masks and manifest, plus smoke, comparison, hazard and loader-benchmark scripts. Raw data is gitignored under `data/`.

## Risks / Trade-offs

- [2/3 rule gives about 40% fewer big-rock labels than a lenient rule] -> `min_fraction` is configurable; per-class thresholds are a future option.
- [Dropping train images that share a sequence with test] -> Only 9 images; count reported.
- [Nearest downscale deletes small hazard regions in a few images] -> Measured, reported, and 384 px is slightly worse than 512.
- [Far-field labels overwritten by the range mask] -> Counted warning per image.
- [One val image has no range mask] -> Warns and skips the range step.

## Open Questions

- Whether to key train splits by Sol (available in train filenames) for a stricter grouping. Deferred: it would not change the specs, and test has no Sol.
