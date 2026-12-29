# Tasks

## 1. Setup

- [x] 1.1 Create `src/ai4mars/` package, `tests/`, and `pyproject.toml`; verify with `pytest --collect-only`
- [x] 1.2 Download the release and extract the MSL Navcam data; verify with `ls data/merged/ai4mars-dataset-merged-0.6/msl/ncam`

## 2. Label consensus

- [x] 2.1 Parse AI4Mars filenames (NCAM, CCAM, AUT_ variants; unparseable raises); verify with `pytest tests/test_consensus_naming.py -k parse`
- [x] 2.2 Implement streaming vote consensus with min voters, 2/3 share, and hazard tie order; verify with `pytest tests/test_consensus_naming.py -k "majority or tie or default or low or invalid or errors or unlabeled or ignored"`
- [x] 2.3 Implement rover/range ignore masks with overwritten-pixel warning, and per-class counts; verify with `pytest tests/test_dataset.py -k "ignore or counts"`
- [x] 2.4 Build consensus masks for all 16,064 train images; verify with `python -m ai4mars.build_consensus --src data/unmerged/ai4mars-labels-unmerged/msl/ncam/train --out data/processed/train_consensus`
- [x] 2.5 Compare against the release's merged train labels (class agreement 100% where both label); verify with `python -m ai4mars.compare_labels --n 1500`

## 3. Sequence-grouped splits

- [x] 3.1 Implement whole-sequence split with test preserved, overlap dropping, tolerance and overlap assertion; verify with `pytest tests/test_splits.py`
- [x] 3.2 Build the real manifest (train 13,547 / val 2,391 / test 322, 117 all-ignore excluded); verify with `python -m ai4mars.build_splits --stats data/processed/train_consensus_stats.csv --test-masks data/unmerged/ai4mars-labels-unmerged/msl/ncam/test --out data/processed/manifest.csv`

## 4. Segmentation dataset

- [x] 4.1 Implement `SegmentationDataset` (shapes, dtypes, normalization, grayscale, missing-file error); verify with `pytest tests/test_dataset.py`
- [x] 4.2 Map manifest rows to real files (consensus for train/val, expert gold for test); verify with `pytest tests/test_layout.py`
- [x] 4.3 Add the hazard-survival report and run it on real masks; verify with `python -m ai4mars.hazard_report --n 2000 --size 512`

## 5. Integration on real data

- [x] 5.1 Load real batches from train, val and test; verify with `python -m ai4mars.smoke --split train --batches 3`
- [x] 5.2 Benchmark the loader on this machine (about 150 img/s with 4 workers); verify with `python -m ai4mars.bench_loader --workers 0 4`
- [ ] 5.3 Comment on issue #4 with results and close it; verify with `gh issue view 4 --json state`

## Workflow follow-up

- Archive the change after review.
