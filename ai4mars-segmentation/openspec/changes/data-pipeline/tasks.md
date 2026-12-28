# Tasks

## 1. Project setup

- [ ] 1.1 Create `src/ai4mars/` package, `tests/`, and `pyproject.toml` with numpy, torch, albumentations, opencv-python, pytest; verify with `python -c "import ai4mars" && pytest --collect-only`
- [ ] 1.2 Add a config dataclass (data root, agreement level, image size, seed, val fraction, tolerance) with defaults from the specs; verify with `pytest tests/test_config.py`

## 2. Label normalization

- [ ] 2.1 Implement `normalize_labels(label, rover, range_)` with class vocabulary, rover and range forcing, shape check and overwritten count; verify with `pytest tests/test_labels.py -k "vocab or rover or range or shape"`
- [ ] 2.2 Add edge-case tests: 100% ignore mask, rover covers whole frame, unknown value 7, no far-field labels; verify with `pytest tests/test_labels.py -k "edge"`
- [ ] 2.3 Implement agreement-level selection with split defaults and unavailable-level error; verify with `pytest tests/test_labels.py -k "level"`
- [ ] 2.4 Implement per-class pixel statistics (absent class reported as 0, counts sum to N*H*W) and document it in README; verify with `pytest tests/test_labels.py -k "stats"`

## 3. Sequence-grouped splits

- [ ] 3.1 Implement `parse_sequence_id(name)` raising on unparseable names, plus tests for valid, invalid and empty-list inputs; verify with `pytest tests/test_splits.py -k "parse or empty"`
- [ ] 3.2 Implement seeded whole-group val split from the train set with ratio tolerance and single-huge-group case; verify with `pytest tests/test_splits.py -k "group or ratio"`
- [ ] 3.3 Implement test preservation, dropping of train images sharing a sequence with test (reported count), and the zero-overlap assertion across all three splits; verify with `pytest tests/test_splits.py -k "overlap or test_unchanged"`
- [ ] 3.4 Write the manifest (path, split, sequence ID) and test that identical seeds give identical bytes; verify with `pytest tests/test_splits.py -k "manifest or reproducible"`

## 4. Segmentation dataset

- [ ] 4.1 Implement the Dataset: lazy file reads, grayscale to 3 channels, ImageNet normalization, `float32 (3,H,W)` image and `int64 (H,W)` mask, missing-file error; verify with `pytest tests/test_dataset.py -k "shape or dtype or normal or missing or gray"`
- [ ] 4.2 Build Albumentations pipelines: train (resize, random crop, flip) and eval (resize only), nearest masks, mask pad 255; verify with `pytest tests/test_dataset.py -k "interp or pad or flip or determin"`
- [ ] 4.3 Add the hazard-survival check for sand and big rock under downscaling, with tests for thin regions and no-hazard masks; verify with `pytest tests/test_dataset.py -k "hazard"`
- [ ] 4.4 Verify default collate batching to `(B,3,H,W)` and `(B,H,W)`, and an all-255 mask in a batch; verify with `pytest tests/test_dataset.py -k "batch"`

## 5. Integration against real data

- [ ] 5.1 After downloading AI4Mars, confirm folder layout, `minN` availability, filename format and image counts; record findings and update paths or specs if they differ; verify by running `pytest tests/test_real_data.py` (skipped when data is absent)
- [ ] 5.2 Build the real split and assert zero sequence overlap across train/val/test, report the dropped count and achieved ratio; verify with `pytest tests/test_real_data.py -k "split"`
- [ ] 5.3 Iterate one epoch of the train DataLoader on MPS or CPU and confirm shapes, dtypes and label values; verify with `python -m ai4mars.smoke --split train --batches 5`
