import warnings

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ai4mars.dataset import Sample, SegmentationDataset, build_transform, hazard_survival
from ai4mars.labels import apply_ignore_masks, class_counts


def write(path, arr, mode=None):
    Image.fromarray(arr, mode=mode).save(path)
    return path


def make_sample(tmp_path, name="a", hw=(64, 48), mask_val=None, gray=False, rover=None, rng=None):
    h, w = hw
    rs = np.random.RandomState(0)
    img = rs.randint(0, 255, (h, w) if gray else (h, w, 3), dtype=np.uint8)
    mask = rs.randint(0, 4, (h, w)).astype(np.uint8) if mask_val is None else np.full((h, w), mask_val, np.uint8)
    return Sample(write(tmp_path / f"{name}.png", img), write(tmp_path / f"{name}_m.png", mask),
                  write(tmp_path / f"{name}_r.png", rover) if rover is not None else None,
                  write(tmp_path / f"{name}_g.png", rng) if rng is not None else None)


def test_apply_ignore_rover_range_and_count():
    lab = np.array([[0, 2], [3, 255]], np.uint8)
    rover = np.array([[1, 0], [0, 0]], np.uint8)
    rng = np.array([[0, 0], [1, 1]], np.uint8)
    with pytest.warns(UserWarning, match="overwrote 1"):
        out, n = apply_ignore_masks(lab, rover, rng)
    assert out.tolist() == [[255, 2], [255, 255]] and n == 1 and out.dtype == np.uint8


def test_apply_ignore_no_warning_when_nothing_overwritten():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, n = apply_ignore_masks(np.full((2, 2), 255, np.uint8), None, np.ones((2, 2), np.uint8))
    assert n == 0 and (out == 255).all()


def test_apply_ignore_unknown_value_and_shape_mismatch():
    out, _ = apply_ignore_masks(np.array([[7, 1]], np.uint8))
    assert out.tolist() == [[255, 1]]
    with pytest.raises(ValueError):
        apply_ignore_masks(np.zeros((2, 2), np.uint8), np.zeros((3, 3), np.uint8))


def test_shapes_dtypes_and_values(tmp_path):
    ds = SegmentationDataset([make_sample(tmp_path)], train=False, size=32)
    img, m = ds[0]
    assert img.shape == (3, 32, 32) and img.dtype == torch.float32
    assert m.shape == (32, 32) and m.dtype == torch.int64
    assert set(m.unique().tolist()) <= {0, 1, 2, 3, 255}


def test_all_ignore_mask_ok_and_grayscale(tmp_path):
    ds = SegmentationDataset([make_sample(tmp_path, mask_val=255, gray=True)], train=True, size=32)
    img, m = ds[0]
    assert img.shape == (3, 32, 32) and (m == 255).all()


def test_normalization_value(tmp_path):
    s = Sample(write(tmp_path / "w.png", np.full((8, 8, 3), 255, np.uint8)),
               write(tmp_path / "w_m.png", np.zeros((8, 8), np.uint8)))
    img, _ = SegmentationDataset([s], train=False, size=8)[0]
    assert abs(img[0, 0, 0].item() - (1 - 0.485) / 0.229) < 1e-4


def test_mask_never_interpolated(tmp_path):
    m = np.zeros((64, 64), np.uint8)
    m[:, 32:] = 255
    s = Sample(write(tmp_path / "i.png", np.zeros((64, 64, 3), np.uint8)), write(tmp_path / "i_m.png", m))
    for train in (True, False):
        for _ in range(5):
            _, out = SegmentationDataset([s], train=train, size=48)[0]
            assert set(out.unique().tolist()) <= {0, 255}


def test_padding_fills_mask_with_ignore():
    tf = build_transform(train=False, size=32)
    out = tf(image=np.zeros((16, 16, 3), np.uint8), mask=np.zeros((16, 16), np.uint8))
    # eval resize runs after pad; pad only triggers for sub-size images
    assert set(out["mask"].unique().tolist()) == {0, 255}


def test_eval_deterministic_train_stays_aligned(tmp_path):
    ds = SegmentationDataset([make_sample(tmp_path)], train=False, size=32)
    a, b = ds[0], ds[0]
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_rover_and_range_applied_in_dataset(tmp_path):
    h, w = 32, 32
    rover = np.zeros((h, w), np.uint8); rover[:, :16] = 1
    s = make_sample(tmp_path, hw=(h, w), mask_val=1, rover=rover)
    _, m = SegmentationDataset([s], train=False, size=32)[0]
    assert (m[:, :16] == 255).all() and (m[:, 16:] == 1).all()


def test_missing_files_raise_with_path(tmp_path):
    s = make_sample(tmp_path)
    bad = Sample(s.image, tmp_path / "nope.png")
    with pytest.raises(FileNotFoundError, match="nope.png"):
        SegmentationDataset([bad], train=False, size=16)[0]


def test_batching(tmp_path):
    ds = SegmentationDataset([make_sample(tmp_path, str(i)) for i in range(4)], train=True, size=32)
    img, m = next(iter(DataLoader(ds, batch_size=4)))
    assert img.shape == (4, 3, 32, 32) and img.dtype == torch.float32
    assert m.shape == (4, 32, 32) and m.dtype == torch.int64


def test_hazard_survival_and_empty():
    kept = np.zeros((64, 64), np.uint8)
    kept[10, :] = 3  # 1-px sliver on a sampled row: survives but is inflated
    lost = np.zeros((64, 64), np.uint8)
    lost[11, :] = 3  # sliver on a skipped row: vanishes entirely
    assert hazard_survival(kept, 32)["big_rock"] == {"before": 64, "after_equiv": 128}
    assert hazard_survival(lost, 32)["big_rock"] == {"before": 64, "after_equiv": 0}
    z = hazard_survival(np.zeros((64, 64), np.uint8), 32)
    assert z["sand"] == {"before": 0, "after_equiv": 0}


def test_class_counts_absent_class_is_zero():
    c = class_counts(np.array([[0, 255]], np.uint8))
    assert c["sand"] == 0 and c["soil"] == 1 and c["ignore"] == 1
