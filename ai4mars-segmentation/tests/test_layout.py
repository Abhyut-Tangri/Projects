import warnings

import pytest

from ai4mars.layout import build_samples, sample_for


def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_train_and_test_paths(tmp_path):
    r = tmp_path / "ai4mars-dataset-merged-0.6" / "msl" / "ncam"
    k = "NLA_1EDR_F0000001NCAM00001M1"
    touch(r / "images" / "rng-30m" / "NLA_1RNG_F0000001NCAM00001M1.png")
    tr = sample_for(k, "train", tmp_path, tmp_path / "cons")
    assert tr.mask == tmp_path / "cons" / f"{k}.png"
    assert tr.image.name == f"{k}.JPG" and tr.rover.name == "NLA_1MXY_F0000001NCAM00001M1.png"
    assert tr.range.name == "NLA_1RNG_F0000001NCAM00001M1.png"
    te = sample_for(k, "test", tmp_path, tmp_path / "cons", "min3")
    assert te.mask.parent.name == "masked-gold-min3-100agree" and te.mask.name == f"{k}_merged.png"


def test_missing_range_mask_warns_and_is_none(tmp_path):
    with pytest.warns(UserWarning, match="no range mask"):
        s = sample_for("NLA_1EDR_F0000001NCAM00001M1", "val", tmp_path, tmp_path)
    assert s.range is None


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        sample_for("k", "test", tmp_path, tmp_path, "min9")
    with pytest.raises(ValueError):
        sample_for("k", "nope", tmp_path, tmp_path)


def test_build_samples_filters_by_split(tmp_path):
    man = [{"key": "A_EDR_1", "split": "train"}, {"key": "B_EDR_2", "split": "val"}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(build_samples(man, "train", tmp_path, tmp_path)) == 1
