import pytest

from ai4mars.splits import assert_no_overlap, make_splits


def items(n_seq, per, prefix="s"):
    return [(f"{prefix}{i}_{j}", f"{prefix}{i}") for i in range(n_seq) for j in range(per)]


def test_sequences_stay_together_and_no_overlap():
    tr = items(100, 10)
    te = items(10, 5, "t")
    out = make_splits(tr, te, seed=1)
    seq = dict(tr) | dict(te)
    assert_no_overlap(out, seq)
    val_seqs = {seq[k] for k in out["val"]}
    train_seqs = {seq[k] for k in out["train"]}
    assert not val_seqs & train_seqs
    assert len(out["train"]) + len(out["val"]) == 1000
    assert abs(len(out["val"]) / 1000 - 0.15) <= 0.03


def test_test_unchanged_and_overlapping_train_dropped():
    tr = items(50, 4) + [("x_0", "t0"), ("x_1", "t0")]
    te = items(3, 2, "t")
    out = make_splits(tr, te, tolerance=0.05)
    assert out["test"] == sorted(k for k, _ in te)
    assert out["dropped"] == ["x_0", "x_1"]
    assert "x_0" not in out["train"] + out["val"]


def test_deterministic_and_seed_changes_assignment():
    tr, te = items(100, 3), items(5, 2, "t")
    assert make_splits(tr, te, seed=7) == make_splits(tr, te, seed=7)
    assert make_splits(tr, te, seed=7)["val"] != make_splits(tr, te, seed=8)["val"]


def test_all_train_overlaps_test_errors():
    with pytest.raises(ValueError, match="no train data"):
        make_splits([("a", "s")], [("b", "s")])


def test_one_huge_group_fails_tolerance_loudly():
    tr = [("big_%d" % i, "big") for i in range(900)] + items(10, 10)
    with pytest.raises(ValueError, match="val fraction"):
        make_splits(tr, [], tolerance=0.01)


def test_empty_inputs():
    assert make_splits([], []) == {"train": [], "val": [], "test": [], "dropped": []}
