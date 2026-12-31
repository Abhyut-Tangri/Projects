import numpy as np
import pytest

from anomaly.data import (
    DataError,
    Label,
    check_intervals,
    load_array,
    load_labels,
    skip_reason,
    split_train,
)


def save(tmp_path, array):
    np.save(tmp_path / "a.npy", array)
    return tmp_path / "a.npy"


@pytest.mark.parametrize(
    "array", [np.zeros((10, 24)), np.full((10, 25), np.nan), np.full((10, 25), np.inf)]
)
def test_bad_arrays_name_the_channel(tmp_path, array):
    with pytest.raises(DataError, match="P-1"):
        load_array(save(tmp_path, array), "P-1", "SMAP")


def test_missing_file_and_good_file(tmp_path):
    with pytest.raises(DataError, match="P-1"):
        load_array(tmp_path / "none.npy", "P-1", "SMAP")
    assert load_array(save(tmp_path, np.zeros((10, 55))), "M-1", "MSL").dtype == np.float32


def test_duplicate_rows_are_merged(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(
        "chan_id,spacecraft,anomaly_sequences,class,num_values\n"
        'P-2,SMAP,"[[5350, 6575]]",[point],8209\n'
        'P-2,SMAP,"[[5300, 6420]]",[point],8209\n'
    )
    assert load_labels(path)["P-2"].intervals == ((5300, 6575),)


def test_interval_outside_data():
    with pytest.raises(DataError, match="P-1"):
        check_intervals("P-1", Label("SMAP", ((5, 10),), ("point",)), 10)


def test_split_has_no_overlap_and_keeps_order():
    series = np.arange(1000)
    fit, val = split_train(series)
    assert np.array_equal(np.concatenate([fit, val]), series)
    assert len(fit) == 800


def test_short_channel_gives_a_reason():
    assert "validation" in skip_reason(np.zeros((1000, 25)), np.zeros((1000, 25)))
    assert skip_reason(np.zeros((2000, 25)), np.zeros((1000, 25))) is None
