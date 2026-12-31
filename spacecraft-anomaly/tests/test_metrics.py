import numpy as np

from anomaly.baselines import random_flags
from anomaly.metrics import count, summarise


def test_no_flags():
    s = summarise(count([], [(10, 19)], ["point"], 100))
    assert s["precision"] is None
    assert s["recall"] == 0 and s["f1"] == 0


def test_flag_everything_is_exposed():
    s = summarise(count([(0, 999)], [(10, 19)], ["point"], 1000))
    assert s["recall"] == 1 and s["flagged_fraction"] == 1
    assert s["point_f1"] < 0.05


def test_false_alarm_and_class_recall():
    c = count([(0, 4), (50, 60)], [(55, 70), (90, 95)], ["point", "contextual"], 100)
    s = summarise(c)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
    assert s["recall_point"] == 1 and s["recall_contextual"] == 0


def test_random_flags_keep_lengths():
    out = random_flags([(0, 9, 0), (20, 24, 0)], 100, np.random.default_rng(1))
    assert sorted(e - s + 1 for s, e, _ in out) == [5, 10]
    assert out[0][1] < out[1][0] and out[-1][1] < 100
