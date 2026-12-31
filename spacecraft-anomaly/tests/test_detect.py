import itertools

import numpy as np

from anomaly.detect import dynamic_flags, fixed_flags, runs, smooth


def signal():
    rng = np.random.default_rng(0)
    actual = np.sin(np.arange(3000) / 20)
    predicted = actual + rng.normal(0, 0.01, len(actual))
    return predicted, actual


def test_spike_is_flagged():
    predicted, actual = signal()
    actual = actual.copy()
    actual[2000:2010] += 2.0
    flags = dynamic_flags(predicted, actual)
    assert any(s <= 2009 and e >= 2000 for s, e, _ in flags)
    assert flags == sorted(flags)
    assert all(a[1] < b[0] for a, b in itertools.pairwise(flags))


def test_zero_error_flags_nothing():
    actual = np.sin(np.arange(3000) / 20)
    assert dynamic_flags(actual, actual) == []
    assert fixed_flags(actual, actual, actual[:300], actual[:300]) == []


def test_helpers():
    assert runs(np.array([1, 1, 0, 1], dtype=bool)) == [(0, 1), (3, 3)]
    np.testing.assert_allclose(smooth(np.array([1.0, 2.0]), span=3), [1.0, 5 / 3])
