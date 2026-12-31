import numpy as np

from anomaly.inject import drift, spike


def test_injection_changes_only_its_interval():
    clean = np.zeros((400, 25), dtype=np.float32)
    for fault in (spike, drift):
        out, (start, end) = fault(clean)
        assert not out[:start].any() and not out[end + 1:].any()
        assert out[start:end + 1, 0].max() == 0.5
        assert not out[:, 1:].any() and not clean.any()
