import numpy as np
import torch

from anomaly.model import predict, train

torch.set_num_threads(1)


def series(constant=False):
    out = np.zeros((300, 25), dtype=np.float32)
    if not constant:
        out[:, 0] = np.sin(np.arange(300) / 10)
    return out


def test_same_seed_same_predictions():
    data = series()
    runs = [predict(train(data, data, seed=3, epochs=1), data) for _ in range(2)]
    np.testing.assert_allclose(runs[0], runs[1], rtol=1e-6)
    assert len(runs[0]) == 50


def test_constant_channel_has_no_nan():
    data = series(constant=True)
    assert np.isfinite(predict(train(data, data, seed=0, epochs=1), data)).all()
