"""Small synthetic models shared by decision tests (fast, deterministic, offline)."""

import numpy as np

from autopsy.decisions.outcomes import LogisticPosterior, OutcomeModels


class ToyWP:
    """Possession-team WP: logistic in lead with a small bonus for field position."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        scale = 0.05 + 0.4 * (1 - X[:, 1] / 3600)
        z = scale * X[:, 0] + (100 - X[:, 4]) / 100 * 0.5
        return np.clip(1 / (1 + np.exp(-z)), 1e-4, 1 - 1e-4)


def toy_models() -> OutcomeModels:
    # conv: logit = 1.0 - 0.8*log(ytg) - 0.5*yl/100 ; fg: logit = 1.6 - 0.9 z - 0.1 z^2
    conv = LogisticPosterior(np.array([1.0, -0.8, -0.5, 0.0]), np.eye(4) * 1e-4, 1000)
    fg = LogisticPosterior(np.array([1.6, -0.9, -0.1]), np.eye(3) * 1e-4, 1000)
    rng = np.random.default_rng(0)
    return OutcomeModels(
        conv=conv,
        fg=fg,
        p_xp=0.94,
        n_xp=1000,
        p_two=0.48,
        n_two=500,
        succ_yards={b: rng.integers(b, b + 12, 300).astype(float) for b in range(1, 9)},
        fail_yards={b: rng.integers(-3, b, 300).astype(float) for b in range(1, 9)},
        punt_start=rng.uniform(30, 100, 2000),
        punt_opp_yl=rng.uniform(60, 95, 2000),
        kick_opp_yl=rng.choice([75.0, 70.0, 80.0], 500),
        cell_n4={},
        cell_p3={},
        elapsed={
            ("go_conv",): 30.0,
            ("go_td",): 8.0,
            ("go_fail",): 6.0,
            ("punt",): 9.0,
            ("fg_made",): 6.0,
            ("fg_miss",): 5.0,
        },
    )


def toy_kernel():  # type: ignore[no-untyped-def]
    """A tiny hand-made kernel: one pool of plays shared by every situation."""
    from autopsy.sim.kernel import N_DOWN, N_MODE, N_YTG, N_ZONE, Kernel

    rng = np.random.default_rng(1)
    m = 600
    yards = rng.choice([-4.0, 0.0, 2.0, 4.0, 6.0, 9.0, 15.0, 30.0], size=m)
    n_fine = N_DOWN * N_YTG * N_ZONE * N_MODE
    policy = np.zeros((N_YTG, N_ZONE, N_MODE, 3))
    policy[:, :, :, 1] = 1.0  # punt
    policy[:, :3, :, :] = [0.3, 0.0, 0.7]  # near the goal line: kick or go
    return Kernel(
        start=np.zeros(n_fine, dtype="int64"),
        length=np.full(n_fine, m, dtype="int64"),
        pool=np.arange(m),
        yards=yards,
        elapsed=rng.uniform(20, 40, m),
        turnover=rng.random(m) < 0.03,
        td=np.zeros(m, dtype=bool),
        policy=policy,
    )
