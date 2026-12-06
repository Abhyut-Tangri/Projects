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


def toy_late():  # type: ignore[no-untyped-def]
    """A small late-game behavior model fitted on synthetic plays with built-in structure:
    leaders who can kneel the half out mostly kneel; trailing teams in the last minute often spike
    or throw; nobody calls a timeout they do not have."""
    from autopsy.sim.lategame import (
        INCOMPLETE,
        KNEEL,
        PASS_IN,
        PASS_OOB,
        RUN_IN,
        SPIKE,
        LateData,
        fit_late_data,
        late_features,
    )

    rng = np.random.default_rng(3)
    n = 6000
    pdiff = rng.integers(-14, 15, n).astype(float)
    in_half = rng.integers(1, 301, n).astype(float)
    second = rng.random(n) < 0.5
    pto, dto = rng.integers(0, 4, n).astype(float), rng.integers(0, 4, n).astype(float)
    down = rng.integers(1, 5, n).astype(float)
    ytg = rng.integers(1, 12, n).astype(float)
    yl = rng.integers(5, 95, n).astype(float)
    F = late_features(pdiff, in_half, second, pto, dto, down, ytg, yl)
    can = F[:, 8] <= 0
    u = rng.random(n)
    cls = np.where(
        u < 0.45, RUN_IN, np.where(u < 0.75, PASS_IN, np.where(u < 0.9, INCOMPLETE, PASS_OOB))
    )
    cls = np.where((pdiff > 0) & can & (down <= 3) & (rng.random(n) < 0.9), KNEEL, cls)
    cls = np.where((pdiff < 0) & (in_half < 40) & (down <= 3) & (rng.random(n) < 0.3), SPIKE, cls)
    yards = np.where(
        np.isin(cls, (KNEEL, SPIKE, INCOMPLETE)), 0.0, rng.choice([-2.0, 0, 3, 5, 8, 14], n)
    )
    el = np.where(
        np.isin(cls, (INCOMPLETE, SPIKE)), 5.0, np.where(cls == KNEEL, 38.0, 28.0)
    ) + rng.normal(0, 2, n)
    el = np.clip(el, 1.0, 60.0)
    to = np.where(rng.random(n) < 0.08, rng.integers(1, 3, n), 0)
    to = np.where((to == 1) & (pto == 0), 0, np.where((to == 2) & (dto == 0), 0, to))
    el = np.where(to > 0, 5.0 + rng.normal(0, 1, n), el)  # a timeout leaves only the play itself
    el = np.clip(el, 1.0, 60.0)
    d = LateData(
        idx=np.arange(n),
        season=np.full(n, 2020),
        F=F,
        cls=cls.astype(int),
        yards=yards,
        turnover=rng.random(n) < 0.02,
        td=np.zeros(n, dtype=bool),
        posture=(pdiff >= 0).astype(int),
        first_down=yards >= ytg,
        el=el,
        to_lab=to.astype(int),
    )
    return fit_late_data(d, 2022)
