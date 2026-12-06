"""T4.5: parameter uncertainty for the simulator.

The Monte Carlo interval from ``whatif`` says how noisy N simulated games are. It says nothing
about whether the simulator's own parameters could have come out differently from a different
sample of history. This layer draws B parameter sets and re-runs the what-if under each:

- **Kernel and fourth-down policy**: bootstrap over WHOLE GAMES (plays within a game are
  correlated) of the training seasons, then refit the kernel. Covers sampling uncertainty in the
  resampling pools, elapsed-time pools and the empirical league policy.
- **Field-goal success curve**: coefficients drawn from their Laplace posterior.
- **Extra-point rate**: Beta draw.

Not varied (small sample error, documented): punt landing spots, kickoff starts, elapsed-time
medians for special teams. Not covered at all: model misspecification (no team strength, no
penalties/kneels/timeouts), selection bias, and the WP-model-free assumption that league-average
teams play both sides. So even this wider interval is a lower bound on real uncertainty.
"""

from __future__ import annotations

from dataclasses import replace

import duckdb
import numpy as np

from autopsy.analytics.rows import Rows, load_rows
from autopsy.decisions.outcomes import LogisticPosterior, OutcomeModels
from autopsy.sim.kernel import Kernel, fit_kernel
from autopsy.sim.lategame import LateGameModel, refit_pools


def resample_games(r: Rows, rng: np.random.Generator) -> Rows:
    """A bootstrap sample of whole games (with replacement)."""
    games = r.games()
    pick = rng.integers(0, len(games), size=len(games))
    idx = np.concatenate([np.arange(*games[g]) for g in pick])
    lengths = np.array([games[g][1] - games[g][0] for g in pick])
    ends = np.cumsum(lengths)
    fields = {
        k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(r) else v)
        for k, v in r.__dict__.items()
    }
    fields.update(starts=ends - lengths, ends=ends)
    return Rows(**fields)


def draw_params(
    r: Rows,
    om: OutcomeModels,
    rng: np.random.Generator,
    max_season: int,
    late: LateGameModel | None = None,
) -> tuple[Kernel, OutcomeModels, LateGameModel | None]:
    boot = resample_games(r, rng)
    kernel = fit_kernel(boot, max_season=max_season)
    # late-game model: yardage pools and clock-noise residuals are re-estimated on the bootstrap
    # sample; the three boosted call / timeout / clock-mean models are held fixed (refitting
    # them per draw would take minutes), so this part of the uncertainty is understated
    late_b = refit_pools(late, boot, max_season) if late is not None else None
    fg = LogisticPosterior(om.fg.draw(1, rng)[0], om.fg.cov, om.fg.n)
    p_xp = float(rng.beta(1 + om.p_xp * om.n_xp, 1 + (1 - om.p_xp) * om.n_xp))
    return kernel, replace(om, fg=fg, p_xp=p_xp), late_b


def bootstrap_params(
    con: duckdb.DuckDBPyConnection,
    om: OutcomeModels,
    n_draws: int,
    seed: int = 0,
    first: int = 2010,
    last: int = 2022,
    late: LateGameModel | None = None,
) -> list[tuple[Kernel, OutcomeModels, LateGameModel | None]]:
    r = load_rows(con, first, last)
    rng = np.random.default_rng(seed)
    return [draw_params(r, om, rng, last, late) for _ in range(n_draws)]
