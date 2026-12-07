# Backtests (Phase 6)

Everything is trained on earlier seasons than it is scored on. Code: `src/autopsy/backtest.py`,
`scripts/backtest.py` (about 40 minutes), results in `docs/backtests/*.json`.

## 1. Win-probability model, rolling seasons (`rolling_wp.json`)
For each test season T: train on 2010..T-3, select rounds on T-2, calibrate on T-1, score on T against
nflfastR's own WP (paired game bootstrap of the Brier difference, ours minus nflfastR).

| Test season | Brier ours | Brier nflfastR | Difference (95% CI) | Slope ours / nflfastR |
|---|---|---|---|---|
| 2018 (trained 2010-15) | 0.1580 | 0.1547 | +0.0033 (+0.0002, +0.0065) | 1.12 / 1.05 |
| 2019 | 0.1540 | 0.1536 | +0.0003 (-0.0027, +0.0033) | 1.14 / 1.10 |
| 2020 | 0.1602 | 0.1606 | -0.0004 (-0.0035, +0.0028) | 0.93 / 0.99 |
| 2021 | 0.1548 | 0.1561 | -0.0013 (-0.0043, +0.0017) | 1.10 / 1.06 |
| 2022 | 0.1905 | 0.1885 | +0.0020 (-0.0012, +0.0051) | 0.73 / 0.74 |
| 2023 | 0.1595 | 0.1583 | +0.0011 (-0.0019, +0.0041) | 1.08 / 1.09 |

Mean paired difference +0.0008: statistically indistinguishable from nflfastR in five of six seasons;
2018, with the smallest training set, is worse. The calibration-slope target (0.95-1.05) is missed in
most seasons, by **both** models, which points at the evaluation population (ties and tied-game
exclusions, state sampling) rather than this model; 2022 is anomalous for both (slope 0.73).

## 2. Decision layer calibration, 2023 (`decision_calibration.json`)
Does the layer's predicted win probability under the option the team actually chose match what the WP
model says happened? Bias = realized minus predicted (points of win probability), 5,412 decisions.
This tests the outcome models, not the recommendations (which have no ground truth).

| Decision | n | After the row | At the next real snap |
|---|---|---|---|
| Go for it | 812 | +0.27 (se 0.29) | +0.04 (0.29) |
| Punt | 2,237 | +0.30 (0.06) | +0.35 (0.06) |
| Field goal | 992 | +1.47 (0.17) | +0.39 (0.15) |
| Extra point | 1,241 | +1.39 (0.05) | +0.20 (0.04) |
| Two-point try | 130 | +2.53 (0.49) | +0.51 (0.47) |
| All | 5,412 | +0.81 | **+0.28** |

The first measure (value right after the play) showed apparent gaps of 1.4-2.5 points for kicks; I
suspected a definitional cause (after a kick the "state" is the kickoff, before the return, while the
option values include it). The second measure (value at the next real snap) confirms it: every type
is within 0.5 points, and the residual is slightly positive everywhere, i.e. the layer is a touch
pessimistic about the chosen option. Standard errors are not clustered by game.

## 3. Simulator, rolling seasons (`rolling_sim.json`)
For T in 2021-2023 the kernel, late-game, behavior and outcome models are refit on seasons < T, and the
win-probability model is the rolling one from section 1.

| Season | Points per team (real / sim) | Margin SD (real / sim) | Plays per game (real / sim) | RMSE vs WP model (800 states) |
|---|---|---|---|---|
| 2021 | 23.0 / 22.5 | 15.3 / 13.6 | 132.7 / 140.2 | 0.032 |
| 2022 | 22.0 / 22.5 | 12.4 / 13.7 | 132.8 / 139.7 | 0.029 |
| 2023 | 21.9 / 22.5 | 14.4 / 13.6 | 133.5 / 139.5 | 0.030 |

Late-game bias against the WP model (last 5 minutes of either half, 1,200 states, points):

| Season | All | Trailing | Leading | Tied | Trailing, last 2 min |
|---|---|---|---|---|---|
| 2021 | -0.52 | -1.56 | +0.70 | -0.33 | -1.71 |
| 2022 | -0.47 | -1.39 | +0.84 | -0.20 | -1.46 |
| 2023 | -0.66 | -1.76 | +0.64 | -0.53 | -2.21 |

Findings: scoring is within about 0.6 points per team in every season; the trailing-team bias
(-1.4 to -1.8) and leading bias (+0.6 to +0.8) are **stable across three independent seasons**, so
they are structural (most likely the missing penalty behavior), not an artifact of one test year.
New: simulated plays per game are about 6.5 too high (139.5-140.2 vs about 133), up from 134.4 before
the late-game model; the late windows run about 3 plays long per window. Not fixed; listed as a limit.
Margin SD tracks real only on average (real varies 12.4-15.3 by season; simulated is flat at about 13.6,
no team strength).

## 4. Textbook checks
The decision layer's textbook cases are unit-tested against the fitted models
(`tests/unit/test_decisions.py`, marked slow): 4th-and-1 at the opponent's 40 goes; 4th-and-10 on
your own 30 punts; 4th-and-goal at the 1 goes; trailing by 8 with two minutes left and 4th-and-6 at the
opponent's 35 goes; and the go-for-it win probability falls as yards-to-go rise.
We did not re-fetch published 4th-down analyses; qualitative agreement with the published literature
(teams are too conservative on short 4th downs near midfield) is consistent with the model but is not an
independent validation, because the conversion probabilities come from the same data.

## 5. Timeouts, sampled season-level analysis, 2023 (`timeout_season_sample.json`)
150 timeouts that were called and 150 that could have been (last two minutes of a half; trailing team,
clock running after an in-bounds play), fixed seed, 4,000 simulated games per option, Monte Carlo
intervals only (so narrower than the truth). 1,448 called and 1,122 candidate non-calls exist in the
season; this is a 12% sample, not the full season. `scripts/timeout_season_sample.py`.

| Group (call minus no call, points) | n | Mean | Median | Clearly + / clearly - (95%) | Median 95% width |
|---|---|---|---|---|---|
| Called, offense, last 2 min | 55 | +0.19 | +0.01 | 15% / 4% | 3.0 |
| Called, defense, last 2 min | 54 | +0.00 | +0.00 | 7% / 7% | 2.6 |
| Called, defense, 2-5 min | 32 | +0.15 | +0.01 | 6% / 0% | 1.1 |
| Called, offense, 2-5 min | 9 | -0.04 | -0.04 | 0% / 0% | 2.5 |
| **All called** | 150 | **+0.10** | +0.00 | 9% / 4% | 2.4 |
| Not called, offense could have | 85 | -0.05 | +0.00 | 5% / 4% | 3.4 |
| Not called, defense could have | 65 | -0.07 | +0.00 | 2% / 5% | 3.0 |
| **All not called** | 150 | **-0.06** | +0.00 | 3% / 4% | 3.1 |

Reading: a null result. The typical timeout, called or not, is worth about nothing in the simulator, only
9% of called timeouts are clearly beneficial and 3% of missed ones clearly would have been, and 25% of
these states are already near-decided (win probability under 3% or over 97%). Single-decision
intervals (about 2.4-3.4 points wide) are too wide to separate "teams use timeouts about right" from
"the simulator cannot resolve this". It does not show coaches misuse timeouts, and it does not show they
use them well. Not used in any per-team totals.

## 6. Known regression
Simulated plays per game rose from 134.4 (before the late-game model) to about 139.5-140.2, against
about 133 real; the late windows run about 3 plays long each. Not fixed (listed in `docs/limitations.md`).
