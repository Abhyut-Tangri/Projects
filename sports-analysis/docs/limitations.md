# Known limitations (read before quoting a number)

**What the numbers are.** Win-probability (WP) values come from a fitted model; what-if and
timeout values come from a simulator. Intervals cover fitted-parameter and sampling noise only. They do
**not** cover WP-model error, matchup and team strength, penalties, injuries, weather, or how a
different decision would change the opponent's play calling. Treat them as a lower bound.

## Win-probability model (`docs/model-card.md`)
- Calibration slope misses the 0.95-1.05 target (2023: 1.076). Rolling backtest 2018-2023: slope above
  1.05 in most seasons for our model **and** for nflfastR's (e.g. 1.12/1.14/1.10/1.08 vs 1.05/1.10/1.06/1.09),
  so it is not specific to this model. 2022 is an unusual season for both (slope 0.73 vs 0.74).
- Brier vs nflfastR: mean paired gap +0.0008 over six rolling seasons; only 2018 (smallest training
  set) is significantly worse.

## Decision layer (`docs/decision-method.md`)
- Own-half 4th-and-short: the model's go-rate far exceeds coaches' (91% vs 34%). Not independently
  validated; per-team costs are upper bounds.
- Conversion probabilities are shrunk toward the 3rd-down rate; selection bias in who goes for it
  remains.

## Simulator (`docs/simulator.md`, `docs/late-game-model.md`)
- Late game (last 5 minutes of a half) is the weakest region. Against the WP model on 2023 states:
  trailing team -1.6 points (too pessimistic), leading +0.7, tied -0.7. Trailing by 1-3 is the largest
  cell (-4.6). Target was under 1 point; **met for leading, not for trailing.**
- **Plays per game are about 6.5 too high** (139.5-140.2 simulated vs about 133 real, 2021-2023
  backtest), a regression from the late-game model (134.4 before it); the late windows run ~3 plays long.
  Trailing and leading bias are stable across 2021-2023 (-1.4 to -1.8 and +0.6 to +0.8): structural, not one season.
- Not modeled: **penalties** (leading suspect for the trailing bias), team strength and matchups
  (simulated margin SD about 13.6 vs 14.4 real), overtime, injuries.
- Onside kicks and two-point tries are learned behavior; the two-point attempt rate is under-predicted
  for 2022-23 (6.6% vs 9.6% in 2023).
- Parameter-uncertainty draws refit the kernel, field-goal and extra-point models, and the late-game
  yardage pools; they do **not** resample the late-game call, timeout and clock models, so late-game
  intervals are labeled understated. Decisions under 3 minutes are labeled LOW CONFIDENCE.

## Timeouts
- A sampled 2023 season-level analysis (300 decisions) is a null result: the typical timeout is worth
  about 0 and single-decision intervals are 2.4-3.4 points wide (`docs/backtests.md`).
- Resolves a single decision to about +/-1-2 points at the default sample size; do not read smaller
  differences. Sanity check on 27 decisions: clear cases come out sensibly, others are near zero
  (`docs/timeout-sanity.md`). Excluded from per-team shortcoming totals until trailing and leading
  late-game bias are both under ~1 point.

## Data
- ESPN live data lacks timeouts (assumed 3) and EPA/WP; historical data is nflverse. Live recording and
  an ESPN-vs-nflverse cross-check are still open. NFL rule changes by season (e.g. kickoff rules) are
  not modeled. See `docs/open-items.md`.
