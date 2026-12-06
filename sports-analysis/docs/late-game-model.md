# Late-game model (rules + learned behavior)

Used by the simulator in the last five minutes of each half. Behavior (what coaches do) is
separate from decisions (what is best): the evaluators search over options and compare win
probability, so they do not inherit coaches' choices from this model.

## Rules (hard-coded, tested: `sim/clockrules.py`, `tests/unit/test_clockrules.py`)
- Kneel arithmetic: kneels on downs d..4; each burns ~40 s, or 3 s if the defense takes a timeout
  right after it (at most one per kneel); the 4th-down kneel burns ~2 s; the two-minute warning
  stops the clock for free. With 1st down: the half can be kneeled out from 120 s with 0 opposing
  timeouts, 85 s with 1, 48 s with 2, 11 s with 3. Burn constants are from 2010-2022 kneels.
- A team needs a timeout left to call one; no kneel/spike on 4th down; no play over 50 s of clock.
- Real leaders kneel when the worst-case arithmetic says they cannot finish (defenses rarely use
  every timeout), so the arithmetic enters the learned model as a feature (`kneel_left`) rather
  than a hard mask. Observed P(kneel) if the leader can kneel out: 52% (model 54%); if not: 1.6%
  (model 1.6%).

## Learned behavior (`sim/lategame.py`, one pooled model, trained 2010-2022 on the last 10 minutes of each half, 168k plays)
Boosted trees (depth 3-4, L2, 70-120 rounds), not per-cell pools. Inputs: margin, clock, half,
both timeouts, down, distance, field position, kneel arithmetic. Outputs: call class (run / pass in
bounds, run / pass out of bounds, incomplete, kneel, spike), timeout after the play (none /
offense / defense), clock used (log seconds + resampled residuals). Yards/turnovers/TDs are
resampled from real plays by (class, trailing or not, down, distance, zone).

Holdout 2023 (`docs/late_model_fit.json`): log-loss model vs per-cell table vs prior:
calls 1.183 / 1.280 / 1.486; timeouts 0.257 / 0.372 / 0.472; clock RMSE (log s) 0.32 vs 0.63
(class mean). Clock-stopping share and out-of-bounds share of in-bounds plays are close to
observed by who trails and how late (e.g. leading, 2-5 min: stop 17.4% obs / 18.0% pred).
Sparsity was not a problem: 78k training plays in the last 3 minutes.

Data note: from 2022 the timeout rows are listed after the snap they precede; counts at each snap
are right in every season, so timeouts are labeled from count changes between snaps.

## Late-game validation, 2023, 2,400 states in the last 5 min of either half, 1,000 trials each
Bias of simulated win probability (points; vs WP model is paired and sharp, vs outcome has se ~1):

| group | before: vs WP | after: vs WP | before: vs outcome | after: vs outcome |
|---|---|---|---|---|
| all (RMSE vs WP) | -1.0 (0.050) | -0.7 (0.041) | -1.5 | -1.3 |
| possession team trailing | -1.2 | **-1.9** | -1.7 | -2.4 |
| possession team leading | -0.1 | +0.8 | -1.2 | -0.3 |
| tied | -4.2 | -1.1 | -1.8 | +1.3 |
| trailing, last 2 min | -1.6 | **-2.1** | -3.6 | -4.1 |
| leading, last 2 min | -0.7 | +0.5 | -1.6 | -0.3 |

Brier (sim minus WP model): +0.0033 (se 0.0009) before, +0.0011 (se 0.0007) after.

**Target (<~1 pt for both trailing and leading) is met for leading, NOT for trailing.** Aggregate
accuracy improved, but the trailing team is now 0.7 pt worse than before.

## Limits
- Simulated late windows run ~3 plays longer than real games and clock use is ~10% short, partly
  because simulated margins are narrower (no team strength), giving more close late games.
- Parameter-uncertainty draws refit only yardage pools and clock residuals; call, timeout and
  clock-mean models are held fixed, so uncertainty there is understated.
- Not modeled: onside kicks, penalties, two-point strategy, overtime.
- Per-team shortcoming totals must exclude late-game clock decisions until the trailing target is met.
