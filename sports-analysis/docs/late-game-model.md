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

## Late-game validation (paired comparison with the WP model)
2,400 real states from the last 5 minutes of either half, 1,000 simulated games each. The
simulator's win probability is compared with the win-probability model's on the same state
(paired, so sampling noise is ~0.1 point). **Comparisons against realized outcomes are not used for
bias claims**: states are sampled ~8 per game and are correlated, so outcome-based standard errors
are far too small (on the 2022 states the WP model itself is ~5 points off realized outcomes for
trailing teams). Bias = simulator minus WP model, in win-probability points; RMSE in brackets.

| 2023 | before the late model | pooled late model | **final** (+ timeout fix, onside kicks, two-point tries) |
|---|---|---|---|
| all states | -0.99 (0.050) | -0.75 (0.041) | **-0.64 (0.039)** |
| possession team trailing | -1.23 | -1.92 | **-1.63** |
| possession team leading | -0.09 | +0.82 | **+0.67** |
| tied | -4.19 | -1.06 | **-0.74** |
| trailing, last 2 min | -1.63 | -2.12 | **-1.92** |
| leading, last 2 min | -0.75 | +0.49 | **+0.44** |
| Brier, sim minus WP model | +0.0033 | +0.0011 | **+0.0014** |

Process: diagnosis and the choice of onside kicks and two-point tries were made on a tuning split
(models fit through 2021, scored on 2022), once; 2023 was run once at the end.
Tuning split (2022): trailing -1.58 -> -1.34, leading +0.66 -> +0.47, tied -0.30 -> +0.03; trailing
down 4-8 improved -1.5 -> -0.9; down 17+ barely moved (-0.89 -> -0.83); down 1-3 did not move.

**Target (under ~1 point for trailing and leading) is met for leading and tied, NOT for trailing
(-1.6).** Accepted as a documented limit; penalties were deliberately not added.
The largest single cell is trailing by 1-3 (2023: simulated 40.7% vs WP 45.3%, -4.6; 2022: -2.6).
Trailing down 17+: simulated 1.5% vs WP 2.4%.

## Onside kicks and two-point tries (`sim/behavior.py`)
Learned behavior, fit on all history through the training season; not decision rules.
- Two-point: P(go for two | scorer's margin after the TD, clock, half, timeouts), boosted classifier;
  conversion rate = league two-point rate. 2023 holdout: observed rate 9.6% vs predicted 6.6%
  (attempts keep rising; sensible by situation, e.g. 83% observed vs 69% predicted when a
  conversion ties the game).
- Onside: P(attempt | receiver's margin, clock, half, timeouts) in the last ten minutes of a half;
  recovery 11.2% (82 of 731 attempts, 2010-2022; the 2022-23 sample is 5.6% on 54, too small to
  tell). 2023 holdout: 42 attempts observed vs 48.2 predicted.

## Limits
- Simulated late windows run ~3 plays longer than real games and clock use is ~10% short, partly
  because simulated margins are narrower (no team strength), giving more close late games.
- Parameter-uncertainty draws refit only yardage pools and clock residuals; call, timeout and
  clock-mean models are held fixed, so uncertainty there is understated.
- Not modeled: **penalties** (about 8.5 accepted per game are excluded from the play pools; they
  plausibly help trailing offenses and are the leading suspect for the remaining trailing bias),
  overtime, team strength (simulated margin SD ~13.6 vs ~14.4 real).
- Per-team shortcoming totals must exclude late-game clock decisions until the trailing target is met.

## Timeout evaluator (`sim/timeouts.py`, `autopsy timeouts <game_id>`)
For each timeout called in the last five minutes of a half (and with `--missed`, timeouts the
trailing team could have called in the last two minutes): simulate calling it vs letting the clock
run from the same post-play state. The clock a timeout saves is drawn per game from the learned
clock model. Output: call minus no-call in win-probability points with interval. Labeled LOW
CONFIDENCE under 3 minutes; intervals understate uncertainty (call/timeout/clock models are not
resampled); **excluded from per-team shortcoming totals** (never written to `decision_evals`)
until trailing and leading bias are both under ~1 point.

## Diagnosis of the trailing-team bias (tuning split: models fit through 2021, scored on 2022)
2023 is not used for any of this; it stays the final check.

1. **State mix.** Simulated late windows (full games from kickoff) vs real 2023 late-window snaps:
   close states are NOT over-produced (|margin| <= 8: 56% of simulated plays vs 60% real);
   time-left, down, distance and field-position mixes agree within ~3 points. Team strength was
   therefore not added: the condition for it (too many close late states) is not met.
2. **One state-mix defect found and fixed:** the kernel never spent timeouts before the last five
   minutes, so simulated windows started with too many (offense had 0-1 timeouts in 20% of
   simulated late plays vs 29% real). Timeout use is now learned from count changes in every
   mode, charged to the team that called it.
3. **After that fix the bias remains** (2022, vs WP model, paired): trailing -1.6, leading +0.7,
   tied -0.3, all 2,400 states +/- 0.1 (sim noise; the systematic part is larger because states
   within a game are correlated). It has the same sign in every deficit x time cell, and is
   largest in relative terms at long odds (down 17+: simulated 1.3% vs WP 2.1%).
4. **Not the clock:** simulated clock use by group matches real within ~1 s on the 2023 holdout
   (trailing last 2 min 12.4 s vs 12.0 s). **Not per-play outcomes:** first-down, yards, touchdown
   and turnover rates drawn from the late model on real 2022 trailing states match real within
   noise (e.g. trailing, last 2 min: first-down 30.5% vs 31.0%, TD 5.3% vs 5.3%, turnover 3.0% vs
   3.5%). The remaining suspects are whole behaviors the simulator does not have.
5. **Outcome comparisons are noisier than first reported.** States are sampled ~8 per game, so
   they are correlated and the standard errors in the table above are too small. On the 2022
   states the WP model itself is ~5 points off the realized outcomes for trailing teams. Quote
   the paired comparison with the WP model, not the outcome comparison.

Not modeled and plausibly responsible (counts from the database): onside kicks (~50 a season, most in
the last 5 minutes, recovered 15% of the time), two-point strategy (~50 a season in the last
5 minutes; the simulator always kicks the extra point), and accepted penalties (~8.5 a game,
excluded from the play pools). All of them help the trailing team.

## Kneel censoring fix (plays-per-game investigation)
Like-for-like (counting kneels and spikes, which the simulator counts), real 2023 games have 135.3 plays, not 133.5, so the plays gap was 4.2, not 6.5: 2.8 late (last 5 minutes of each half) and 1.5 earlier. From real 4th-quarter states the simulator plays 1.5-2.3 extra plays, about 0.6 of them kneels.

Cause found: kneels that ended a half have no next snap, so the timeout and clock models were trained only on kneels the defense stopped with a timeout. The simulator then gave leaders' kneels a timeout 31% of the time (real: about 4-7%) and too little clock. Fix (`build_late_data`): a kneel with no later snap and 45 s or less left ran the clock out, so it is labeled no timeout, clock used = clock left. After refitting, timeouts after kneels are 7% (real 4%), and from real states the extra plays shrink from +1.36 to +0.94 (leading) and +0.99 to +0.56 (trailing). Full-game plays 139.5 to 139.0; trailing bias -1.76 to -1.66, leading +0.64 to +0.70 (2023). A modest gain.

Still open: simulated kneels run about 0.4 per state above real (1.9 vs 1.3 per game), in-bounds passes about +0.2-0.4 per late state, and 1.5 extra plays per game outside the late windows. Run `autopsy fit-late` to refit the saved model.
