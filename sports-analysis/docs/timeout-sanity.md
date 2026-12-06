# Timeout evaluator: sanity check (no tuning)

27 timeout decisions from 2023, sampled with a fixed seed by situation type (not picked for being
famous or favorable), evaluated once with 6,000 simulated games per option and 8 parameter draws
(`scripts/timeout_sanity.py`, results in `docs/timeout_sanity.json`). Expectations were written
**before** looking at results.

| Situation (last 2 min unless noted) | Prior | n | Mean (pts) | Positive | Median 80% width | 80% excludes 0 |
|---|---|---|---|---|---|---|
| Trailing defense stops the clock while the leader runs | positive | 7 | -0.16 | 3/7 | 0.3 | 0/7 |
| Trailing offense calls after an in-bounds play | positive | 7 | +1.08 | 4/7 | 2.6 | 3/7 |
| Timeout after an incomplete pass (clock already stopped) | small negative | 5 | -0.24 | 0/5 | 0.2 | 0/5 |
| Missed: trailing team could have stopped the clock | mostly positive | 8 | -0.11 | 2/8 | 1.5 | 3/8 |

What held: wasted timeouts (clock already stopped) are slightly negative in every case, and a
timeout by a trailing offense with seconds left is worth the most (ATL, 3 s left, down 2: +3.6;
DEN, 17 s left, down 4: +3.0). What did not: defensive timeouts and "missed" timeouts were not
clearly positive; most sit near zero. Many are blowouts or have plenty of time, where a timeout
genuinely matters little, but this is also consistent with the simulator being pessimistic for
trailing teams (a known limit), so these two categories should not be read as findings.

**Resolution.** The two options start from different states, so the pairing between them is weak
and a single decision at 6,000 games has a standard error of about 1 point. One case looked
wrong (CAR, trailing by 6 at 1:53, -1.8); rerun at 40,000 games it is +0.15 and -0.01, i.e. noise.
Do not read single-decision differences under about 2 points at the default sample size, and
note that the parameter interval (8-10 draws) is itself rough: some point estimates fall outside
their own 80% interval.

Verdict: no implausible results; the evaluator reproduces the clear cases and is uninformative
for small differences. This is not validation of timeout strategy, and these decisions stay out
of per-team totals.
