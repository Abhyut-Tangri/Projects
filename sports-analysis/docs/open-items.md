# Open items (deferred to Phase 6 backtests unless noted)

- **Season-level timeout analysis.** A 12% sample (300 of 2,570 decisions) was run in Phase 6 and is a null
  result (`docs/backtests.md` section 5); the full season is not run. The evaluator resolves single decisions to about +/-1-2
  points at default settings; timeouts stay out of per-team totals until trailing and leading
  late-game bias are both under ~1 point against the WP model.
- **Trailing-team late-game bias** (about -1.6 points vs the WP model in 2023; trailing by 1-3 is the
  largest cell, -4.6). Leading team is within target (+0.7).
- **Penalties**: tried as a pre-snap event (`docs/simulator.md`, off by default); did not fix the trailing bias or plays per game. Plays erased by penalties are still missing from the pools.
- **Rising two-point rate.** The two-point attempt model under-predicts 2022-23 (6.6% vs 9.6% in 2023).
- **Parameter draws for the late-game boosted models** (call, timeout, clock mean) are not resampled
  (about 4 extra minutes per what-if); late-game intervals are labeled as understated.
- **Team strength / matchups** are not modeled (simulated margin SD about 13.6 vs 14.4 real).
- **Simulated plays per game ~6.5 too high** (139.5 vs ~133); late windows ~3 plays long.
- **Own-half 4th-and-short** go-rate vs coaches is not independently validated (see decision-method).
- Overtime, onside kicks beyond the learned rate, kneel policy conditioned on defensive timeouts.
- Live ESPN recording and cross-source (ESPN vs nflverse) check; NFL rule changes by season.
- **T5.4 (optional LLM narrative)** not started; if built it may cite only computed facts.
