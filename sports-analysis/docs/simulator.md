# Counterfactual simulator (T4.1-T4.5)

Code: `src/autopsy/sim/{kernel,game,validate,whatif}.py`. Fit: `autopsy fit-kernel` (seasons <= 2022). Check: `autopsy validate-sim` (writes `docs/sim_validation.json`). Use: `autopsy whatif nfl:2023_01_DET_KC --play 115 --decision go` (about 30 s, most of it refitting the 30 bootstrap parameter sets; `--param-draws 0` skips them and runs in seconds).

## How it works
- **Kernel (T4.1).** Scrimmage plays are *resampled from history*: given (down, yards-to-go bucket, field zone, clock mode) we draw a real play and take its net yards, seconds elapsed to the next snap, whether it was a turnover and whether it was a touchdown. This keeps the real mix of runs, passes, sacks and big plays. Clock mode separates "late in a half and behind" and "late and ahead" (last 5 minutes), so trailing teams hurry and leading teams grind. Sparse cells (< 100 plays) fall back to coarser cells. 427k plays from 2010-2022; plays whose gap to the next snap exceeds 300 s are dropped (timeouts, injuries, reviews are kept up to that).
- **Fourth-down behavior.** After the forced first decision, the simulated teams make 4th-down choices from the *empirical league policy* for the same cell (share who went / punted / kicked). So a what-if changes one decision and the rest of the game plays out the way teams typically behave.
- **Special teams** come from the same fitted pieces as the decision layer (punt landing spots, kickoff starts, field-goal success curve, extra-point rate, elapsed-time medians). Touchdowns are 6 + an extra point at the empirical rate; no two-point tries.
- **Simulator (T4.2).** All trials advance together as NumPy arrays (about 20,000 full games per second of wall-clock on one core). Halftime hands the ball to the second-half receiver. Games end at 0:00 in regulation; ties count 0.5, as in the win-probability model. Same seed => same output.
- **What-if (T4.4).** The alternative and the team's actual choice are simulated from the same state with the *same seed* (common random numbers). Choosing what the team really did returns exactly 0, and the paired bootstrap interval for the difference is tighter than two independent runs. Output: win probability for each option, the difference with 80% and 95% intervals, P(alternative better), the parameter-uncertainty interval (below), and what really happened. Default is 20,000 games per option; 5,000 turned out too few (see the toss-up note).

## Parameter uncertainty (T4.5)
The Monte Carlo interval only says how noisy N simulated games are. `autopsy whatif` (default `--param-draws 30`) also re-runs the what-if under 30 alternative parameter sets and reports the spread of the difference across them (`sim/uncertainty.py`):
- **Kernel and 4th-down policy:** bootstrap over whole games of the 2010-2022 training seasons, refit each time.
- **Field-goal success curve:** coefficients drawn from their Laplace posterior. **Extra-point rate:** Beta draw.
- Held fixed (small sample error): punt landing spots, kickoff starts, special-teams elapsed-time medians.

Each draw runs 8,000 games per option; the quoted parameter interval is the percentile range of the 30 per-draw differences, so it includes Monte Carlo noise at that size and is slightly conservative. `parameter sd` removes that noise estimate and isolates the parameter effect: about **0.9 points** in the DET example, about 0 where the Monte Carlo noise dominates.

Example (DET, 4th & 3 at the KC 40, tied, 20:56 left; they punted):
- Go vs punt: +5.3 points (Monte Carlo 95% [+4.4, +6.2]); with parameters +4.7 [+2.8, +6.7], better in 30 of 30 draws.
- Field goal vs punt: +0.2 (Monte Carlo [-0.7, +1.1]); with parameters +0.8 [-0.6, +1.8]. A toss-up.

**Toss-up note.** At 5,000 games the field-goal-vs-punt difference came out -1.5 points with "P(alternative better) 5%"; at 100,000 games it is +0.5 +- 0.2. A difference near zero makes P(alternative better) swing with the noise, so **do not read that percentage, or any difference under about 2 points, as meaningful**; look at whether the interval excludes zero by a margin.

Even the wider interval is a lower bound on the real uncertainty: it excludes model misspecification (no team strength, penalties, kneels, timeouts), selection bias, and anything in "What this does not cover" below.

## Validation on 2023 (never seen by the kernel)
From `docs/sim_validation.json` (800 real game states, 1,000 simulated games each; 20,000 full games from kickoff):

| Check | Simulator | Reference |
|---|---|---|
| Points per team | 21.7 | 21.9 (real 2023) |
| Total points per game | 43.4 | 43.8 |
| Spread (sd) of total points | 12.4 | 13.7 |
| Spread (sd) of final margin | 13.8 | 14.4 |
| Plays per game (run, pass, punt, field goal; no penalties) | 135.0 | 133.5 |
| Win prob vs the WP model: correlation | 0.993 | |
| bias (sim minus WP model) | -0.006 | |
| RMSE | 0.037 | |
| Brier on actual outcomes | 0.1570 | WP model 0.1559 (difference +0.0011, se 0.0011) |

By game phase, RMSE against the WP model: first half 0.031, third quarter 0.026, fourth quarter before the last 5 minutes 0.041, **last 5 minutes 0.069** (bias -0.013).

**Reading this honestly.**
- Scoring level and spread are close (total points within 1%). Win probabilities track the WP model well, and the simulator is statistically indistinguishable from it as a predictor on this sample (Brier difference is one standard error).
- **Plays-per-game gap: investigated and mostly an error in my first comparison.** The first validation reported 138 simulated vs 122 real plays per game (+13%). The "real" figure left out punts and field goals (the query filtered on `kind = 'scrimmage'`), while the simulator counts them; on the same definition real 2023 games have 133.5. The remaining gap was 138 vs 133.5 (+3.6%), traced to the kernel dropping plays whose gap to the next snap was over 60 s (1.7% of plays, but they carry long stoppages: timeouts, injuries, reviews). Keeping gaps up to 300 s brings it to 135.0 (+1.1%) and total points from 44.7 to 43.4 (real 43.8). Real clock per game, 2021-2023: run plays 1,709 s (33.6 s each), pass plays 1,560 s (22.0 s each), penalty-only plays 96 s, timeouts 63 s, kneels 38 s, punts 67 s, field goals 14 s, kickoffs 17 s. The kernel absorbs penalty and timeout time into the play before them; it has no kneels, so a leading team cannot kill the clock that way.
- **The last five minutes are still the weakest region (RMSE 0.069)**, and the gap fix did not change that, so it is not a clock-budget problem. Kneels, spikes, timeouts and two-minute-drill play-calling are not modeled. Late-game what-ifs deserve the least trust. T3.4 depends on fixing this.
- The WP model's calibration slope (1.076) is inherited by the comparison against it.

## Cross-check against the decision layer (2023, 400 random 4th-down decisions)
The simulator values options by playing games out; the decision layer values them with the WP model on sampled next states. The two share the conversion source (history) but not the valuation, so agreement is informative and disagreement is a warning.
Run twice, before and after the kernel fix above (same 400 decisions, 1,500 games per option), so the spread between runs shows how noisy this check is:
- Same best option in **69-73%** of decisions.
- For the 41 decisions in this sample the decision layer calls a *clear mistake*: the simulator agrees the alternative is better in **66-73%**, and by at least the 1.5-point margin in **49-51%**.
- Mean best-vs-actual gap: **0.15-0.24 points** in the simulator vs **0.48 points** in the decision layer. The decision-layer costs look, if anything, overstated, consistent with calling them upper bounds. (Simulation noise per decision is about +-1 point at 1,500 trials, so the gap correlation of 0.15-0.20 is mostly noise and should not be over-read.)
- Own-half 4th & 2 or shorter (n = 24): best option is "go" in 79-83% of simulator runs vs 88% in the decision layer. The simulator does not contradict a high go-rate there, **but it shares the conversion source, so this is not independent validation of it.**

## What this does not cover (read before quoting a what-if)
- Intervals reflect Monte Carlo noise and (with `--param-draws`) sampling uncertainty in the fitted parameters. They are still too narrow for the reasons below.
- No team strength or matchups, personnel, weather, injuries; league-average offenses and defenses on both sides.
- Penalties, kneels, spikes, timeouts, two-point tries, and overtime are not modeled. Defensive and special-teams touchdowns are only partially handled.
- A what-if changes one decision and then assumes typical behavior; a team that goes for it may also change what it does later.
- Selection bias in the historical 4th-down plays carries into both the kernel and the decision layer.
- Win probability for the alternative is an estimate from a simulator that is weakest near the end of games; do not read differences under about 2 points as meaningful.
