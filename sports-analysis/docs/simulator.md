# Counterfactual simulator (T4.1-T4.5)

Code: `src/autopsy/sim/{kernel,game,validate,whatif}.py`. Fit: `autopsy fit-kernel` (seasons <= 2022). Check: `autopsy validate-sim` (writes `docs/sim_validation.json`). Use: `autopsy whatif nfl:2023_01_DET_KC --play 115 --decision go` (about 30 s, most of it refitting the 30 bootstrap parameter sets; `--param-draws 0` skips them and runs in seconds).

## How it works
- **Kernel (T4.1).** Scrimmage plays are *resampled from history*: given (down, yards-to-go bucket, field zone, clock mode) we draw a real play and take its net yards, seconds elapsed to the next snap, whether it was a turnover and whether it was a touchdown. This keeps the real mix of runs, passes, sacks and big plays. Clock mode separates the last 5 minutes of a half by who is ahead, whether the trailing team still has a timeout, and the final two minutes (8 late modes + normal), so trailing teams hurry and leading teams grind. Sparse cells (< 100 plays) fall back to coarser cells **within the same mode** (zone, then yards-to-go, are dropped before the mode is). QB kneels by the leading team are an empirical policy (P(kneel) by down, time left and lead) with their own clock pool; the simulator tracks both teams' timeouts and spends one when a pooled play shows a timeout was charged between snaps. 427k plays from 2010-2022; plays whose gap to the next snap exceeds 300 s are dropped (timeouts, injuries, reviews are kept up to that).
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
| Points per team | 21.9 | 21.9 (real 2023) |
| Total points per game | 43.9 | 43.8 |
| Spread (sd) of total points | 12.6 | 13.7 |
| Spread (sd) of final margin | 13.3 | 14.4 |
| Plays per game (run, pass, punt, field goal; no penalties) | 134.4 | 133.5 |
| Win prob vs the WP model: correlation | 0.994 | |
| bias (sim minus WP model) | -0.004 | |
| RMSE | 0.035 | |
| Brier on actual outcomes | 0.1575 | WP model 0.1559 (difference +0.0016, se 0.0011) |

By game phase, RMSE against the WP model: first half 0.032, third quarter 0.024, fourth quarter before the last 5 minutes 0.037, **last 5 minutes 0.057** (bias -0.007).

**Reading this honestly.**
- Scoring level is right, and win probabilities track the WP model closely; as a predictor of outcomes the simulator is within about 1.5 standard errors of it.
- **Outcome spread is too narrow**: margin sd 13.3 vs 14.4 real (-8%), total-points sd 12.6 vs 13.7. Games come out too similar to each other (no team strength or matchups, see below), which makes blowouts and comebacks both a little too rare.
- Plays per game: the first validation reported a 13% gap; that was an error in my comparison (punts and field goals were missing from the "real" count). Real and simulated counts now agree within 1%.
- **Last five minutes of a half remain the weakest region** (RMSE 0.057). On 900 late-game states from 2023 only (a fresh random draw), the simulator's Brier is 0.0714 vs 0.0688 for the WP model (difference +0.0026, se 0.0016): close, but a hint it is still a little worse. It is still slightly too pessimistic for the trailing team (about -2 points of win probability) and slightly too optimistic for the leading team (+1.5).

## Late-game modeling (kneels, timeouts, clock modes): what was tried
The last five minutes were the largest error, so this was worked through step by step on a sample of 600 late states from 2022-23 (note: 2022 is in the kernel's training seasons, so these numbers are optimistic; the 2023-only check above is the clean one). Brier of the simulator minus the WP model (smaller is better; se about 0.0025):
| Step | Difference |
|---|---|
| Before (no kneels, no timeouts) | +0.0062 |
| Add QB kneels | no change in the last-5-minutes RMSE (0.069 -> 0.070) |
| Track timeouts and condition the clock pools on them | +0.0061 (no change) |
| **Fix a kernel bug: sparse late-game cells fell back to the normal-tempo pool**, so hurry-up tempo mostly did not apply | +0.0035 |
| Split the final two minutes into their own modes | +0.0006 |

The bug is worth noting: modes were added in the first kernel version, but because late-game cells are thin, most of them silently used the normal pool; only checking *where* the error was (trailing teams with the ball in the last two minutes: simulated 22% vs 39% actual) exposed it. Kneels and timeouts are modeled and tested but, on this evidence, were not what limited accuracy.

Remaining late-game limitations:
- **Leading team, final two minutes, defense out of timeouts**: the clock pool is thin and biased toward short plays (plays after which the game ends are not in the pool), so burning the clock depends mostly on the kneel policy.
- The kneel policy ignores how many timeouts the defense has, onside kicks, two-point decisions, spikes and the deliberate-delay-of-game / out-of-bounds choices are not modeled.
- Treat what-ifs with under about 3 minutes left as the least reliable.

## Cross-check against the decision layer (2023, 400 random 4th-down decisions)
The simulator values options by playing games out; the decision layer values them with the WP model on sampled next states. The two share the conversion source (history) but not the valuation, so agreement is informative and disagreement is a warning.
Run three times as the kernel changed (same 400 decisions, 1,500 games per option), so the spread between runs shows how noisy this check is:
- Same best option in **66-73%** of decisions.
- For the 41 decisions in this sample the decision layer calls a *clear mistake*: the simulator agrees the alternative is better in **66-78%**, and by at least the 1.5-point margin in **49-61%**.
- Mean best-vs-actual gap: **0.15-0.25 points** in the simulator vs **0.48 points** in the decision layer. The decision-layer costs look, if anything, overstated, consistent with calling them upper bounds. (Simulation noise per decision is about +-1 point at 1,500 trials, so the gap correlation of 0.15-0.29 is mostly noise and should not be over-read.)
- Own-half 4th & 2 or shorter (n = 24): best option is "go" in 79-92% of simulator runs vs 88% in the decision layer. The simulator does not contradict a high go-rate there, **but it shares the conversion source, so this is not independent validation of it.**

## What this does not cover (read before quoting a what-if)
- Intervals reflect Monte Carlo noise and (with `--param-draws`) sampling uncertainty in the fitted parameters. They are still too narrow for the reasons below.
- No team strength or matchups, personnel, weather, injuries; league-average offenses and defenses on both sides.
- Penalties, spikes, two-point tries, onside kicks and overtime are not modeled (kneels and timeouts only as described above). Defensive and special-teams touchdowns are only partially handled.
- A what-if changes one decision and then assumes typical behavior; a team that goes for it may also change what it does later.
- Selection bias in the historical 4th-down plays carries into both the kernel and the decision layer.
- Win probability for the alternative is an estimate from a simulator that is weakest near the end of games; do not read differences under about 2 points as meaningful.

## Penalties: tried, no help, off by default (`sim/penalty.py`)
Accepted pre-snap penalties (about 9 per game, 6.7% of snaps) can be applied as field-position and down changes (`Simulator(..., penalties=True)`). Their clock is already inside the pooled elapsed times, so none is added. A/B on 2023, models fit through 2022, same seeds (`docs/backtests/penalty_ab.json`):

| | off | on | real / target |
|---|---|---|---|
| Late bias vs WP model, trailing | -1.76 | -1.61 | under 1 |
| Late bias, leading | +0.64 | +0.52 | under 1 |
| Points per team | 22.46 | 22.71 | 21.9 |
| Plays per game | 139.5 | 139.6 | 133.5 |

The trailing bias moves by about its own standard error (0.18) and plays per game do not move, so **penalties are not the main cause of either**. Scoring gets worse. A likely reason: the pools hold only plays that counted, so plays wiped out by a penalty (holding on a long gain) are missing; the real cost of penalties is carried by those erased plays, which this model does not restore. The plays-per-game regression came in with the late-game model (134.4 before it), so look there next.
