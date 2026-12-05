# Counterfactual simulator (T4.1-T4.4)

Code: `src/autopsy/sim/{kernel,game,validate,whatif}.py`. Fit: `autopsy fit-kernel` (seasons <= 2022). Check: `autopsy validate-sim` (writes `docs/sim_validation.json`). Use: `autopsy whatif nfl:2023_01_DET_KC --play 115 --decision go`.

## How it works
- **Kernel (T4.1).** Scrimmage plays are *resampled from history*: given (down, yards-to-go bucket, field zone, clock mode) we draw a real play and take its net yards, seconds elapsed to the next snap, whether it was a turnover and whether it was a touchdown. This keeps the real mix of runs, passes, sacks and big plays. Clock mode separates "late in a half and behind" and "late and ahead" (last 5 minutes), so trailing teams hurry and leading teams grind. Sparse cells (< 100 plays) fall back to coarser cells. 420k plays from 2010-2022.
- **Fourth-down behavior.** After the forced first decision, the simulated teams make 4th-down choices from the *empirical league policy* for the same cell (share who went / punted / kicked). So a what-if changes one decision and the rest of the game plays out the way teams typically behave.
- **Special teams** come from the same fitted pieces as the decision layer (punt landing spots, kickoff starts, field-goal success curve, extra-point rate, elapsed-time medians). Touchdowns are 6 + an extra point at the empirical rate; no two-point tries.
- **Simulator (T4.2).** All trials advance together as NumPy arrays (about 20,000 full games per second of wall-clock on one core). Halftime hands the ball to the second-half receiver. Games end at 0:00 in regulation; ties count 0.5, as in the win-probability model. Same seed => same output.
- **What-if (T4.4).** The alternative and the team's actual choice are simulated from the same state with the *same seed* (common random numbers). Choosing what the team really did returns exactly 0, and the paired bootstrap interval for the difference is tighter than two independent runs. Output: win probability for each option, the difference with 80% and 95% intervals, P(alternative better), and what really happened.

## Validation on 2023 (never seen by the kernel)
From `docs/sim_validation.json` (800 real game states, 1,000 simulated games each; 20,000 full games from kickoff):

| Check | Simulator | Reference |
|---|---|---|
| Points per team | 22.3 | 21.9 (real 2023) |
| Total points per game | 44.7 | 43.8 |
| Spread (sd) of total points | 12.6 | 13.7 |
| Spread (sd) of final margin | 13.9 | 14.4 |
| Plays per game (run/pass/punt/FG, no penalties) | 138 | 122 |
| Win prob vs the WP model: correlation | 0.993 | |
| bias (sim minus WP model) | -0.006 | |
| RMSE | 0.037 | |
| Brier on actual outcomes | 0.1577 | WP model 0.1559 (difference +0.0018, se 0.0012) |

By game phase, RMSE against the WP model: first half 0.031, third quarter 0.027, fourth quarter before the last 5 minutes 0.040, **last 5 minutes 0.070** (bias -0.011).

**Reading this honestly.**
- Scoring level and spread are close (total points within 2%). Win probabilities track the WP model well, and the simulator is statistically indistinguishable from it as a predictor on this sample (Brier difference is under 2 standard errors).
- **Too many plays per game: 138 vs 122 (+13%).** Cause not verified. Hypothesis: clock consumers the kernel leaves out (penalties, kickoffs, kneels, spikes, timeouts) are not charged, so each simulated play is on average faster than reality. Scoring is still close, so offenses are probably slightly less efficient per play than real ones. It matters most in the last minutes.
- **The last five minutes are the weakest region (RMSE 0.070)**, as expected: kneels, spikes, timeouts and two-minute-drill play-calling are not modeled. Late-game what-ifs deserve the least trust. T3.4 (timeouts and clock management) is blocked on exactly this.
- The WP model's calibration slope (1.076) is inherited by the comparison against it.

## Cross-check against the decision layer (2023, 400 random 4th-down decisions)
The simulator values options by playing games out; the decision layer values them with the WP model on sampled next states. The two share the conversion source (history) but not the valuation, so agreement is informative and disagreement is a warning.
- Same best option in **72.5%** of decisions.
- For the 41 decisions in this sample the decision layer calls a *clear mistake*: the simulator agrees the alternative is better in **73%**, and by at least the 1.5-point margin in **49%**.
- Mean best-vs-actual gap: **0.24 points** in the simulator vs **0.48 points** in the decision layer. The decision-layer costs look, if anything, overstated, consistent with calling them upper bounds. (Simulation noise per decision is about +-1 point at 1,500 trials, so the gap correlation of 0.20 is mostly noise and should not be over-read.)
- Own-half 4th & 2 or shorter (n = 24): best option is "go" in 79% of simulator runs vs 88% in the decision layer. The simulator does not contradict a high go-rate there, **but it shares the conversion source, so this is not independent validation of it.**

## What this does not cover (read before quoting a what-if)
- The interval is **Monte Carlo noise only**. Kernel, special-teams and policy parameters are held fixed; parameter uncertainty is T4.5 and is not built yet. Intervals are therefore too narrow.
- No team strength or matchups, personnel, weather, injuries; league-average offenses and defenses on both sides.
- Penalties, kneels, spikes, timeouts, two-point tries, and overtime are not modeled. Defensive and special-teams touchdowns are only partially handled.
- A what-if changes one decision and then assumes typical behavior; a team that goes for it may also change what it does later.
- Selection bias in the historical 4th-down plays carries into both the kernel and the decision layer.
- Win probability for the alternative is an estimate from a simulator that is 13% too fast and weakest near the end of games; do not read differences under about 2 points as meaningful.
