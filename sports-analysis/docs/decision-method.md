# Decision analysis method (T3.1-T3.3, T3.5)

Code: `src/autopsy/decisions/{config,outcomes,framework,fourth_down,two_point,shortcomings,cache}.py`. Try it: `autopsy decide --diff 0 --secs 2000 --ytg 1 --yl 40` (fit first with `autopsy fit-outcomes`).

## How an option is valued
Each option (go / punt / field goal; extra point / two-point try) becomes a set of **branches**: an outcome with a probability, leading to sampled resulting game states. The win-probability model (wp-v2, see `model-card.md`) scores each state, always from the decider's side. Option value = sum over branches of probability x mean win probability. The clock is advanced by the typical elapsed time for that outcome (median of history, by outcome, lead class and late-game flag), and cannot run past halftime in the first half (approximation).

## Where the numbers come from (seasons <= 2022)
| Piece | Source |
|---|---|
| Conversion probability | Logistic regression on 3rd+4th-down run/pass plays (96k), features: log yards-to-go, field position, 4th-down flag. Excludes penalties and no-plays. Then **shrunk** toward the league-wide 3rd-down rate (below). |
| Field-goal success | Logistic on distance (yardline + 17), 2014-2022 (9.2k kicks) |
| Extra point / two-point | Empirical rates: 0.937 (2015+), 0.475 (1.3k tries) |
| Yards gained / punt result / kickoff result | Resampled empirical outcomes of comparable plays |
| Elapsed time | Historical medians by outcome kind |

## What the interval means (and does not)
The 95% interval comes from: (a) drawing logistic coefficients from their approximate posterior (inverse Fisher information), (b) Beta draws for XP/2-pt rates, (c) bootstrapping the resampled outcome states. It therefore covers **fitted-probability and sampling noise only**. With ~100k training plays that noise is small, so the intervals are narrow and **must not be read as the real uncertainty**. They exclude: win-probability model error, team/matchup/weather/kicker effects, and selection bias (teams historically went for it only when favorable).

## Conversion shrinkage (prior strength k = 300)
Teams only go for it when it looks favorable, so historical 4th-down attempts over-represent easy spots, and in some spots (own half, short yardage) there are very few of them. The fitted 4th-down conversion probability for a situation is therefore averaged with the league-wide **3rd-down** conversion rate for the same yards-to-go (1-10, capped) and field zone (own half / midfield / opponent 40), a Beta-binomial posterior mean:

p = (n_cell x p_4th + k x p_3rd) / (n_cell + k)

n_cell is the number of historical 4th-down attempts in that cell. 3rd downs are the prior because every team must run them, so they are not selected, and there are 100k+ of them. **k = 300** was estimated by method of moments across 30 (yards-to-go x zone) cells (2010-2022): the spread of cell-level (4th-down minus 3rd-down) conversion rates is 0.00085 in variance beyond binomial noise (observed 0.0018, noise 0.00095), giving k = p(1-p)/variance of about 294. The mean 4th-minus-3rd gap is only +0.4 points, i.e. attempted 4th downs convert about as often as 3rd downs. k cannot be validated on held-out attempts, because held-out attempts are selected the same way; it is a principled setting, not a tuned one.

**What shrinkage did, and did not, do.** For 4th & 1 in your own half the conversion probability moves 72.2% -> 70.7% (k = 300), 69.9% (k = 900), 69.1% (pure 3rd-down rate). The model's go-rate there stays at 90-91% for every k. A target of 60-70% would need conversion near 56%, which is far below what 3rd-and-1 does; we did not tune to it.

## Verdicts, margins and the sensitivity checks
`optimal | clear_mistake | within_noise | assumption_sensitive`. Settings live in `decisions/config.py` (`DecisionConfig`) and can be overridden on `autopsy evaluate-decisions` (`--min-margin`, `--shrink-k`).
- `within_noise`: the sampling interval of (best - actual) includes 0, **or the gap is under `min_margin` = 1.5 win-probability points** (raised from 1.0).
- `clear_mistake`: interval excludes 0, gap >= 1.5 points, **and** the same option stays best when conversion is shifted by +-5 points, field goals by +-3 points (two-point/XP: +-3 / +-5), or the shrinkage strength moves across k = 100 to 900. Inside the most-extrapolated region (own half, yards-to-go <= 4) it must also survive a +-10-point conversion shift.
- `assumption_sensitive`: would be a clear mistake under the fitted numbers, but the ranking flips under one of those plausible changes. The shift sizes are my judgement, not fitted.
- **Robust go.** When the better option is "go", a call is *robust* only if go still wins after lowering conversion by 10 points. **Headline per-team costs count only clear AND robust calls.** Clear-but-not-robust calls and assumption-sensitive calls are shown separately as `lowconf` (lower confidence).

## Most-extrapolated region: own-half 4th-and-short
In 2023 the model's go-rate for 4th & 1 in your own half is 90% (131 situations), against 34% for coaches; for 4th & 2 it is 77% against 15%. **That is a wide margin and it is not independently validated.** Coaches may well be too conservative there, and published analyses lean that way, but this model's number rests on (a) a conversion estimate from few and selected attempts and (b) the win-probability model's price of failure. We checked (b): on real failed own-half goes, wp-v2 prices the failure at 3.85 points vs nflfastR's 3.99 (n = 129, difference inside noise). The break-even conversion probability in these spots has a median of 53% (middle half 45-59%), against about 69-70% real 3rd-and-1 conversion; so the result is not knife-edge, but nothing here accounts for matchup, personnel, or the possibility that a team that routinely went would face a better-prepared defense. Treat verdicts in this region as hypotheses.

## Re-check after the changes (2023, 5,412 decisions; before = wp-v2 with 1.0-point floor, no shrinkage)
| | Before | After |
|---|---|---|
| 4th-down verdicts: optimal | 2,952 (73.1%) | 2,826 (69.9%) |
| clear mistake | 491 (12.2%) | 411 (10.2%) |
| within noise | 563 (13.9%) | 781 (19.3%) |
| assumption-sensitive | 35 (0.9%) | 23 (0.6%) |
| XP/2-pt tries: clear mistake | 11 of 1,371 | 6 of 1,371 |
| Clear mistakes that are robust | n/a | 364 (1,117 pts); 53 not robust (118 pts) |
| League clear cost, all 32 teams | 1,283 pts (12.8 wins) | 1,236 pts (12.4 wins); headline (robust) 1,117 pts (11.2 wins) |
| Own-half 4th & 1: model go / coaches | 91% / 34% | 91% / 34% |
| Rank by clear cost (1 = lowest): PHI, BUF, SF, DAL, DET | 1, 2, 3, 5, 12 | 1, 2, 3, 5, 9 |
| Rank: LAC, NE, IND, LV | 32, 31, 30, 29 | 32, 30, 31, 29 |

Team ordering is stable (Spearman 0.96 before vs after). Across teams, higher clear cost goes with coaches going for it less often where the model says go (Spearman -0.53); that is consistent with the cost measuring conservatism, but it is partly circular (cost is built from those same decisions). I have not checked the teams' reputations independently, so the ordering is a plausibility check, not a validation. Per-team costs are **upper bounds**: cost is non-negative by construction, and everything below applies.

## Sanity checks (wp-v2, fitted models)
4th & 1 at the opponent's 40, tied: go 53.7% vs field goal 46.7% vs punt 44.6%. 4th & 10 on your own 30: punt 41.9% vs go 38.7%. 4th & goal at the 1: go 60.7% vs field goal 54.6%. 4th & 5 at the opponent's 25 early: field goal 51.3% vs go 50.6%, a toss-up, consistent with public analyses. Automated tests cover these textbook cases (`pytest -m slow`), team-swap invariance (relabeling home/away gives identical verdicts), and interval coverage (200 simulated histories from a known conversion curve: the 95% interval covers the truth 90-99% of the time). These are not a backtest; that is T6.1.

## What the numbers do not cover (read before quoting a cost)
- The intervals reflect fitted-probability and sampling noise only. They exclude win-probability model error (slope 1.076, see the model card), matchup/team/kicker/weather effects, and selection bias.
- Per-team costs are model-based **upper bounds**. They sum non-negative gaps, each of which is within model error for many decisions; small margins add up.
- Verdicts depend on the model: change the win-probability model, k, or the margin and counts move (see the table above).

## Speed and caching
Profiling the earlier 81-minute 2023 run: about 99% of the time was win-probability prediction on sampled resulting states (2,488 trees evaluated at 9 score shifts each), and most of those states were duplicates (a missed field goal is 200 copies of one state). `CachedWP` predicts each distinct state once per call and stores results on disk (`data/cache/wp_eval_<model version>.npz`), keyed by the state and the model version; a different model version never reuses another's values. Sampled states depend only on the seed and the situation, not on conversion shrinkage or margins, so changing the decision layer replays from the cache. Measured on 2023: cold run 9.6 minutes with 7 worker processes (504k distinct states), warm re-run 20 seconds; verdicts are identical to the uncached path. Conversion estimates are not cached because they are cheap (a logistic draw). The default `pytest` takes about 14 seconds; the two tests that run the fitted models are marked `slow` (`pytest -m slow`, about 70 seconds).

## Known simplifications
- Failed 4th downs are treated as turnovers on downs at the spot; interception/fumble return yardage is ignored.
- A touchdown is valued as +7 points (extra point assumed good).
- A punt is not offered inside the opponent's 30; a field goal is not offered beyond 66 yards.
- First-half plays that would cross halftime are clipped to halftime rather than modeling the kickoff.
- Timeouts remaining are held fixed through the play; overtime is not modeled.
