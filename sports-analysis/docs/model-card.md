# Win-probability model card (wp-v2)

Code: `src/autopsy/analytics/{features,wp_model}.py`. Numbers: `docs/wp_metrics.json` (regenerate with `autopsy train-wp`). Model file: `data/models/wp_v2.joblib` (gitignored). Version string `wp-v2-882f0af1ef`.

## What it predicts
P(possession team wins), from the situation at the start of a play: score margin, seconds left, down, distance, yardline, both teams' timeouts, whether the team receives the 2nd-half kickoff, and one derived feature (lead divided by sqrt(minutes left + 1)). Gradient boosting (scikit-learn HistGradientBoosting, depth 3, 2,488 rounds) with monotone constraints: more lead, more timeouts, and being closer to the opponent's end zone can never lower win probability.

**Smoothing (what changed from v1, and why).** v1 had Brier 0.1594 but its win probability was jagged in the score margin: one extra point of lead could move win probability by 8 to 13 points at some clock times (trees split on exact score values). That is invisible in Brier but ruins decision analysis, which compares options that differ by a few points of margin. v2 adds the lead/sqrt(time) feature, uses shallow trees, and averages predictions over score shifts of -4..+4 whose width shrinks with sqrt(time left) (`BLUR_SIGMA0 = 3.0`). Largest one-point step in win probability at 3300/1800/600 seconds left: 3.4/4.2/6.1 points (v1: 8.2/8.1/13.5). A regression test (`test_wp_is_smooth_in_the_score_margin`) pins this. **Choice made on 2021 data, not 2023:** the smoothing parameters were picked using the 2021 season (Brier 0.15460 vs v1's 0.15475); the test season was not used for the choice. The cost is speed: each prediction evaluates the model 9 times.

## Data and splits (by season, never by play, to avoid leakage)
| Role | Seasons | Plays |
|---|---|---|
| Train | 2010-2020 | 482,099 |
| Pick boosting rounds (2,488 chosen) | 2021 | 45,737 |
| Choose calibration method | 2021 + 2022 | 45,151 (2022) |
| **Test (reported only)** | **2023** | **45,932** |

## Results on the 2023 test season
| | wp-v2 | nflfastR `wp` |
|---|---|---|
| Brier score (lower is better) | 0.1595 | 0.1583 |
| Log-loss | 0.4755 | 0.4728 |
| Calibration slope (ideal 1.0) | **1.076** | 1.085 |
| Calibration intercept (ideal 0) | -0.006 | 0.002 |

By quarter (Brier, ours vs nflfastR): Q1 0.2242 vs 0.2204, Q2 0.1795 vs 0.1792, Q3 0.1436 vs 0.1429, Q4 0.0943 vs 0.0943.

**Reading this honestly:**
- We are 0.0011 Brier behind nflfastR. A paired bootstrap over whole games (285 test games) gives +0.0011 with a 95% interval of [-0.0019, +0.0041], which includes zero, so **we cannot tell whether the gap is real**. It is a one-season result.
- **Calibration slope 1.076 misses the 0.95-1.05 target** (v1 was 1.044). Slope above 1 means the model is slightly under-confident: real outcomes are more extreme than its probabilities. nflfastR is at 1.085, so this is shared with the benchmark, but it is a miss against our own target. **Known limitation, deliberately not retuned**: re-fitting calibration on test-era data is exactly the leakage the season split exists to prevent, and the earlier calibration experiments (below) made things worse. Anything that depends on win probability (the decision layer, and the simulator checks in Phase 4) inherits it.
- Hypothesis for the Q1 gap, not verified: nflfastR may use the pregame spread, which matters most early in games; ours deliberately does not (the live source has no spread).

## Calibration decision
Isotonic regression fit on a single season made test calibration worse (slope 1.40) because a season is only ~285 correlated games. The method was then chosen using only 2021/2022 (fit on one, score the other, both ways): no calibration scored best (log-loss 0.509 vs Platt 0.519 vs isotonic 0.529). **Note:** the isotonic failure was first seen on the test season, so the test season informed the decision to look at calibration; the final choice itself used no test data.

## Cross-check against nflfastR on real decision states (2021-2023)
Because the decision layer lives on comparisons between states, we checked wp-v2 against nflfastR on the real states around 4th-down decisions (win probability for the decider, before and after):

| Situation | n | wp-v2 cost | nflfastR cost | difference (se) |
|---|---|---|---|---|
| Failed go, own half | 129 | 3.85 pts | 3.99 pts | -0.13 (0.17) |
| Failed go, opponent half | 744 | 6.10 pts | 6.10 pts | -0.01 (0.10) |
| Punt, own half | 2,932 | -0.56 pts | -0.02 pts | -0.54 (0.05) |
| Punt, opponent half | 1,486 | 0.67 pts | 0.43 pts | +0.24 (0.07) |

wp-v2 does not undervalue the cost of a failed go (the gap is inside noise). It values the state after an own-half punt about half a point higher than nflfastR does, which if anything favours punting.

## Limitations
- Regulation only (periods 1-4). Overtime is not modeled yet.
- Tied games excluded from training/evaluation.
- No spread, injuries, or team strength; a pregame prior would help early-game accuracy.
- Trained on nflverse-era rules (2010-2020); rule changes (e.g. 2024 kickoff rules) may shift accuracy for new seasons. Re-run the season-split evaluation each year.
- Plays within a game are correlated, so standard errors computed as if plays were independent would be too small.
- Prediction is ~9x slower than v1 because of the blur; `autopsy evaluate-decisions` caches evaluations (see `docs/decision-method.md`).

---

# Expected-points model (ep-v1), EPA, WPA and swing detection

Code: `analytics/{rows,ep_model,values,swings}.py`. Metrics: `docs/ep_metrics.json`.

## EP model
Predicts the next scoring event in the same half (7 outcomes, touchdown valued at 7) from the possession team's view; EP is the probability-weighted points. Same season splits as WP (train 2010-2020, select rounds on 2021, test 2023). Extra points and two-point tries are valued by their empirical points (XP 0.96) instead of the model.

2023 test: multiclass log-loss 1.237 (class-prior baseline 1.545); RMSE vs the realized next-score points 4.52 (always-guess-the-average baseline 4.85). The gap is modest because the next score is inherently noisy; field position carries most of the signal. Only 69 boosting rounds were selected (more overfit on the 2021 selection season).

## EPA and WPA (play_values table)
Both are the change in one state value between consecutive plays, so they **telescope exactly**: summed over a game they equal (terminal value - starting value). Verified on all 3,793 final games in 2010-2023: max error 6e-16 (WPA) and 3e-14 (EPA).
- WP value = P(home wins); terminal 1/0, or 0.5 if tied or sent to overtime.
- EP value = score margin + EP; including the margin makes EPA count points scored with no special cases.
- Agreement with nflverse on 2023: WP correlation 0.994 (mean abs diff 3.3 points); EPA correlation 0.966 on scrimmage plays (MAE 0.25 points).
- **Seasons 2010-2022 are in-sample** for these models; only 2023 values are out-of-sample.
- Overtime plays get no values in v1. Live (not-final) games leave the last play's "after" values empty until the game ends.

## Swing detection (`autopsy report <game_id>`)
- **Top plays:** by absolute WPA. **Leverage index:** mean |WPA| of historical plays in (time x margin) bins, divided by the league average (fit on seasons <= 2022).
- **Momentum runs:** 3+ consecutive drives each moving WP at least 1 point toward the same team, totalling >= 20 points. These thresholds are heuristics chosen by judgement, not fitted; adjust with `MomentumParams`.
- **Decision points:** 4th downs (go/punt/field goal), two-point tries, timeouts, kneels and spikes, listed with leverage. Detection only; Phase 3 judges them.
