# Exoplanet Finder — CONTEXT (living file; update after every milestone)

## Goal
1D CNN (AstroNet-style, Shallue & Vanderburg 2018) classifying Kepler KOIs as CONFIRMED planet (1) vs FALSE POSITIVE (0) from phase-folded light curves. Resume line: "Built a 1D CNN that detects exoplanet transits in NASA Kepler light curves, separating real planets from false positives like eclipsing binaries."

## Environment
- `.venv` (uv, Python 3.12), torch 2.15 with MPS available. Run with `.venv/bin/python`.
- Commits: author Abhyut-Tangri, NO Claude co-author trailer (user memory rule).

## Plan (milestones)
1. Setup — venv, deps, git
2. Labels — KOI cumulative table (CONFIRMED vs FALSE POSITIVE; drop CANDIDATE)
3. Download — lightkurve PDCSAP light curves, cached in data/raw (start ~500 stars, scale up)
4. Preprocess — flatten, fold, bin: global 2001 bins + local 201 bins -> data/processed
5. Split by kepid (80/10/10 stratified, seed fixed)
6. Model — two-branch 1D CNN, BCE with pos_weight
7. Train + eval — AUC, PR, confusion matrix; baselines (logistic regression)
8. Analysis — error examples, saliency, ablation (global/local/both)
9. Demo — predict.py <kepid>
10. README + results

## Milestone log
- [x] M1 Setup (venv, torch+MPS, lightkurve, git init) — done
- [x] M2 Labels — src/labels.py -> data/koi_labels.csv (7587 KOIs: 2748 planets / 4839 FPs, 6641 stars)
- [x] M3/M4 Download+preprocess — src/preprocess.py works (smoke test 9/12 stars; failures = no data / corrupt cache, handled by retry). Output: data/processed/<kepid>.npz with g (N,2001), l (N,201), y, name. ~2-4 s/star.
- [ ] M3/M4 scale-up RUNNING in background: `python -m src.preprocess --n 2000 --workers 8` (log: outputs/preprocess.log). Rerunnable; skips cached stars.
- Notes: local view = +/-2 transit durations; views median-binned, median-subtracted, divided by |min|. Stars w/ >50% empty bins dropped.
- [x] M5-M7 code written & smoke-tested: src/model.py (ExoNet, MPS-safe global avg pool), src/train.py (star-level split, logreg baseline, CNN, metrics -> outputs/<views>_metrics.json). Smoke run on ~60 stars OK (numbers meaningless at that size).
- [ ] NEXT: wait for preprocess (check `ls data/processed | wc -l`), then `python -m src.train --views both|global|local` (ablation), then analysis plots, predict.py, README.
- [x] M8/M9 code written (untested until real data): src/analyze.py (results table, ROC/PR, saliency examples), predict.py <kepid>.
- Preprocess rate ~6 stars/min (2000 stars ~5.5h). Plan: once >=400 stars done, run train for both/global/local, then analyze, then README (M10). Preprocess keeps running in background (PID via `pgrep -f src.preprocess`).
- [x] First real training on 392 stars (test n=51 KOIs, too small to be conclusive): CNN both AUC 0.889, global 0.789, local 0.828, LogReg baseline 0.881. analyze.py works (outputs/results_table.md, curves.png, examples_saliency.png).
- [ ] NEXT: preprocessing still running (target 2000). Retrain all 3 variants when >=1000 stars (CNN should beat LogReg with more data), rerun analyze, write README (M10), commit+push as Abhyut-Tangri (no Claude trailer).
- [x] M5-M10 DONE on 1,002 stars (preprocess stopped there so all ablations share one split; fixed stdout-closed crash via outputs/progress.log). Test (n=130): CNN both AUC 0.952, local 0.905, global 0.863, LogReg 0.874. README written with results.
- Optional future: resume `python -m src.preprocess --n 2000 --workers 8` then retrain all three views + multiple seeds; try predict.py on a held-out kepid.
- [x] predict.py verified on kepid 10098844; saliency fixed (smoothed grad x input) and analysed; findings in README. Idea not done: circular padding on global branch, multi-seed runs, full 2000 stars.
- [x] Seed study (3 seeds) + circular padding experiment: zeros mean AUC 0.945, circular 0.943 -> no benefit. train.py now has --circular and --tag. Remaining undone: more stars (1,002 of 2,000 target).
- [ ] Scale-up #2 started 2026-12-13: preprocess --n 2000 (progress: outputs/progress.log). Then retrain views both/global/local x seeds 0-2 (+ analyze), update README numbers, commit/push.
- [x] FINAL: data frozen at 1,378 stars (MAST became unresponsive, so the 2,000 target was not reached). Retrained all variants via run_all.sh: both AUC 0.949 (seeds mean 0.951), global 0.909, local 0.901, LogReg 0.880; circular mean 0.936 (no gain). README updated.
