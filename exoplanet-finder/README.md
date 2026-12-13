# Exoplanet Finder

A 1D CNN that reads NASA Kepler light curves and separates real planet transits from look-alikes such as eclipsing binaries. It follows the approach of Shallue & Vanderburg (2018, "AstroNet"), the Google work that helped find Kepler-90i.

## How it works
1. **Labels** — Kepler KOI table from the NASA Exoplanet Archive: `CONFIRMED` = planet, `FALSE POSITIVE` = not (`CANDIDATE` dropped).
2. **Light curves** — long-cadence PDCSAP flux via `lightkurve`; quarters stitched, slow stellar trends removed (transits masked so they aren't flattened away), outliers clipped.
3. **Fold and bin** — each signal is phase-folded on its period into two median-binned views: *global* (whole orbit, 2001 bins) and *local* (±2 transit durations, 201 bins).
4. **Model** — two conv branches (one per view) -> concatenated -> MLP -> P(planet). BCE with class weighting, time-reversal augmentation, early stopping on validation AUC.
5. **Evaluation** — split **by star** so no star appears in two splits; compared to a logistic-regression baseline and view ablations.

## Results
Trained on **1,378 Kepler stars** (1,581 labeled signals; split by star: 1,273 train / 149 val / 159 test signals, 62 of the test signals are confirmed planets). Held-out test set, seed 0:

| model | AUC | AP | precision | recall |
|---|---|---|---|---|
| CNN both views | 0.949 | 0.926 | 0.904 | 0.758 |
| CNN global (whole-orbit) only | 0.909 | 0.887 | 0.712 | 0.839 |
| CNN local (transit zoom) only | 0.901 | 0.814 | 0.640 | 0.919 |
| LogReg baseline | 0.880 | 0.821 | 0.738 | 0.726 |

- The two-view CNN is ahead of both single views and the logistic-regression baseline (AUC 0.95 vs 0.88). Each single view trades precision for recall; combining them gives the best precision.
- **Across 3 training seeds** (same split) the two-view CNN scores AUC 0.949 / 0.949 / 0.956 (mean **0.951**).
- 159 test signals is still small; treat differences of ~0.02 AUC as noise. The star count stopped at 1,378 of the planned 2,000 because the MAST download server became unresponsive.

Plots: `outputs/curves.png` (ROC/PR), `outputs/examples_saliency.png` (two confident correct + two worst test predictions, with gradient x input saliency).

## Circular-padding experiment
Hypothesis: a secondary eclipse sits at the edge of the global view (phase 0.5), where zero-padded convolutions see less context, so wrap-around padding might help (`--circular`).

| global-branch padding | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| zeros (default) | 0.949 | 0.949 | 0.956 | **0.951** |
| circular | 0.945 | 0.906 | 0.958 | **0.936** |

No benefit (and one noticeably worse seed), so the default stays. An earlier run on 1,002 stars also showed no gain (0.945 vs 0.943).

## Error analysis
Saliency is smoothed gradient x input. In the example plot, the two correctly rejected non-planets (K07172.01, K07295.01, P=0.00) draw attention to the dip itself. The two worst errors are *confirmed planets scored near 0*:
- **K01426.03** (P=0.01): a very noisy transit; the local view is jagged and the whole-orbit view is dominated by stellar variability.
- **K00192.01** (P=0.02): a clean flat-bottomed local dip that looks planet-like, but in the global view the dip spans only a few bins (long period, few in-transit points), so the global branch sees a sparse spike. This is a failure of the global view for long-period signals, not of the local shape.
These are hypotheses read from the plots, not tested.

(On the earlier 1,002-star run, the worst false alarm was a false positive with a clean secondary eclipse at the view edge, which motivated the circular-padding experiment above.)

Demo: `python predict.py <kepid>` scores each signal for a star and saves a plot to `outputs/` (checked on kepid 10098844 with the 1,002-star model).

## Run it
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy pandas scikit-learn lightkurve astropy matplotlib scipy
.venv/bin/python -m src.preprocess --n 2000 --workers 8   # download + fold (slow, resumable)
.venv/bin/python -m src.train --views both                # also: global, local
.venv/bin/python -m src.analyze
.venv/bin/python predict.py <kepid>
```

## Limits
- Labels come from the catalog and are imperfect; this is a classifier of known signals, not a planet-discovery pipeline.
- Kepler only; the test set is a few hundred signals, so small AUC differences are within noise.
- Trained on a subset of stars (1,378; see Results). `./run_all.sh` reproduces every number.
