# Exoplanet Finder

A 1D CNN that reads NASA Kepler light curves and separates real planet transits from look-alikes such as eclipsing binaries. It follows the approach of Shallue & Vanderburg (2018, "AstroNet"), the Google work that helped find Kepler-90i.

## How it works
1. **Labels** — Kepler KOI table from the NASA Exoplanet Archive: `CONFIRMED` = planet, `FALSE POSITIVE` = not (`CANDIDATE` dropped).
2. **Light curves** — long-cadence PDCSAP flux via `lightkurve`; quarters stitched, slow stellar trends removed (transits masked so they aren't flattened away), outliers clipped.
3. **Fold and bin** — each signal is phase-folded on its period into two median-binned views: *global* (whole orbit, 2001 bins) and *local* (±2 transit durations, 201 bins).
4. **Model** — two conv branches (one per view) -> concatenated -> MLP -> P(planet). BCE with class weighting, time-reversal augmentation, early stopping on validation AUC.
5. **Evaluation** — split **by star** so no star appears in two splits; compared to a logistic-regression baseline and view ablations.

## Results
Trained on **1,002 Kepler stars** (1,152 labeled signals; split by star: 907 train / 115 val / 130 test signals, 56 of the test signals are confirmed planets). Held-out test set:

| model | AUC | AP | precision | recall |
|---|---|---|---|---|
| CNN both | 0.952 | 0.940 | 0.852 | 0.821 |
| CNN global | 0.863 | 0.741 | 0.679 | 0.946 |
| CNN local | 0.905 | 0.885 | 0.770 | 0.839 |
| LogReg baseline | 0.874 | 0.813 | 0.730 | 0.821 |

- The two-view CNN reaches **AUC 0.95**, ahead of the logistic-regression baseline (0.87) and either single view, so both the whole-orbit view (secondary eclipses) and the zoomed-in transit shape (V vs. flat-bottomed) carry signal.
- The whole-orbit view alone catches most planets (recall 0.95) but raises many false alarms (precision 0.68).
- With 130 test signals the uncertainty is roughly a few AUC points; the table above is seed 0; see the seed study below.


## Error analysis (saliency: gradient x input, smoothed)
`outputs/examples_saliency.png` shows the two most confident correct and two worst test predictions.
- **Correct non-planet** (K03751.01, P=0.00): attention concentrates on the transit dip, and the model rejects it from the dip shape and the wide out-of-transit variation.
- **Worst false alarm** (K00081.01, labeled false positive, P=0.95): the signal has a clean secondary eclipse at phase 0.5, the classic eclipsing-binary giveaway, and the model's attention does land on it, yet it still says "planet" because the primary dip is shallow and flat-bottomed. The secondary sits at the *edge* of the global view, where zero-padded convolutions see less context. I tested circular padding (phase wraps around) as a fix; see below.
- **Missed planet** (K01360.03, P=0.12): a transit buried in noise; attention is spread across the baseline. Small planets on noisy stars are the hard case.

## Seed study and circular-padding experiment
Same data split, three training seeds, test AUC (n=130 signals):

| global-branch padding | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| zeros (default) | 0.952 | 0.946 | 0.937 | **0.945** |
| circular (`--circular`) | 0.940 | 0.940 | 0.950 | **0.943** |

Seed-to-seed spread (~0.015) is larger than the difference between the two, so **circular padding gave no measurable benefit**; the hypothesis that edge padding hurts secondary-eclipse detection is not supported at this data size. A realistic claim is "AUC ~0.94-0.95 across seeds".

Demo: `python predict.py 10098844` scores each signal for a star (K02964.01 confirmed -> 0.90, K02964.02 false positive -> 0.03).

Plots: `outputs/curves.png` (ROC/PR), `outputs/examples_saliency.png` (best/worst examples with gradient saliency).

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
- Trained on a subset of stars (see Results for the count).
