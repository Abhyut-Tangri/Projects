# Design

## Context

New project, no existing code. The data has 82 label rows for 81 channels (P-2 is listed twice): 54 SMAP, 27 MSL, 105 listed intervals. Each channel ships as separate train and test `.npy` files, values already scaled and anonymized. The method follows Hundman et al., KDD 2018 (the "telemanom" repo).

## Goals / Non-Goals

**Goals:** a faithful, honest rebuild that one person can read and run on a Mac.

**Non-Goals:** see proposal.md. Also no hyperparameter search and no architecture comparison.

## Decisions

- **PyTorch, own implementation.** The original code uses an old Keras/TensorFlow setup. Writing our own is the point of the project.
- **One model per channel:** 2 LSTM layers of 80 units, dropout 0.3, 250-step window, predicting 10 steps, early stopping on validation. These are the original's style of settings, to be checked against its config. One shared model was rejected: channels are unrelated and SMAP and MSL have different inputs.
- **Threshold:** primary is the paper's nonparametric dynamic threshold on smoothed errors, with its published settings. It looks at a window of test errors (no labels), so it is not real-time. A fixed limit taken from validation errors is reported beside it. The primary is chosen now, before any test score exists.
- **Baselines:** fixed limits on the raw reading; a linear autoregressive predictor with the same thresholding; random intervals matching the LSTM's flag count and lengths.
- **Scoring:** event-level and point-by-point. Point adjustment is rejected: it lets random guesses score highly (Kim et al., AAAI 2022).
- **Outputs:** `scripts/` writes `results/` (metrics JSON, a markdown report, plots of hits, misses and false alarms). Matplotlib only, no UI.

## Risks / Trade-offs

- [Benchmark flaws: some anomalies are trivial or mislabeled (Wu and Keogh); SMAP/MSL also shift between train and test] -> baselines, worst-case plots, a Limits section.
- [Training data may itself contain anomalies] -> state it as a limit.
- [243 trainings (81 channels x 3 seeds) may be slow] -> time a few channels first; if too slow, ask before cutting anything.
- [Kaggle copy could differ from the original] -> check channel and interval counts, record file checksums.
- [Drift is hard for a predictor that follows recent values] -> measure it with injected drifts and report it even if poor.
