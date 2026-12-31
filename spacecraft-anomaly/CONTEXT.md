# Context

**Goal:** LSTM anomaly detection on SMAP/MSL telemetry, scored honestly. Plan: `openspec/changes/lstm-anomaly-detector/`.

**Environment:** Python 3.12 with uv; PyTorch on CPU (one thread per model, for repeatability). Data in `data/raw/` (not in git).

## Milestones

- [x] Data loading and checks (81 channels, 104 anomalies)
- [x] Model, thresholds, baselines, metrics, synthetic faults, report script
- [ ] Decide how to handle short channels
- [ ] Full run, 3 seeds
- [ ] Results write-up and resume line

## Next step

11 channels (15 anomalies) are too short: a fit or validation slice is under 260 steps. Proposed fix: let validation inputs reach back into the fit slice (targets stay validation only). This needs a spec change and clearing `results/cache/`. D-12 stays too short either way.

No test scores have been looked at; keep it that way until this is decided.

## Gotchas

- `./run_all.sh` starts the full training run once data is present, roughly 4 hours (measured: 9 models on 3 channels took 10 minutes with 3 workers).
- T-10 has data but no labels, so it is not used.
- Differences from telemanom: validation split by time (not random), best weights restored, no special case for C-2.
- The thresholding has tests and was written from a read of telemanom's `errors.py`; the two have not been run side by side.
