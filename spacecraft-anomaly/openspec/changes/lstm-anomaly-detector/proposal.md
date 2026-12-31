# Proposal

## Why

Spacecraft send far more sensor readings than people can watch. A model that learns what normal looks like can point operators at the moments worth checking. NASA's SMAP and Curiosity (MSL) telemetry, labeled by JPL experts, lets us measure whether it actually works.

## What Changes

- Load and validate the public SMAP/MSL telemetry and anomaly labels.
- Train one small LSTM per sensor channel to predict normal behaviour; flag large prediction errors.
- Score the flags against the expert labels, next to simple baselines, over several seeds.
- Test sensitivity to made-up (synthetic) drifts and spikes, reported separately from real results.
- One command that regenerates every number and plot.

Out of scope: live or streaming detection, a web UI, paid services, explaining why an anomaly happened, and claiming state-of-the-art results.

## Capabilities

### New Capabilities
- `telemetry-data`: loading, checking and splitting the telemetry and labels.
- `anomaly-detection`: learning normal behaviour and turning errors into flagged intervals.
- `detection-evaluation`: scoring flags fairly and reproducibly.

### Modified Capabilities

None.

## Impact

New folder `spacecraft-anomaly/`. Depends on PyTorch, NumPy and Matplotlib. The data is a manual download from Kaggle (free account needed) because the original NASA link returns 403.
