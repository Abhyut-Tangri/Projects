# Spacecraft anomaly detector

An LSTM learns what normal telemetry looks like on NASA's SMAP satellite and Curiosity (MSL) rover, and flags the stretches it cannot predict. Flags are scored against anomalies labeled by JPL experts.

**Status:** code built and tested; full results not run yet.

## Get the data

The original NASA download returns "403 Forbidden", so use the Kaggle copy the [original authors](https://github.com/khundman/telemanom) point to (free account needed).

1. Download [the dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) and save the zip as `data/archive.zip`.
2. Unpack only the recordings and labels:

```bash
mkdir -p data/raw
unzip -q data/archive.zip 'data/data/train/*' 'data/data/test/*' labeled_anomalies.csv -d data/raw
mv data/raw/data/data/{train,test} data/raw/ && rm -r data/raw/data
```

## Run

```bash
./run_all.sh
```

Sets up the environment, runs the tests, checks the data, trains (hours on a laptop CPU) and writes `results/report.md`. Finished models are reused if you stop and restart it.
