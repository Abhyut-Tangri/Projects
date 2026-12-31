"""Train one model per channel and seed, and save its predictions. Reads no labels."""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from anomaly.baselines import linear_predict
from anomaly.data import WINDOW, load_array, skip_reason, split_train
from anomaly.inject import drift, spike
from anomaly.model import predict, train

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
SEEDS = (0, 1, 2)


def channels():
    """Channel names and spacecraft only; the label columns are not read here."""
    with open(RAW / "labeled_anomalies.csv", newline="") as f:
        return {row["chan_id"]: row["spacecraft"] for row in csv.DictReader(f)}


def run_one(channel, spacecraft, seed, out_dir):
    torch.set_num_threads(1)
    target = out_dir / f"{channel}_seed{seed}.npz"
    if target.exists():
        return channel, seed, 0.0, "cached"
    started = time.time()
    arrays = [load_array(RAW / p / f"{channel}.npy", channel, spacecraft)
              for p in ("train", "test")]
    if reason := skip_reason(*arrays):
        return channel, seed, 0.0, f"skipped: {reason}"
    fit, val = split_train(arrays[0])
    test = arrays[1]
    model = train(fit, val, seed)
    saved = {"test": predict(model, test), "val": predict(model, val)}
    for name, fault in (("spike", spike), ("drift", drift)):
        faulty, interval = fault(val)
        saved[name] = predict(model, faulty)
        saved[f"{name}_actual"] = faulty[WINDOW:, 0]
        saved[f"{name}_interval"] = np.array(interval) - WINDOW
    if seed == SEEDS[0]:
        saved["linear"] = linear_predict(fit, test)
    partial = target.with_suffix(".tmp.npz")
    np.savez_compressed(partial, **saved)
    partial.replace(target)
    return channel, seed, time.time() - started, "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", nargs="*", help="default: all")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    known = channels()
    jobs = [(c, known[c], s, CACHE) for c in (args.channels or sorted(known)) for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            channel, seed, seconds, status = future.result()
            print(f"[{i}/{len(jobs)}] {channel} seed {seed}: {status} ({seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
