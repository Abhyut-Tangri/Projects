"""Validate every channel and record file checksums."""

import hashlib
import json
from pathlib import Path

from anomaly.data import (
    check_intervals,
    load_array,
    load_labels,
    skip_reason,
    split_train,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def main():
    labels = load_labels(RAW / "labeled_anomalies.csv")
    checksums, skipped, shortest_val = {}, {}, []
    for channel, label in sorted(labels.items()):
        arrays = {}
        for part in ("train", "test"):
            path = RAW / part / f"{channel}.npy"
            arrays[part] = load_array(path, channel, label.spacecraft)
            checksums[f"{part}/{channel}.npy"] = hashlib.sha256(path.read_bytes()).hexdigest()
        check_intervals(channel, label, len(arrays["test"]))
        shortest_val.append((len(split_train(arrays["train"])[1]), channel))
        if reason := skip_reason(arrays["train"], arrays["test"]):
            skipped[channel] = reason
    unlabeled = sorted({p.stem for p in (RAW / "train").glob("*.npy")} - set(labels))
    for spacecraft in ("SMAP", "MSL"):
        group = [v for v in labels.values() if v.spacecraft == spacecraft]
        print(f"{spacecraft}: {len(group)} channels, "
              f"{sum(len(v.intervals) for v in group)} anomalies")
    print(f"Total channels: {len(labels)}; files without labels (not used): {unlabeled}")
    print(f"Too short to use: {len(skipped)}")
    for channel, reason in skipped.items():
        print(f"  {channel}: {reason}")
    print("Shortest validation segments:", sorted(shortest_val)[:5])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "data_checksums.json").write_text(json.dumps(checksums, indent=1) + "\n")


if __name__ == "__main__":
    main()
