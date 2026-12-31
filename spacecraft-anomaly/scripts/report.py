"""Score every method against the expert labels and write the report."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from anomaly.baselines import random_flags, range_flags
from anomaly.data import WINDOW, load_array, load_labels, skip_reason, split_train
from anomaly.detect import dynamic_flags, fixed_flags
from anomaly.metrics import count, summarise

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "results" / "cache"
SEEDS = (0, 1, 2)
RANDOM_DRAWS = 100
METHODS = {
    "lstm_dynamic": "LSTM, dynamic threshold (primary)",
    "lstm_fixed": "LSTM, fixed threshold",
    "linear": "Linear predictor, dynamic threshold",
    "range": "Fixed limits on the raw reading",
    "random": "Random (same flags as primary)",
}
COLUMNS = ["precision", "recall", "f1", "point_f1", "flagged_fraction",
           "false_alarms_per_10k", "recall_point", "recall_contextual"]
LIMITS = """## Limits

- Only the SMAP and MSL recordings in this release; nothing here shows it works on other spacecraft.
- Published critiques say this benchmark has some trivial or mislabeled anomalies.
- Training data is assumed normal, but may contain anomalies.
- The dynamic threshold looks at a window of test errors, so this is not a real-time detector.
- Anomalies inside the first 250 test steps cannot be flagged and count as misses.
- Synthetic spikes and drifts are made up and say nothing about how often real faults look like that.
- The thresholding code has not been compared with the original authors' code by running both.
"""


def shift(flags):
    return [(s + WINDOW, e + WINDOW, score) for s, e, score in flags]


def mean_and_spread(summaries):
    out = {}
    for key in COLUMNS:
        values = [s[key] for s in summaries if s[key] is not None]
        out[key] = [float(np.mean(values)), float(np.std(values))] if values else None
    return out


def cell(value):
    if value is None:
        return "undefined"
    mean, spread = value
    return f"{mean:.3f} ± {spread:.3f}" if spread > 1e-9 else f"{mean:.3f}"


def table(rows):
    lines = ["| Method | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for method, values in rows.items():
        lines.append(f"| {METHODS[method]} | " + " | ".join(cell(values[c]) for c in COLUMNS) + " |")
    return "\n".join(lines)


def plot(cases, path, title):
    if not cases:
        return ""
    figure, axes = plt.subplots(len(cases), 1, figsize=(10, 2.3 * len(cases)), squeeze=False)
    for axis, (channel, values, labels, flags, focus) in zip(axes[:, 0], cases, strict=True):
        low = max(focus[0] - 500, 0)
        high = min(focus[1] + 500, len(values) - 1)
        axis.plot(range(low, high + 1), values[low:high + 1], linewidth=0.8, color="black")
        for spans, color in ((labels, "tab:orange"), (flags, "tab:blue")):
            for start, end, *_ in spans:
                axis.axvspan(start, end, alpha=0.25, color=color)
        axis.set_xlim(low, high)
        axis.set_title(f"{channel}: steps {focus[0]}-{focus[1]}", fontsize=9)
    figure.suptitle(f"{title} (orange = expert label, blue = flagged)")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return f"![{title}]({path.name})\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    labels = load_labels(RAW / "labeled_anomalies.csv")
    pooled = defaultdict(Counter)  # (method, run, group) -> counts
    injected = defaultdict(Counter)  # (fault, seed) -> counts
    skipped, missing, misses, alarms = {}, [], [], []
    early = 0
    for channel, label in sorted(labels.items()):
        train, test = (load_array(RAW / p / f"{channel}.npy", channel, label.spacecraft)
                       for p in ("train", "test"))
        if reason := skip_reason(train, test):
            skipped[channel] = {"reason": reason, "anomalies": len(label.intervals)}
            continue
        files = {seed: CACHE / f"{channel}_seed{seed}.npz" for seed in SEEDS}
        if absent := [s for s, f in files.items() if not f.exists()]:
            missing.append(f"{channel} (seeds {absent})")
            continue
        early += sum(end < WINDOW for _, end in label.intervals)
        fit, val = split_train(train)
        actual, val_actual = test[WINDOW:, 0], val[WINDOW:, 0]

        def score(method, run, flags, label, length):
            counts = count(flags, label.intervals, label.classes, length)
            for group in ("all", label.spacecraft):
                pooled[method, run, group] += counts

        where = (label, len(test))
        score("range", 0, shift(range_flags(fit, test)), *where)
        for seed in SEEDS:
            saved = np.load(files[seed])
            flags = shift(dynamic_flags(saved["test"], actual))
            score("lstm_dynamic", seed, flags, *where)
            score("lstm_fixed", seed,
                  shift(fixed_flags(saved["test"], actual, saved["val"], val_actual)), *where)
            rng = np.random.default_rng([seed, *channel.encode()])
            for draw in range(RANDOM_DRAWS):
                score("random", (seed, draw),
                      shift(random_flags(flags, len(actual), rng)), *where)
            if seed == SEEDS[0]:
                score("linear", 0, shift(dynamic_flags(saved["linear"], actual)), *where)
                spans = [(s, e) for s, e in label.intervals]
                for interval in spans:
                    if not any(f[0] <= interval[1] and interval[0] <= f[1] for f in flags):
                        misses.append((channel, test[:, 0], spans, flags, interval))
                for f in flags:
                    if not any(f[0] <= e and s <= f[1] for s, e in spans):
                        alarms.append((f[2], (channel, test[:, 0], spans, flags, f[:2])))
            if len(val_actual) >= 200:
                clean = dynamic_flags(saved["val"], val_actual)
                for fault in ("spike", "drift"):
                    start, end = saved[f"{fault}_interval"]
                    found = dynamic_flags(saved[fault], saved[f"{fault}_actual"])
                    injected[fault, seed].update(
                        tried=1,
                        found=any(s <= end and start <= e for s, e, _ in found),
                        clean=any(s <= end and start <= e for s, e, _ in clean),
                    )

    results = {}
    for group in ("all", "SMAP", "MSL"):
        rows = {}
        for method in METHODS:
            runs = [summarise(c) for (m, _, g), c in pooled.items() if m == method and g == group]
            if runs:
                rows[method] = mean_and_spread(runs)
        results[group] = rows
    synthetic = {}
    for fault in ("spike", "drift"):
        runs = [c for (f, _), c in injected.items() if f == fault]
        if runs:
            synthetic[fault] = {
                "channels": runs[0]["tried"],
                "detected": float(np.mean([c["found"] / c["tried"] for c in runs])),
                "flagged_on_clean_copy": float(np.mean([c["clean"] / c["tried"] for c in runs])),
            }

    complete = not missing
    metrics = {"complete": complete, "missing": missing, "skipped": skipped,
               "anomalies_in_first_window": early, "expert_labels": results,
               "synthetic": synthetic}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")

    text = ["# Results", ""]
    if not complete:
        text += [f"**INCOMPLETE: {len(missing)} channels not run:** {', '.join(missing)}", ""]
    dropped = sum(v["anomalies"] for v in skipped.values())
    text += [f"Skipped channels: {len(skipped)}, holding {dropped} anomalies."]
    text += [f"- {c}: {v['reason']}" for c, v in skipped.items()]
    text += [f"\nAnomalies inside the first {WINDOW} steps: {early}.",
             "\nMean ± spread over 3 seeds (random: over seeds and draws)."]
    for group, rows in results.items():
        if rows:
            text += [f"\n## Expert labels: {group}\n", table(rows)]
    text += ["\n## Synthetic faults (made up, not expert labels)\n",
             "| Fault | Channels | Detected | Same spot flagged without the fault |",
             "|---|---|---|---|"]
    text += [f"| {k} | {v['channels']} | {v['detected']:.3f} | {v['flagged_on_clean_copy']:.3f} |"
             for k, v in synthetic.items()]
    text += ["\n## Worst cases (primary method, seed 0)\n"]
    misses.sort(key=lambda c: c[4][0] - c[4][1])
    alarms.sort(key=lambda a: -a[0])
    text += [plot(misses[:4], args.out / "misses.png", "Longest missed anomalies"),
             plot([a[1] for a in alarms[:4]], args.out / "false_alarms.png",
                  "Strongest false alarms"), LIMITS]
    (args.out / "report.md").write_text("\n".join(text))
    print(f"Wrote {args.out / 'report.md'} (complete: {complete})")


if __name__ == "__main__":
    main()
