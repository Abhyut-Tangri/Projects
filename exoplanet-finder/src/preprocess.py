"""Download Kepler light curves, flatten, phase-fold and bin into global/local views.

Usage: python -m src.preprocess --n 500   (first N stars, shuffled by fixed seed)
"""
import argparse
import glob
import os
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import lightkurve as lk  # noqa: E402

from src.labels import load_labels  # noqa: E402

G_BINS, L_BINS = 2001, 201
OUT = "data/processed"
CACHE = os.path.expanduser("~/.cache/lightkurve/mastDownload/Kepler")


def bin_view(phase, flux, n_bins, lo, hi):
    """Median-bin flux over phase in [lo, hi]; fill empty bins by interpolation."""
    edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    ok = (phase >= lo) & (phase < hi)
    out = np.full(n_bins, np.nan)
    if not ok.any():
        return None
    med = pd.Series(flux[ok]).groupby(idx[ok]).median()
    out[med.index.values] = med.values
    if np.isnan(out).mean() > 0.5:
        return None
    x = np.arange(n_bins)
    m = ~np.isnan(out)
    return np.interp(x, x[m], out[m])


def normalize(v):
    v = v - np.median(v)
    m = abs(v.min())
    return v / m if m > 0 else v


def process_star(kepid, rows):
    path = f"{OUT}/{kepid}.npz"
    if os.path.exists(path):
        return kepid, "cached"
    sr = lk.search_lightcurve(f"KIC {kepid}", author="Kepler", cadence="long")
    if len(sr) == 0:
        return kepid, "no data"
    lc = None
    for attempt in range(3):
        try:
            lc = sr.download_all(quality_bitmask="default").stitch().remove_nans()
            break
        except Exception:  # corrupt/partial cache file: wipe this star's cache and retry
            for d in glob.glob(f"{CACHE}/kplr{int(kepid):09d}_*"):
                shutil.rmtree(d, ignore_errors=True)
            if attempt == 2:
                raise
    t = lc.time.value
    mask = np.zeros(len(t), bool)
    for _, r in rows.iterrows():
        mask |= lc.create_transit_mask(r.koi_period, r.koi_time0bk, r.koi_duration / 24 * 3)
    flat = lc.flatten(window_length=1001, polyorder=2, mask=mask, break_tolerance=10)
    flat = flat.remove_outliers(sigma_upper=4, sigma_lower=1e9)
    t, f = flat.time.value, flat.flux.value / np.nanmedian(flat.flux.value)
    G, L, labels, names = [], [], [], []
    for _, r in rows.iterrows():
        P, t0, dur = r.koi_period, r.koi_time0bk, r.koi_duration / 24
        ph = ((t - t0 + P / 2) % P) - P / 2  # days, in [-P/2, P/2)
        g = bin_view(ph / P, f, G_BINS, -0.5, 0.5)
        half = min(2 * dur, P / 2)  # +/- 2 durations (4x total width)
        l = bin_view(ph, f, L_BINS, -half, half)
        if g is None or l is None:
            continue
        G.append(normalize(g)); L.append(normalize(l))
        labels.append(r.label); names.append(r.kepoi_name)
    if not G:
        return kepid, "no views"
    np.savez_compressed(path, g=np.array(G, np.float32), l=np.array(L, np.float32),
                        y=np.array(labels), name=np.array(names), kepid=kepid)
    return kepid, f"ok {len(G)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    df = load_labels()
    ids = df.kepid.unique()
    np.random.RandomState(0).shuffle(ids)
    ids = ids[: a.n]
    groups = {k: df[df.kepid == k] for k in ids}
    stats = {}
    prog = open('outputs/progress.log', 'a')  # own handle: libs may close sys.stdout
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process_star, k, groups[k]): k for k in ids}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                _, s = fu.result()
            except Exception as e:  # network/data errors: skip star, retry on rerun
                s = f"err {type(e).__name__}"
            stats[s.split()[0]] = stats.get(s.split()[0], 0) + 1
            if i % 25 == 0:
                prog.write(f'{i} {len(ids)} {stats}\n'); prog.flush()
    prog.write(f"done {stats}\n"); prog.flush()


if __name__ == "__main__":
    main()
