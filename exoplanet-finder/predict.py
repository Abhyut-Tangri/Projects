"""Score a Kepler star's KOIs: python predict.py <kepid> [--views both]"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")
from src.labels import load_labels
from src.model import ExoNet
from src.preprocess import process_star
from src.train import DEV, predict

ap = argparse.ArgumentParser()
ap.add_argument("kepid", type=int)
ap.add_argument("--views", default="both")
a = ap.parse_args()

rows = load_labels()
rows = rows[rows.kepid == a.kepid]
if rows.empty:
    raise SystemExit("kepid not in labeled KOI table (CONFIRMED/FALSE POSITIVE only)")
print(process_star(a.kepid, rows))
d = np.load(f"data/processed/{a.kepid}.npz")
m = ExoNet(a.views in ("both", "global"), a.views in ("both", "local")).to(DEV)
m.load_state_dict(torch.load(f"checkpoints/{a.views}.pt", map_location=DEV))
p = predict(m, d["g"], d["l"])
fig, ax = plt.subplots(len(p), 2, figsize=(9, 2.2 * len(p)), squeeze=False)
for i, (n, pi, y) in enumerate(zip(d["name"], p, d["y"])):
    print(f"{n}: P(planet)={pi:.3f}  catalog={'CONFIRMED' if y else 'FALSE POSITIVE'}")
    ax[i, 0].plot(d["g"][i], ".", ms=1); ax[i, 1].plot(d["l"][i])
    ax[i, 0].set_title(f"{n}  P(planet)={pi:.2f}", fontsize=8)
plt.tight_layout(); plt.savefig(f"outputs/predict_{a.kepid}.png", dpi=90)
print(f"saved outputs/predict_{a.kepid}.png")
