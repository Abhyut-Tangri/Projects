"""Plots from saved test predictions: ROC/PR, confusion examples, gradient saliency.
Usage: python -m src.analyze   (after src.train for views both [and global/local])
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import precision_recall_curve, roc_curve

from src.model import ExoNet
from src.train import DEV, load_all

os.makedirs("outputs", exist_ok=True)
G, L, Y, K, N = load_all()

# Ablation table
rows = []
for v in ("both", "global", "local"):
    f = f"outputs/{v}_metrics.json"
    if os.path.exists(f):
        m = json.load(open(f))["cnn_test"]
        rows.append(f"| CNN {v} | {m['auc']:.3f} | {m['ap']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |")
if os.path.exists("outputs/both_metrics.json"):
    m = json.load(open("outputs/both_metrics.json"))["logreg_test"]
    rows.append(f"| LogReg baseline | {m['auc']:.3f} | {m['ap']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |")
open("outputs/results_table.md", "w").write(
    "| model | AUC | AP | precision | recall |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
print(open("outputs/results_table.md").read())

d = np.load("outputs/both_preds.npz") if os.path.exists("outputs/both_preds.npz") else np.load("outputs/both_test_preds.npz")
p, y, idx = d["p"], d["y"], d["idx"]
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title("ROC (test)")
pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr); ax[1].set_title("Precision-Recall (test)")
plt.tight_layout(); plt.savefig("outputs/curves.png", dpi=90)

# Most confident correct / wrong examples with saliency on the global view
model = ExoNet().to(DEV); model.load_state_dict(torch.load("checkpoints/both.pt", map_location=DEV)); model.eval()
err = np.abs(p - y)
picks = list(np.argsort(err)[:2]) + list(np.argsort(-err)[:2])
fig, ax = plt.subplots(len(picks), 2, figsize=(10, 2.3 * len(picks)))
for r, i in enumerate(picks):
    j = idx[i]
    g = torch.from_numpy(G[j:j + 1]).unsqueeze(1).to(DEV).requires_grad_(True)
    l = torch.from_numpy(L[j:j + 1]).unsqueeze(1).to(DEV).requires_grad_(True)
    model(g, l).sum().backward()
    sal = (g.grad * g.detach()).abs().squeeze().cpu().numpy()      # gradient x input
    sal = uniform_filter1d(sal, 51); sal /= sal.max() + 1e-9  # smooth so regions, not spikes
    ax[r, 0].imshow(sal[None], aspect="auto", cmap="Reds", alpha=0.5, extent=(0, len(sal), -1.1, 1.1))
    ax[r, 0].plot(G[j], ".", ms=1, color="k")
    ax[r, 0].set_title(f"{N[j]} true={y[i]} P(planet)={p[i]:.2f} (red = model attention)", fontsize=8)
    ax[r, 1].plot(L[j])
plt.tight_layout(); plt.savefig("outputs/examples_saliency.png", dpi=90)
print("saved outputs/curves.png, examples_saliency.png, results_table.md")
