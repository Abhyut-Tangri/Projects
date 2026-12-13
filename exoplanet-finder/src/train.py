"""Train + evaluate. Usage: python -m src.train --views both|global|local [--epochs 40]

Splits by star (kepid) so a star's KOIs never straddle train/val/test.
Writes outputs/<views>_metrics.json, <views>_test_preds.npz and checkpoints/<views>.pt
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.model import ExoNet

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_all(pattern="data/processed/*.npz"):
    G, L, Y, K, N = [], [], [], [], []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        G.append(d["g"]); L.append(d["l"]); Y.append(d["y"]); N.append(d["name"])
        K.append(np.full(len(d["y"]), int(d["kepid"])))
    return (np.concatenate(G), np.concatenate(L), np.concatenate(Y),
            np.concatenate(K), np.concatenate(N))


def split_by_star(kepid, y, seed=0):
    """80/10/10 split over stars, stratified by whether the star has any planet."""
    rng = np.random.RandomState(seed)
    stars = np.unique(kepid)
    has_planet = np.array([y[kepid == s].max() for s in stars])
    assign = {}
    for flag in (0, 1):
        grp = stars[has_planet == flag]
        rng.shuffle(grp)
        a, b = int(0.8 * len(grp)), int(0.9 * len(grp))
        for i, s in enumerate(grp):
            assign[s] = "train" if i < a else "val" if i < b else "test"
    part = np.array([assign[k] for k in kepid])
    return {p: np.where(part == p)[0] for p in ("train", "val", "test")}


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                confusion=confusion_matrix(y, pred).tolist(), n=len(y))


def predict(model, G, L, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(G), bs):
            g = torch.from_numpy(G[i:i + bs]).unsqueeze(1).to(DEV)
            l = torch.from_numpy(L[i:i + bs]).unsqueeze(1).to(DEV)
            out.append(torch.sigmoid(model(g, l)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="both", choices=["both", "global", "local"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--circular", action="store_true", help="wrap padding on global branch")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = a.views + a.tag
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs("outputs", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)

    G, L, Y, K, N = load_all()
    sp = split_by_star(K, Y)
    print({k: (len(v), int(Y[v].sum())) for k, v in sp.items()}, "device", DEV)
    assert not set(K[sp["train"]]) & set(K[sp["test"]]) and not set(K[sp["train"]]) & set(K[sp["val"]])
    res = {}

    # Baseline: logistic regression on concatenated views
    X = np.concatenate([G, L], 1)
    lr = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced").fit(X[sp["train"]], Y[sp["train"]])
    res["logreg_test"] = metrics(Y[sp["test"]], lr.predict_proba(X[sp["test"]])[:, 1])
    print("logreg test", {k: round(v, 3) for k, v in res["logreg_test"].items() if isinstance(v, float)})

    model = ExoNet(a.views in ("both", "global"), a.views in ("both", "local"), circular=a.circular).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ytr = Y[sp["train"]]
    pos_w = torch.tensor((ytr == 0).sum() / max(1, (ytr == 1).sum()), dtype=torch.float32, device=DEV)
    best, bad, path = -1, 0, f"checkpoints/{name}.pt"
    Gtr, Ltr = G[sp["train"]], L[sp["train"]]
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(ytr)); tot = 0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            g, l = Gtr[b].copy(), Ltr[b].copy()
            flip = np.random.rand(len(b)) < 0.5            # time-reversal augmentation
            g[flip] = g[flip][:, ::-1]; l[flip] = l[flip][:, ::-1]
            g = torch.from_numpy(g).unsqueeze(1).to(DEV); l = torch.from_numpy(l).unsqueeze(1).to(DEV)
            y = torch.from_numpy(ytr[b]).float().to(DEV)
            loss = F.binary_cross_entropy_with_logits(model(g, l), y, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        pv = predict(model, G[sp["val"]], L[sp["val"]])
        auc = roc_auc_score(Y[sp["val"]], pv)
        print(f"ep {ep:2d} loss {tot / len(perm):.4f} val_auc {auc:.4f}", flush=True)
        if auc > best:
            best, bad = auc, 0; torch.save(model.state_dict(), path)
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(torch.load(path))
    pt = predict(model, G[sp["test"]], L[sp["test"]])
    res["cnn_val_auc"] = best
    res["cnn_test"] = metrics(Y[sp["test"]], pt)
    print("CNN test", {k: round(v, 3) for k, v in res["cnn_test"].items() if isinstance(v, float)},
          res["cnn_test"]["confusion"])
    json.dump(res, open(f"outputs/{name}_metrics.json", "w"), indent=1)
    np.savez(f"outputs/{name}_test_preds.npz", p=pt, y=Y[sp["test"]], name=N[sp["test"]],
             kepid=K[sp["test"]], idx=sp["test"])


if __name__ == "__main__":
    main()
