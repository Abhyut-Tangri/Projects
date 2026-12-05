"""Win-probability evaluation cache.

Profiling showed ~99% of decision-evaluation time is the win-probability model (2,488 trees,
evaluated at 9 score shifts for the smoothing blur) on sampled resulting states, and most of
those states are duplicates: a field-goal miss is 200 copies of one state, kick-return and
failed-conversion states repeat across draws, and decisions in similar spots resample the same
yardlines. ``CachedWP`` (1) predicts each distinct state once per call and (2) remembers results
across calls, and across runs when given a file, keyed by the state AND the model version. So
changing only the decision layer (conversion shrinkage, margins, verdict rules) replays the same
sampled states from the cache and takes minutes.

States are keyed on their float32 bytes; WP inputs are scores, clock seconds, down, yards and
timeouts, so float32 is exact for every value that occurs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autopsy.decisions.framework import WPLike


class CachedWP:
    def __init__(self, wp: WPLike, version: str, path: Path | None = None) -> None:
        self.wp = wp
        self.version = version
        self.path = path
        self._d: dict[bytes, float] = {}
        self._new: dict[bytes, float] = {}
        self.hits = 0
        self.misses = 0
        if path is not None and path.exists():
            z = np.load(path, allow_pickle=False)
            if str(z["version"]) == version:  # a different model version invalidates the file
                keys, vals = z["keys"], z["vals"]
                self._d = {k.tobytes(): float(v) for k, v in zip(keys, vals, strict=True)}

    def predict(self, X: np.ndarray) -> np.ndarray:
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        uniq, inv = np.unique(X32, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        vals = np.empty(len(uniq))
        todo = []
        for i, row in enumerate(uniq):
            v = self._d.get(row.tobytes())
            if v is None:
                todo.append(i)
            else:
                vals[i] = v
        self.hits += len(uniq) - len(todo)
        if todo:
            self.misses += len(todo)
            # predict from the float32-rounded rows so cached and fresh values agree exactly
            pred = self.wp.predict(uniq[todo].astype(np.float64))
            for j, i in enumerate(todo):
                vals[i] = pred[j]
                self._d[uniq[i].tobytes()] = float(pred[j])
                self._new[uniq[i].tobytes()] = float(pred[j])
        return np.asarray(vals[inv])

    def reset_new(self) -> None:
        self._new = {}

    def new_entries(self) -> dict[bytes, float]:
        return self._new

    def merge(self, other: dict[bytes, float]) -> None:
        self.misses += len(other)
        self._d.update(other)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array([np.frombuffer(k, dtype=np.float32) for k in self._d], dtype=np.float32)
        vals = np.array(list(self._d.values()), dtype=np.float64)
        np.savez(self.path, version=np.array(self.version), keys=keys, vals=vals)
