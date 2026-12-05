"""T2.3/T2.4: per-play EP, EPA, WP and WPA, built so they telescope exactly.

Both EPA and WPA are the change in a single state value between consecutive scoreable rows of
a game (home perspective), so sums over a game equal (terminal value - starting value):
    WP value  = P(home wins)                     terminal: 1 / 0 (0.5 if tied or went to OT)
    EP value  = (home - away score) + EP_home    terminal: final score diff
Including the current score margin in the EP value is what makes EPA count points scored on the
play and handle possession changes with no special cases.

Overtime: a game only reaches OT if it is tied at the end of regulation, so regulation WP ends at
0.5 and the EP value ends at the OT-start margin. OT plays themselves get no values (v1).
Not-final games (live): the last play's "after" values are NULL until the game ends.
"""

from __future__ import annotations

from typing import Any, Protocol

import duckdb
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]

from autopsy.analytics.ep_model import is_pat_row
from autopsy.analytics.rows import Rows, load_rows


class _WP(Protocol):
    meta: dict[str, Any]

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class _EP(Protocol):
    pat_ep: float
    conv_ep: float
    meta: dict[str, Any]

    def ep(self, X: np.ndarray) -> np.ndarray: ...


def compute_values(r: Rows, wp: _WP, ep: _EP) -> dict[str, np.ndarray]:
    n = len(r)
    nan = np.full(n, np.nan)
    wp_home, ep_home, phi = nan.copy(), nan.copy(), nan.copy()
    v = r.valid
    if v.any():
        sg = np.where(r.posteam_is_home[v] == 1, 1.0, -1.0)
        p = wp.predict(r.X_wp[v])
        wp_home[v] = np.where(sg == 1.0, p, 1.0 - p)
        ep_pos = ep.ep(r.X_ep[v])
        pat = is_pat_row(r)[v]
        ep_pos = np.where(pat & (r.kind[v] != "conversion"), ep.pat_ep, ep_pos)
        ep_pos = np.where(r.kind[v] == "conversion", ep.conv_ep, ep_pos)
        ep_home[v] = sg * ep_pos
        phi[v] = (r.home_score[v] - r.away_score[v]) + ep_home[v]

    wp_after, phi_after = nan.copy(), nan.copy()
    for s, e in r.games():
        idx = np.flatnonzero(v[s:e]) + s
        if len(idx) == 0:
            continue
        wp_after[idx[:-1]], phi_after[idx[:-1]] = wp_home[idx[1:]], phi[idx[1:]]
        last = idx[-1]
        ot = np.flatnonzero(r.period[s:e] >= 5)
        if r.is_final[s]:
            fh, fa = r.final_home[s], r.final_away[s]
            if len(ot):
                wp_after[last] = 0.5
                phi_after[last] = r.home_score[s + ot[0]] - r.away_score[s + ot[0]]
            else:
                wp_after[last] = 1.0 if fh > fa else (0.0 if fh < fa else 0.5)
                phi_after[last] = fh - fa
    return {
        "wp_home_before": wp_home,
        "wp_home_after": wp_after,
        "wpa_home": wp_after - wp_home,
        "ep_home_before": ep_home,
        "epa_home": phi_after - phi,
    }


def write_values(
    con: duckdb.DuckDBPyConnection,
    r: Rows,
    vals: dict[str, np.ndarray],
    wp_version: str,
    ep_version: str,
) -> int:
    """Replace play_values for every game in ``r`` (idempotent). Returns rows written."""
    keep = r.valid
    cols: dict[str, Any] = {
        "game_id": pa.array(r.game_id[keep]),
        "play_index": pa.array(r.play_index[keep].astype("int32")),
    }
    for k, a in vals.items():
        cols[k] = pa.array(a[keep], from_pandas=True)  # NaN -> NULL
    cols["wp_model_version"] = pa.array([wp_version] * int(keep.sum()))
    cols["ep_model_version"] = pa.array([ep_version] * int(keep.sum()))
    tbl = pa.table(cols)
    con.execute("BEGIN")
    try:
        gids = sorted(set(r.game_id.tolist()))
        con.executemany("DELETE FROM play_values WHERE game_id = ?", [[g] for g in gids])
        con.register("_pv", tbl)
        con.execute("INSERT INTO play_values SELECT * FROM _pv")
        con.unregister("_pv")
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return int(keep.sum())


def compute_and_store(
    con: duckdb.DuckDBPyConnection,
    wp: Any,
    ep: Any,
    *,
    first: int = 0,
    last: int = 9999,
    game_id: str | None = None,
) -> int:
    r = load_rows(con, first, last, game_id)
    vals = compute_values(r, wp, ep)
    return write_values(con, r, vals, wp.meta.get("version", "wp"), ep.meta.get("version", "ep"))
