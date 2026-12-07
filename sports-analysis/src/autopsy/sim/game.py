"""T4.2: vectorized game simulator (regulation only).

Plays N independent copies of the rest of a game from a given state. All trials advance together,
one play per step, as NumPy arrays; scrimmage plays come from the resampling ``Kernel``, special
teams from ``OutcomeModels``. Everything is from the DECIDER's view (the team that has the ball in
the starting state): ``diff`` is decider minus opponent, ``pos`` is True when the decider has it.

Same seed => same output. A game that reaches 0:00 is a win/loss/tie by score; ties count 0.5 (the
win-probability model treats them the same way). The first play can be forced
(``first="go" | "punt" | "field_goal"``, from a 4th-down state), which is how counterfactuals
are run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from autopsy.decisions.framework import HALF_END, State
from autopsy.decisions.outcomes import OutcomeModels, fg_features
from autopsy.sim.behavior import ONSIDE_WINDOW, Behavior, onside_features, try_features
from autopsy.sim.kernel import Kernel, mode_of
from autopsy.sim.lategame import APPLY_SECS, KNEEL, LateGameModel, late_features
from autopsy.sim.penalty import apply_penalty

MAX_STEPS = 400
FG_MAX_DIST = 66.0


@dataclass
class SimResult:
    win: np.ndarray  # (n,) 1.0 win, 0.5 tie, 0.0 loss for the decider
    final_diff: np.ndarray  # decider minus opponent at the end
    plays: np.ndarray  # plays simulated per trial
    points: np.ndarray  # total points scored by both teams after the starting state

    @property
    def wp(self) -> float:
        return float(self.win.mean())


class Simulator:
    def __init__(
        self,
        kernel: Kernel,
        om: OutcomeModels,
        late: LateGameModel | None = None,
        behavior: Behavior | None = None,
        penalties: bool = False,
    ) -> None:
        """``late``: the pooled late-game behavior model, used in the last five minutes of each
        half for every scrimmage play (calls, kneels, spikes, timeouts, clock). Without it the
        kernel's per-cell late-game pools and kneel table are used (the earlier design)."""
        self.k, self.om, self.late, self.beh = kernel, om, late, behavior
        self.penalties = penalties and kernel.penalty is not None
        self.trace: list[np.ndarray] | None = None  # diagnostics: late-play states when a list
        # punt landing spots by punt yardline (1..99) and a per-situation elapsed-time table
        self._punt = {y: om.punt_samples(float(y)) for y in range(1, 100)}
        self._el = {
            kind: np.array(
                [
                    [om.elapsed_secs(kind, d, 3000.0 if late == 0 else 300.0) for late in (0, 1)]
                    for d in (-1.0, 0.0, 1.0)
                ]
            )
            for kind in ("punt", "fg_made", "fg_miss", "go_td")
        }

    # ---------------- helpers on subsets ----------------
    def _elapsed(self, kind: str, diff: np.ndarray, secs: np.ndarray) -> np.ndarray:
        lead = np.sign(diff).astype(int) + 1
        late = (secs <= 600).astype(int)
        return self._el[kind][lead, late]

    def _kickoff_yl(self, n: int, rng: np.random.Generator) -> np.ndarray:
        ko = self.om.kick_opp_yl
        return rng.choice(ko, size=n) if len(ko) else np.full(n, 75.0)

    def run(
        self,
        s: State,
        n: int = 2000,
        seed: int = 0,
        first: str | None = None,
        start_secs: np.ndarray | None = None,
    ) -> SimResult:
        """``start_secs``: optional per-trial clock at the start (e.g. clock that would have run
        before the next snap); defaults to ``s.secs`` for every trial."""
        # boosted-tree prediction on small batches is ~5x slower with OpenMP threads than without
        with threadpool_limits(limits=1):
            return self._run(s, n, seed, first, start_secs)

    def _run(
        self, s: State, n: int, seed: int, first: str | None, start_secs: np.ndarray | None
    ) -> SimResult:
        rng = np.random.default_rng(seed)
        diff = np.full(n, float(s.score_diff))
        secs = (
            np.full(n, float(s.secs)) if start_secs is None else np.array(start_secs, dtype=float)
        )
        pos = np.ones(n, dtype=bool)  # decider has the ball in the starting state
        down = np.full(n, float(max(s.down, 1)))
        ytg = np.full(n, float(s.ytg))
        yl = np.full(n, float(s.yl))
        first_half = secs > HALF_END
        dec_gets_2h = np.full(n, bool(s.rec2h))  # decider receives the 2nd-half kickoff
        plays = np.zeros(n, dtype=int)
        tot = np.zeros(n)
        to_dec = np.full(n, float(s.to_off))  # timeouts left: decider / opponent
        to_opp = np.full(n, float(s.to_def))
        forced = np.full(n, first is not None)

        for _ in range(MAX_STEPS):
            act = secs > 0
            if not act.any():
                break
            # ---- halftime: first-half clock ran out => kickoff to the 2nd-half receiver
            ht = act & first_half & (secs <= HALF_END)
            if ht.any():
                secs[ht] = HALF_END
                first_half[ht] = False
                to_dec[ht], to_opp[ht] = 3.0, 3.0  # each half starts with three timeouts
                pos[ht] = dec_gets_2h[ht]
                down[ht], yl[ht] = 1.0, self._kickoff_yl(int(ht.sum()), rng)
                ytg[ht] = np.minimum(10.0, yl[ht])
                continue_mask = ~ht
            else:
                continue_mask = np.ones(n, dtype=bool)
            live = act & continue_mask
            if not live.any():
                continue
            plays[live] += 1
            if self.penalties:  # a penalty may nullify this snap and move the ball first
                assert self.k.penalty is not None
                apply_penalty(self.k.penalty, live & ~forced, down, ytg, yl, rng)
            pdiff = np.where(pos, diff, -diff)  # possession team's margin
            trail_has = np.where(diff < 0, to_dec > 0, np.where(diff > 0, to_opp > 0, True))

            # ---- classify the action for each live trial
            four = live & (down == 4)
            action = np.zeros(n, dtype=int)  # 0 scrimmage/go, 1 punt, 2 field goal
            if four.any():
                m4 = mode_of(pdiff[four], secs[four], trail_has[four])
                ch = self.k.fourth_choice(ytg[four], yl[four], m4, rng)
                f = forced[four]
                if first is not None and f.any():
                    ch[f] = {"go": 0, "punt": 1, "field_goal": 2}.get(first, 0)
                dist = yl[four] + 17.0
                ch = np.where((ch == 2) & (dist > FG_MAX_DIST), 0, ch)
                ch = np.where(
                    (ch == 1) & (yl[four] < 30) & ~f, np.where(dist <= FG_MAX_DIST, 2, 0), ch
                )
                action[four] = ch
            if self.late is None and self.k.kneel_p is not None:  # kernel kneel table
                in_half = np.where(secs > HALF_END, secs - HALF_END, secs)
                cand = live & (down <= 3) & (pdiff > 0) & (in_half <= 300.0) & (action == 0)
                if cand.any():
                    ci = np.flatnonzero(cand)
                    pk = self.k.kneel_prob(down[ci], in_half[ci], pdiff[ci])
                    action[ci[rng.random(len(ci)) < pk]] = 3
            forced[live] = False

            # ---- scrimmage plays (including go-for-it on 4th down)
            lw = np.zeros(n, dtype=bool)
            if self.late is not None:
                in_half = np.where(secs > HALF_END, secs - HALF_END, secs)
                lw = live & (action == 0) & (in_half > 0) & (in_half <= APPLY_SECS)
                if lw.any():
                    self._late_play(
                        lw,
                        diff,
                        secs,
                        pos,
                        down,
                        ytg,
                        yl,
                        pdiff,
                        rng,
                        tot,
                        to_dec,
                        to_opp,
                        first_half,
                    )
            sc = live & (action == 0) & ~lw
            if sc.any():
                self._scrimmage(
                    sc,
                    diff,
                    secs,
                    pos,
                    down,
                    ytg,
                    yl,
                    pdiff,
                    rng,
                    tot,
                    trail_has,
                    to_dec,
                    to_opp,
                    first_half,
                )
            # ---- kneels: lose a yard, burn the clock, use a down
            kn = live & (action == 3)
            if kn.any():
                ki = np.flatnonzero(kn)
                el = self.k.kneel_elapsed(
                    np.where(secs[ki] > HALF_END, secs[ki] - HALF_END, secs[ki]), rng
                )
                secs[ki] = np.maximum(secs[ki] - el, 0.0)
                yl[ki] = np.minimum(yl[ki] + 1.0, 99.0)
                down[ki] += 1.0
                ytg[ki] += 1.0
            # ---- punts
            pu = live & (action == 1)
            if pu.any():
                self._punt_play(pu, diff, secs, pos, down, ytg, yl, rng)
            # ---- field goals
            fg = live & (action == 2)
            if fg.any():
                self._field_goal(
                    fg, diff, secs, pos, down, ytg, yl, rng, tot, to_dec, to_opp, first_half
                )

        win = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
        return SimResult(win=win, final_diff=diff, plays=plays, points=tot)

    # ---------------- play types ----------------
    def _scrimmage(
        self,
        m: np.ndarray,
        diff: np.ndarray,
        secs: np.ndarray,
        pos: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        pdiff: np.ndarray,
        rng: np.random.Generator,
        tot: np.ndarray,
        trail_has: np.ndarray,
        to_dec: np.ndarray,
        to_opp: np.ndarray,
        first_half: np.ndarray,
    ) -> None:
        idx = np.flatnonzero(m)
        mode = mode_of(pdiff[idx], secs[idx], trail_has[idx])
        yards, el, turnover, td, used = self.k.sample(down[idx], ytg[idx], yl[idx], mode, rng)
        # a timeout charged between snaps, to the team that called it (if it had one left)
        if used.any():
            pi = pos[idx]
            by_dec = ((used == 1) & pi) | ((used == 2) & ~pi)
            by_opp = ((used == 1) & ~pi) | ((used == 2) & pi)
            to_dec[idx] -= np.where(by_dec & (to_dec[idx] > 0), 1.0, 0.0)
            to_opp[idx] -= np.where(by_opp & (to_opp[idx] > 0), 1.0, 0.0)
        secs[idx] = np.maximum(secs[idx] - el, 0.0)
        self._apply_play(
            idx,
            yards,
            turnover,
            td,
            diff,
            pos,
            down,
            ytg,
            yl,
            rng,
            tot,
            secs,
            to_dec,
            to_opp,
            first_half,
        )

    def _late_play(
        self,
        m: np.ndarray,
        diff: np.ndarray,
        secs: np.ndarray,
        pos: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        pdiff: np.ndarray,
        rng: np.random.Generator,
        tot: np.ndarray,
        to_dec: np.ndarray,
        to_opp: np.ndarray,
        first_half: np.ndarray,
    ) -> None:
        """One scrimmage play in the last five minutes of a half, from the pooled late-game
        model: call (run / pass in bounds or out / incomplete / kneel / spike) -> yards ->
        timeout after the play -> clock used. Rules: timeouts need a timeout left; kneels and
        spikes need a down to spare; the kneel clock arithmetic enters as a model feature."""
        late = self.late
        assert late is not None
        idx = np.flatnonzero(m)
        pi = pos[idx]
        in_half = np.where(secs[idx] > HALF_END, secs[idx] - HALF_END, secs[idx])
        pto = np.where(pi, to_dec[idx], to_opp[idx])
        dto = np.where(pi, to_opp[idx], to_dec[idx])
        F = late_features(
            pdiff[idx], in_half, ~first_half[idx], pto, dto, down[idx], ytg[idx], yl[idx]
        )
        if self.trace is not None:
            self.trace.append(F.copy())
        cls = late.draw_class(F, down[idx], in_half, rng)
        yards, turnover, td = late.draw_play(
            cls, (pdiff[idx] >= 0).astype(int), down[idx], ytg[idx], yl[idx], rng
        )
        yards = np.where(cls == KNEEL, -1.0, yards)  # a kneel loses a yard; a spike gains none
        new_yl = yl[idx] - yards
        first_down = (yards >= ytg[idx]) & ~turnover
        ends = turnover | td | (new_yl <= 0) | (new_yl >= 100)
        to = late.draw_timeout(F, cls, yards, first_down, ends, rng)
        el = late.draw_elapsed(F, cls, yards, first_down, ends, to, rng)
        # a timeout is charged to the team that called it
        off_to, def_to = to == 1, to == 2
        dec_off = pi
        to_dec[idx] -= np.where((off_to & dec_off) | (def_to & ~dec_off), 1.0, 0.0)
        to_opp[idx] -= np.where((off_to & ~dec_off) | (def_to & dec_off), 1.0, 0.0)
        secs[idx] = np.maximum(secs[idx] - el, 0.0)
        self._apply_play(
            idx,
            yards,
            turnover,
            td,
            diff,
            pos,
            down,
            ytg,
            yl,
            rng,
            tot,
            secs,
            to_dec,
            to_opp,
            first_half,
        )

    def _apply_play(
        self,
        idx: np.ndarray,
        yards: np.ndarray,
        turnover: np.ndarray,
        td: np.ndarray,
        diff: np.ndarray,
        pos: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        rng: np.random.Generator,
        tot: np.ndarray,
        secs: np.ndarray,
        to_dec: np.ndarray,
        to_opp: np.ndarray,
        first_half: np.ndarray,
    ) -> None:
        """Score, possession and down/distance after a scrimmage play with these results."""
        om = self.om
        new_yl = yl[idx] - yards
        off_td = (td & ~turnover) | (new_yl <= 0)
        def_td = td & turnover
        safety = (~off_td) & (~turnover) & (new_yl >= 100)
        conv = (yards >= ytg[idx]) & ~turnover
        # touchdowns: 6 + extra point (empirical rate), then kickoff to the other team
        xp = rng.random(len(idx)) < om.p_xp
        pts = 6.0 + xp
        scored = off_td | def_td
        if self.beh is not None and scored.any():
            # two-point strategy from observed behavior; conversion rates are the league rates
            si = np.flatnonzero(scored)
            gi = idx[si]
            off_margin = np.where(pos[gi], diff[gi], -diff[gi])
            sc_margin = np.where(off_td[si], off_margin, -off_margin) + 6.0
            sc_is_dec = np.where(off_td[si], pos[gi], ~pos[gi])
            F = try_features(
                sc_margin,
                secs[gi],
                ~first_half[gi],
                np.where(sc_is_dec, to_dec[gi], to_opp[gi]),
                np.where(sc_is_dec, to_opp[gi], to_dec[gi]),
            )
            go2 = rng.random(len(si)) < self.beh.p_two(F)
            ok = rng.random(len(si)) < np.where(go2, om.p_two, om.p_xp)
            pts[si] = 6.0 + np.where(go2, 2.0 * ok, 1.0 * ok)
        # offense scored
        sgn = np.where(pos[idx], 1.0, -1.0)
        diff[idx] += np.where(off_td, sgn * pts, 0.0)
        diff[idx] += np.where(def_td, -sgn * pts, 0.0)
        diff[idx] += np.where(safety, -sgn * 2.0, 0.0)
        tot[idx] += np.where(off_td | def_td, pts, 0.0) + np.where(safety, 2.0, 0.0)
        # kickoff after an offensive TD or a safety: the scoring side receives (opponent / the
        # defense); after a defensive TD the defense kicks, so the original offense receives
        recv_dec = np.where(def_td, pos[idx], ~pos[idx])
        kick = off_td | def_td | safety
        k_idx = idx[kick]
        if len(k_idx):
            self._kickoff(
                k_idx,
                recv_dec[kick],
                scored[kick],
                diff,
                secs,
                pos,
                down,
                ytg,
                yl,
                to_dec,
                to_opp,
                first_half,
                rng,
            )
        # turnovers (not TD): opponent takes over at the spot
        t = turnover & ~def_td
        t_idx = idx[t]
        if len(t_idx):
            spot = np.clip(100.0 - yl[t_idx], 1.0, 99.0)
            pos[t_idx] = ~pos[t_idx]
            down[t_idx] = 1.0
            yl[t_idx] = spot
            ytg[t_idx] = np.minimum(10.0, spot)
        # ordinary plays
        rest = ~(kick | t)
        r_idx = idx[rest]
        if len(r_idx):
            nyl = np.clip(new_yl[rest], 1.0, 99.0)
            c = conv[rest]
            nd = np.where(c, 1.0, down[r_idx] + 1.0)
            ny = np.where(c, np.minimum(10.0, nyl), ytg[r_idx] - yards[rest])
            tod = nd > 4  # turnover on downs
            flip = r_idx[tod]
            pos[flip] = ~pos[flip]
            spot = np.clip(100.0 - nyl[tod], 1.0, 99.0)
            yl[r_idx] = nyl
            down[r_idx] = nd
            ytg[r_idx] = ny
            down[flip] = 1.0
            yl[flip] = spot
            ytg[flip] = np.minimum(10.0, spot)

    def _kickoff(
        self,
        g: np.ndarray,
        recv_dec: np.ndarray,
        onside_ok: np.ndarray,
        diff: np.ndarray,
        secs: np.ndarray,
        pos: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        to_dec: np.ndarray,
        to_opp: np.ndarray,
        first_half: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        """Kickoff after a score. ``recv_dec``: the decider receives. With the behavior model,
        the kicking team may try an onside kick (when teams do, in the last ten minutes of a
        half) and recover it at the observed rate."""
        new_pos = recv_dec.copy()
        new_yl = self._kickoff_yl(len(g), rng)
        b = self.beh
        if b is not None and len(b.recover_yl) and len(b.fail_yl):
            in_half = np.where(secs[g] > HALF_END, secs[g] - HALF_END, secs[g])
            w = np.flatnonzero(onside_ok & (in_half > 0) & (in_half <= ONSIDE_WINDOW))
            if len(w):
                gw, rd = g[w], recv_dec[w]
                F = onside_features(
                    np.where(rd, diff[gw], -diff[gw]),
                    in_half[w],
                    ~first_half[gw],
                    np.where(rd, to_dec[gw], to_opp[gw]),
                    np.where(rd, to_opp[gw], to_dec[gw]),
                )
                on = rng.random(len(w)) < b.p_onside(F)
                rec = on & (rng.random(len(w)) < b.p_recover)
                fail = on & ~rec
                if rec.any():
                    new_pos[w[rec]] = ~recv_dec[w[rec]]  # the kicking team keeps the ball
                    new_yl[w[rec]] = rng.choice(b.recover_yl, size=int(rec.sum()))
                if fail.any():
                    new_yl[w[fail]] = rng.choice(b.fail_yl, size=int(fail.sum()))
        pos[g] = new_pos
        down[g] = 1.0
        yl[g] = np.clip(new_yl, 1.0, 99.0)
        ytg[g] = np.minimum(10.0, yl[g])

    def _punt_play(
        self,
        m: np.ndarray,
        diff: np.ndarray,
        secs: np.ndarray,
        pos: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        idx = np.flatnonzero(m)
        el = self._elapsed("punt", np.where(pos[idx], diff[idx], -diff[idx]), secs[idx])
        secs[idx] = np.maximum(secs[idx] - el, 0.0)
        opp = np.empty(len(idx))
        keys = np.clip(np.rint(yl[idx]).astype(int), 1, 99)
        for y in np.unique(keys):
            sel = keys == y
            opp[sel] = rng.choice(self._punt[int(y)], size=int(sel.sum()))
        pos[idx] = ~pos[idx]
        down[idx] = 1.0
        yl[idx] = opp
        ytg[idx] = np.minimum(10.0, opp)

    def _field_goal(
        self,
        m: np.ndarray,
        diff: np.ndarray,
        secs: np.ndarray,
        pos: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        rng: np.random.Generator,
        tot: np.ndarray,
        to_dec: np.ndarray,
        to_opp: np.ndarray,
        first_half: np.ndarray,
    ) -> None:
        om = self.om
        idx = np.flatnonzero(m)
        pos_before = pos[idx].copy()
        dist = yl[idx] + 17.0
        p = om.fg.p(fg_features(dist))
        made = rng.random(len(idx)) < p
        pdiff = np.where(pos[idx], diff[idx], -diff[idx])
        el = np.where(
            made,
            self._elapsed("fg_made", pdiff, secs[idx]),
            self._elapsed("fg_miss", pdiff, secs[idx]),
        )
        secs[idx] = np.maximum(secs[idx] - el, 0.0)
        sgn = np.where(pos[idx], 1.0, -1.0)
        diff[idx] += np.where(made, sgn * 3.0, 0.0)
        tot[idx] += np.where(made, 3.0, 0.0)
        # made: kickoff to the opponent; missed: opponent takes over at the kick spot
        new_pos = ~pos[idx]
        spot = np.minimum(80.0, 93.0 - yl[idx])
        ko = self._kickoff_yl(len(idx), rng)
        new_yl = np.where(made, ko, np.clip(spot, 1.0, 99.0))
        pos[idx] = new_pos
        down[idx] = 1.0
        yl[idx] = new_yl
        ytg[idx] = np.minimum(10.0, new_yl)
        if self.beh is not None and made.any():  # a trailing team may try an onside kick
            self._kickoff(
                idx[made],
                ~pos_before[made],
                np.ones(int(made.sum()), dtype=bool),
                diff,
                secs,
                pos,
                down,
                ytg,
                yl,
                to_dec,
                to_opp,
                first_half,
                rng,
            )
