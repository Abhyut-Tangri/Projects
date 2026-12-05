"""Tunable decision-layer settings, in one place.

``min_margin``: a gap smaller than this (win-probability points / 100) is never a "clear mistake";
it is reported as within noise. Started at 1.5 points per the review of the wp-v2 run.

``shrink_k``: prior strength for conversion shrinkage, in equivalent attempts. The fitted 4th-down
conversion probability for a situation is averaged with the league-wide 3rd-down conversion rate
for the same yards-to-go and field zone, weighted n_cell : k, where n_cell is the number of
historical 4th-down attempts in that cell. Thin cells (where coaches rarely go, so attempts are
few and selected) lean on the 3rd-down rate, which is not selected. 294 was estimated by method of
moments across 30 (yards-to-go x zone) cells, 2010-2022 (see docs/decision-method.md); 300 rounds it.

``robust_haircut`` / ``extrap_*``: headline per-team costs count only "robust" clear mistakes (when
the better option is "go", it still wins after lowering conversion by ``robust_haircut``); inside
the extrapolated region a +-haircut flip also makes the verdict assumption-sensitive.

``shrink_range``: the verdict is called assumption-sensitive if the best option changes at either
end of this range (roughly 1/3x to 3x the estimate).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionConfig:
    min_margin: float = 0.015
    shrink_k: float = 300.0
    shrink_range: tuple[float, float] = (100.0, 900.0)
    robust_haircut: float = 0.10  # "robust go": go must still win with conversion this much lower
    # most-extrapolated region: own half (yl >= extrap_yl) with short yardage (ytg <= extrap_ytg).
    # Few and selected historical attempts, and coaches almost never go: the model's go-rate there
    # exceeds coaches' by a wide margin and is NOT independently validated.
    extrap_yl: float = 60.0
    extrap_ytg: float = 4.0

    def extrapolated(self, yl: float, ytg: float) -> bool:
        return yl >= self.extrap_yl and ytg <= self.extrap_ytg


DEFAULT = DecisionConfig()
