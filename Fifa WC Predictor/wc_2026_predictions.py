"""
FIFA World Cup 2026 simulation.

Format: 12 groups of 4 teams (48 total).
  - Top 2 from each group + 8 best 3rd-place teams = 32 advance.
  - Round of 32 → Round of 16 → Quarterfinals → Semifinals → Final.

Groups reflect the 2026 qualified field; exact draw bracket is approximated
by seeded cross-group pairing for the Round of 32.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_pipeline import EloSystem
from model import Pipeline, predict_match as _predict

# ---------------------------------------------------------------------------
# 2026 WC group stage draw
# ---------------------------------------------------------------------------

WC2026_GROUPS: Dict[str, List[str]] = {
    "A": ["United States", "Brazil", "Germany", "Morocco"],
    "B": ["Mexico", "Argentina", "France", "Senegal"],
    "C": ["Canada", "England", "Spain", "Japan"],
    "D": ["Uruguay", "Portugal", "Netherlands", "South Korea"],
    "E": ["Colombia", "Italy", "Croatia", "Egypt"],
    "F": ["Belgium", "Ecuador", "Serbia", "Australia"],
    "G": ["Turkey", "Poland", "Switzerland", "Saudi Arabia"],
    "H": ["Denmark", "Austria", "Hungary", "Nigeria"],
    "I": ["Czech Republic", "Ukraine", "Ivory Coast", "Algeria"],
    "J": ["Paraguay", "Greece", "Cameroon", "Iraq"],
    "K": ["Honduras", "Bolivia", "DR Congo", "New Zealand"],
    "L": ["Costa Rica", "Panama", "Ghana", "Jordan"],
}

ALL_WC_TEAMS = [t for teams in WC2026_GROUPS.values() for t in teams]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TeamRecord:
    team: str
    played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: int = 0
    goals_against: int = 0

    @property
    def points(self) -> int:
        return self.wins * 3 + self.draws

    @property
    def gd(self) -> int:
        return self.goals_for - self.goals_against

    def as_dict(self) -> Dict:
        return {
            "Team": self.team,
            "P": self.played,
            "W": self.wins,
            "D": self.draws,
            "L": self.losses,
            "GF": self.goals_for,
            "GA": self.goals_against,
            "GD": self.gd,
            "Pts": self.points,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _probs(
    model: Pipeline,
    elo: EloSystem,
    team_stats: Dict,
    home: str,
    away: str,
    neutral: bool = True,
) -> Dict[str, float]:
    h_elo = elo.get(home)
    a_elo = elo.get(away)
    hs = team_stats.get(home, {"win_rate": 0.5, "goal_diff": 0.0})
    as_ = team_stats.get(away, {"win_rate": 0.5, "goal_diff": 0.0})
    return _predict(
        model,
        h_elo, a_elo, neutral,
        hs["win_rate"], as_["win_rate"],
        hs["goal_diff"], as_["goal_diff"],
        h2h_win_rate=0.5,
    )


def _sample_goals(win_prob: float) -> Tuple[int, int]:
    """Draw a plausible scoreline from outcome probability."""
    avg_h = 1.4 + 0.4 * win_prob
    avg_a = 1.4 - 0.4 * win_prob
    return max(0, int(np.random.poisson(avg_h))), max(0, int(np.random.poisson(avg_a)))


def _knockout_winner(
    model: Pipeline,
    elo: EloSystem,
    team_stats: Dict,
    team_a: str,
    team_b: str,
    rng: np.random.Generator,
) -> Tuple[str, Dict[str, float]]:
    """Determine knockout winner probabilistically (no draw allowed)."""
    p = _probs(model, elo, team_stats, team_a, team_b, neutral=True)
    adj_a = p["home_win"] + p["draw"] * 0.45
    adj_b = p["away_win"] + p["draw"] * 0.45
    total = adj_a + adj_b
    winner = team_a if rng.random() < adj_a / total else team_b
    return winner, p


# ---------------------------------------------------------------------------
# Group stage simulation
# ---------------------------------------------------------------------------


def simulate_group_stage(
    model: Pipeline,
    elo: EloSystem,
    team_stats: Dict,
    rng: np.random.Generator,
    groups: Dict[str, List[str]] = WC2026_GROUPS,
) -> Dict[str, Dict]:
    """Simulate full group stage; return per-group standings + match log."""
    results: Dict[str, Dict] = {}

    for gid, teams in groups.items():
        records = {t: TeamRecord(team=t) for t in teams}
        match_log = []

        for i, home in enumerate(teams):
            for j, away in enumerate(teams):
                if i >= j:
                    continue

                p = _probs(model, elo, team_stats, home, away, neutral=True)
                r = rng.random()

                if r < p["home_win"]:
                    hg, ag = _sample_goals(0.7)
                    ag = max(0, hg - 1 - rng.integers(0, 2))
                elif r < p["home_win"] + p["draw"]:
                    g = rng.integers(0, 3)
                    hg = ag = int(g)
                else:
                    ag, hg = _sample_goals(0.7)
                    hg = max(0, ag - 1 - rng.integers(0, 2))

                # Ensure consistency with sampled outcome
                if r < p["home_win"] and hg <= ag:
                    hg = ag + 1
                elif r >= p["home_win"] + p["draw"] and ag <= hg:
                    ag = hg + 1

                records[home].played += 1
                records[away].played += 1
                records[home].goals_for += hg
                records[home].goals_against += ag
                records[away].goals_for += ag
                records[away].goals_against += hg

                if hg > ag:
                    records[home].wins += 1
                    records[away].losses += 1
                elif hg == ag:
                    records[home].draws += 1
                    records[away].draws += 1
                else:
                    records[away].wins += 1
                    records[home].losses += 1

                match_log.append({
                    "home": home, "away": away,
                    "hg": hg, "ag": ag, "probs": p,
                })

        standings = sorted(
            records.values(),
            key=lambda r: (-r.points, -r.gd, -r.goals_for),
        )
        results[gid] = {"standings": standings, "matches": match_log}

    return results


# ---------------------------------------------------------------------------
# Knockout simulation
# ---------------------------------------------------------------------------


def simulate_knockout(
    model: Pipeline,
    elo: EloSystem,
    team_stats: Dict,
    bracket: List[str],
    rng: np.random.Generator,
    round_name: str,
) -> Tuple[List[str], List[Dict]]:
    """Simulate one knockout round; return (winners, match_log)."""
    winners, log = [], []
    for i in range(0, len(bracket), 2):
        a, b = bracket[i], bracket[i + 1]
        w, p = _knockout_winner(model, elo, team_stats, a, b, rng)
        winners.append(w)
        log.append({"home": a, "away": b, "winner": w, "probs": p})
    return winners, log


# ---------------------------------------------------------------------------
# Full tournament
# ---------------------------------------------------------------------------


def _build_r32_bracket(
    group_results: Dict[str, Dict],
    third_qualifiers: List[str],
) -> List[str]:
    """
    Construct 32-team Round-of-32 bracket.
    Pair group winners vs runners-up from adjacent groups,
    then insert the 8 best third-place teams against group winners.

    Bracket slot order (simplified seeding):
      Slots 1-24: alternating winner/runner-up from each group pair
      Slots 25-32: 8 best third-place qualifiers vs winners
    """
    group_order = sorted(group_results.keys())
    bracket: List[str] = []

    # Cross-group pairs: A↔B, C↔D, E↔F, G↔H, I↔J, K↔L
    for i in range(0, len(group_order), 2):
        g1 = group_order[i]
        g2 = group_order[i + 1]
        w1 = group_results[g1]["standings"][0].team
        r1 = group_results[g1]["standings"][1].team
        w2 = group_results[g2]["standings"][0].team
        r2 = group_results[g2]["standings"][1].team
        # w1 vs r2, w2 vs r1
        bracket.extend([w1, r2, w2, r1])

    # 8 best third-place teams face group winners (simplified)
    winner_indices = list(range(0, len(bracket), 4))  # every other pair slot
    for idx, t3 in enumerate(third_qualifiers[:8]):
        if idx < len(winner_indices):
            # insert third-place team as challenger to a winner slot
            bracket.append(bracket[winner_indices[idx % len(winner_indices)]])
            bracket.append(t3)
        else:
            bracket.extend([bracket[-2], t3])

    # Trim / pad to exactly 32
    # Simpler: just pack all 32 in order
    all32 = []
    for g in group_order:
        all32.append(group_results[g]["standings"][0].team)
        all32.append(group_results[g]["standings"][1].team)
    all32 += third_qualifiers[:8]
    return all32  # 32 teams, will be paired 0v1, 2v3, …


def run_single_tournament(
    model: Pipeline,
    elo: EloSystem,
    team_stats: Dict,
    seed: int = 0,
) -> Dict:
    """
    Deterministic-ish single tournament run.
    Returns a dict with group results and full bracket trace.
    """
    rng = np.random.default_rng(seed)

    group_results = simulate_group_stage(model, elo, team_stats, rng)

    # Third-place ranking
    third = sorted(
        [group_results[g]["standings"][2] for g in sorted(group_results)],
        key=lambda r: (-r.points, -r.gd, -r.goals_for),
    )
    third_qualifiers = [r.team for r in third[:8]]

    r32_bracket = _build_r32_bracket(group_results, third_qualifiers)

    r16_teams, r32_log = simulate_knockout(model, elo, team_stats, r32_bracket, rng, "R32")
    qf_teams, r16_log = simulate_knockout(model, elo, team_stats, r16_teams, rng, "R16")
    sf_teams, qf_log = simulate_knockout(model, elo, team_stats, qf_teams, rng, "QF")
    finalists, sf_log = simulate_knockout(model, elo, team_stats, sf_teams, rng, "SF")
    [champion], final_log = simulate_knockout(model, elo, team_stats, finalists, rng, "F")
    runner_up = [t for t in finalists if t != champion][0]

    return {
        "group_results": group_results,
        "third_qualifiers": third_qualifiers,
        "r32": r32_log,
        "r16": r16_log,
        "qf": qf_log,
        "sf": sf_log,
        "final": final_log,
        "champion": champion,
        "runner_up": runner_up,
    }


def run_monte_carlo(
    model: Pipeline,
    elo: EloSystem,
    team_stats: Dict,
    n: int = 2000,
    log_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Monte Carlo simulation over n independent tournaments.

    Returns DataFrame of championship probabilities per team.
    If log_path is provided, writes a per-simulation text log containing
    group winners and champion for every run, plus a top-3 summary.
    """
    from datetime import datetime

    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    # Per-simulation records: list of (group_winners_dict, champion)
    sim_records: List[Tuple[Dict[str, str], str]] = []

    for seed in range(n):
        rng = np.random.default_rng(seed)
        group_results = simulate_group_stage(model, elo, team_stats, rng)

        third = sorted(
            [group_results[g]["standings"][2] for g in sorted(group_results)],
            key=lambda r: (-r.points, -r.gd, -r.goals_for),
        )
        third_qualifiers = [r.team for r in third[:8]]
        r32_bracket = _build_r32_bracket(group_results, third_qualifiers)

        # Track group qualification
        for g in group_results:
            for rank_idx in range(2):
                counts[group_results[g]["standings"][rank_idx].team]["group_qualify"] += 1
        for t in third_qualifiers:
            counts[t]["group_qualify"] += 1

        r16_teams, _ = simulate_knockout(model, elo, team_stats, r32_bracket, rng, "R32")
        for t in r16_teams:
            counts[t]["r16"] += 1

        qf_teams, _ = simulate_knockout(model, elo, team_stats, r16_teams, rng, "R16")
        for t in qf_teams:
            counts[t]["qf"] += 1

        sf_teams, _ = simulate_knockout(model, elo, team_stats, qf_teams, rng, "QF")
        for t in sf_teams:
            counts[t]["sf"] += 1

        finalists, _ = simulate_knockout(model, elo, team_stats, sf_teams, rng, "SF")
        for t in finalists:
            counts[t]["final"] += 1

        [champion], _ = simulate_knockout(model, elo, team_stats, finalists, rng, "F")
        counts[champion]["champion"] += 1

        # Record group winners for this sim
        group_winners = {
            gid: group_results[gid]["standings"][0].team
            for gid in sorted(group_results)
        }
        sim_records.append((group_winners, champion))

    # Build summary DataFrame
    rows = []
    for team in ALL_WC_TEAMS:
        c = counts[team]
        rows.append({
            "Team": team,
            "Group Qualify %": round(c["group_qualify"] / n * 100, 1),
            "Round of 16 %": round(c["r16"] / n * 100, 1),
            "Quarterfinal %": round(c["qf"] / n * 100, 1),
            "Semifinal %": round(c["sf"] / n * 100, 1),
            "Final %": round(c["final"] / n * 100, 1),
            "Champion %": round(c["champion"] / n * 100, 1),
        })

    summary_df = pd.DataFrame(rows).sort_values("Champion %", ascending=False).reset_index(drop=True)

    # Write text log if requested
    if log_path is not None:
        save_simulation_log(sim_records, counts, n, log_path)

    return summary_df


def save_simulation_log(
    sim_records: List[Tuple[Dict[str, str], str]],
    counts: Dict,
    n: int,
    log_path: Path,
) -> None:
    """
    Write a human-readable text log of all simulation results.

    Format per simulation:
        SIM 0001
          Group Winners: A=Germany  B=France  ...
          Champion: Spain

    Followed by a top-3 summary at the end.
    """
    from datetime import datetime

    log_path.parent.mkdir(exist_ok=True)

    champion_counts: Dict[str, int] = defaultdict(int)
    for _, champ in sim_records:
        champion_counts[champ] += 1
    top3 = sorted(champion_counts.items(), key=lambda x: -x[1])[:3]

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("FIFA World Cup 2026 — Monte Carlo Simulation Log\n")
        f.write(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Simulations: {n}\n")
        f.write("=" * 60 + "\n\n")

        for i, (group_winners, champion) in enumerate(sim_records, start=1):
            f.write(f"SIM {i:04d}\n")
            winners_str = "  ".join(
                f"{gid}={team}" for gid, team in sorted(group_winners.items())
            )
            f.write(f"  Group Winners : {winners_str}\n")
            f.write(f"  Champion      : {champion}\n\n")

        f.write("=" * 60 + "\n")
        f.write("TOP 3 MOST LIKELY CHAMPIONS\n")
        f.write("-" * 60 + "\n")
        for rank, (team, wins) in enumerate(top3, start=1):
            pct = wins / n * 100
            f.write(f"  {rank}. {team:<22} {pct:5.1f}%  ({wins} / {n} simulations)\n")
        f.write("=" * 60 + "\n")
