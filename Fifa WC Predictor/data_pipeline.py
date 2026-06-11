"""
Data pipeline: loading historical international results, computing Elo ratings,
and building the ML feature matrix in a single chronological pass.
"""

from __future__ import annotations

import io
import json
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DATA_URL = (
    "https://raw.githubusercontent.com/martj42/international_results"
    "/master/results.csv"
)
DATA_DIR = Path("data")
MODELS_DIR = Path("models")

FEATURE_COLS = [
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_advantage",
    "home_win_rate",
    "away_win_rate",
    "form_diff",
    "home_goal_diff",
    "away_goal_diff",
    "h2h_win_rate",
]
TARGET_COL = "outcome"

# Country name aliases: dataset name → canonical name used in WC groups
NAME_ALIASES: Dict[str, str] = {
    "South Korea": "South Korea",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "USA": "United States",
    "US": "United States",
    "Ivory Coast": "Ivory Coast",
    "Côte d'Ivoire": "Ivory Coast",
    "Congo DR": "DR Congo",
    "Congo, Democratic Republic of the": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Czech Republic": "Czech Republic",
    "Czechia": "Czech Republic",
    "Northern Ireland": "Northern Ireland",
    "Kyrgyz Republic": "Kyrgyzstan",
}


def _normalize_team(name: str) -> str:
    return NAME_ALIASES.get(name, name)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def download_data() -> pd.DataFrame:
    """Fetch international match results from GitHub and cache locally."""
    log.info("Downloading match data …")
    DATA_DIR.mkdir(exist_ok=True)
    resp = requests.get(DATA_URL, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.to_csv(DATA_DIR / "results.csv", index=False)
    log.info("Downloaded %d matches.", len(df))
    return df


def load_data(force_download: bool = False) -> pd.DataFrame:
    """Return cleaned match dataframe (downloads on first call)."""
    cache = DATA_DIR / "results.csv"
    if cache.exists() and not force_download:
        df = pd.read_csv(cache)
        log.info("Loaded %d matches from cache.", len(df))
    else:
        df = download_data()

    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].fillna(False).astype(bool)
    df["tournament"] = df["tournament"].fillna("Friendly").astype(str)
    df["home_team"] = df["home_team"].apply(_normalize_team)
    df["away_team"] = df["away_team"].apply(_normalize_team)
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Elo rating system
# ---------------------------------------------------------------------------


class EloSystem:
    """
    World Football Elo system with tournament importance weighting
    and goal-difference multiplier.
    """

    K_BASE: float = 32.0
    HOME_ADV: float = 100.0
    INITIAL: float = 1500.0

    _TOURNAMENT_K: Dict[str, float] = {
        "world cup": 2.0,
        "euro": 1.75,
        "copa america": 1.75,
        "asian cup": 1.5,
        "africa cup": 1.5,
        "gold cup": 1.25,
        "nations league": 1.2,
        "qualification": 1.0,
        "friendly": 0.5,
    }

    def __init__(self) -> None:
        self.ratings: Dict[str, float] = {}

    def get(self, team: str) -> float:
        return self.ratings.get(team, self.INITIAL)

    def _expected(self, ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def _k(self, tournament: str, goal_diff: int) -> float:
        tl = tournament.lower()
        k_mult = next((v for kw, v in self._TOURNAMENT_K.items() if kw in tl), 1.0)
        if goal_diff <= 1:
            gd_mult = 1.0
        elif goal_diff == 2:
            gd_mult = 1.5
        elif goal_diff == 3:
            gd_mult = 1.75
        else:
            gd_mult = min(1.75 + (goal_diff - 3) * 0.05, 2.0)
        return self.K_BASE * k_mult * gd_mult

    def update(
        self,
        home: str,
        away: str,
        hs: int,
        as_: int,
        neutral: bool,
        tournament: str,
    ) -> Tuple[float, float]:
        """Update ratings; return (home_rating_before, away_rating_before)."""
        h0 = self.get(home)
        a0 = self.get(away)

        h_adj = h0 + (0.0 if neutral else self.HOME_ADV)
        exp_h = self._expected(h_adj, a0)

        act_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)

        k = self._k(tournament, abs(hs - as_))
        self.ratings[home] = h0 + k * (act_h - exp_h)
        self.ratings[away] = a0 + k * ((1.0 - act_h) - (1.0 - exp_h))
        return h0, a0

    def save(self, path: Path = MODELS_DIR / "elo_ratings.pkl") -> None:
        path.parent.mkdir(exist_ok=True)
        joblib.dump(self.ratings, path)
        log.info("Saved Elo ratings (%d teams).", len(self.ratings))

    @classmethod
    def load(cls, path: Path = MODELS_DIR / "elo_ratings.pkl") -> EloSystem:
        obj = cls()
        obj.ratings = joblib.load(path)
        return obj

    def ranked_table(self) -> pd.DataFrame:
        rows = sorted(self.ratings.items(), key=lambda x: -x[1])
        return pd.DataFrame(rows, columns=["team", "elo"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def _form_stats(buf: deque, team: str) -> Tuple[float, float]:
    """Compute (win_rate, avg_goal_diff) from a rolling match buffer."""
    if not buf:
        return 0.5, 0.0
    pts, gds = [], []
    for home, away, hs, as_ in buf:
        gd = (hs - as_) if home == team else (as_ - hs)
        pts.append(1.0 if gd > 0 else (0.5 if gd == 0 else 0.0))
        gds.append(gd)
    return float(np.mean(pts)), float(np.mean(gds))


def build_features(
    df: pd.DataFrame,
    start_year: int = 2000,
) -> Tuple[pd.DataFrame, EloSystem]:
    """
    Single-pass chronological scan: compute Elo + form features for every
    match from start_year onward.  Returns (feature_df, fitted EloSystem).
    """
    log.info("Building features from %d total matches (start_year=%d)…", len(df), start_year)
    elo = EloSystem()
    start_ts = pd.Timestamp(f"{start_year}-01-01")

    recent: Dict[str, deque] = defaultdict(lambda: deque(maxlen=7))
    h2h: Dict[Tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=10))

    rows: List[Tuple] = []

    for rec in df.itertuples(index=False):
        date: pd.Timestamp = rec.date
        home: str = rec.home_team
        away: str = rec.away_team
        hs: int = rec.home_score
        as_: int = rec.away_score
        neutral: bool = bool(rec.neutral)
        tournament: str = str(rec.tournament)

        h_elo = elo.get(home)
        a_elo = elo.get(away)

        if date >= start_ts:
            h_wr, h_gd = _form_stats(recent[home], home)
            a_wr, a_gd = _form_stats(recent[away], away)

            pair = (min(home, away), max(home, away))
            h2h_buf = h2h[pair]
            if h2h_buf:
                h2h_pts = []
                for hm, aw, hg, ag in h2h_buf:
                    gd = (hg - ag) if hm == home else (ag - hg)
                    h2h_pts.append(1.0 if gd > 0 else (0.5 if gd == 0 else 0.0))
                h2h_wr = float(np.mean(h2h_pts))
            else:
                h2h_wr = 0.5

            outcome = 2 if hs > as_ else (1 if hs == as_ else 0)

            rows.append((
                date, home, away, hs, as_, tournament,
                h_elo, a_elo, h_elo - a_elo,
                0 if neutral else 1,
                h_wr, a_wr, h_wr - a_wr,
                h_gd, a_gd, h2h_wr,
                outcome,
            ))

        # Update buffers AFTER snapshotting features (no look-ahead)
        record = (home, away, hs, as_)
        recent[home].append(record)
        recent[away].append(record)
        h2h[(min(home, away), max(home, away))].append(record)
        elo.update(home, away, hs, as_, neutral, tournament)

    cols = [
        "date", "home_team", "away_team", "home_score", "away_score", "tournament",
        "home_elo", "away_elo", "elo_diff", "home_advantage",
        "home_win_rate", "away_win_rate", "form_diff",
        "home_goal_diff", "away_goal_diff", "h2h_win_rate",
        "outcome",
    ]
    feat_df = pd.DataFrame(rows, columns=cols)
    log.info("Feature matrix: %d rows.", len(feat_df))
    return feat_df, elo


# ---------------------------------------------------------------------------
# Team stats helper
# ---------------------------------------------------------------------------


def compute_team_stats(features_df: pd.DataFrame, elo: EloSystem) -> Dict[str, Dict]:
    """Return a per-team stats dict used by the WC simulator."""
    stats: Dict[str, Dict] = {}
    for team in elo.ratings:
        mask = (features_df["home_team"] == team) | (features_df["away_team"] == team)
        recent = features_df[mask].tail(7)
        if recent.empty:
            stats[team] = {"win_rate": 0.5, "goal_diff": 0.0}
            continue
        pts, gds = [], []
        for row in recent.itertuples(index=False):
            gd = (row.home_score - row.away_score) if row.home_team == team else (row.away_score - row.home_score)
            pts.append(1.0 if gd > 0 else (0.5 if gd == 0 else 0.0))
            gds.append(gd)
        stats[team] = {
            "win_rate": float(np.mean(pts)),
            "goal_diff": float(np.mean(gds)),
        }
    return stats


def get_h2h_record(
    df: pd.DataFrame, team_a: str, team_b: str, n: int = 10
) -> pd.DataFrame:
    """Return last n head-to-head matches between two teams."""
    mask = (
        ((df["home_team"] == team_a) & (df["away_team"] == team_b))
        | ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    )
    return df[mask].tail(n)[["date", "home_team", "away_team", "home_score", "away_score", "tournament"]].copy()
