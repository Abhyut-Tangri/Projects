"""
NBA shooter benchmark profiles.
Data from public basketball biomechanics research, YouTube video frame analysis, ESPN stats.
No paid APIs required.
"""
import json
import os
from typing import Any

_DATA_FILE = os.path.join(os.path.dirname(__file__), "data", "nba_benchmarks.json")

with open(_DATA_FILE, "r") as _f:
    NBA_BENCHMARKS: dict[str, Any] = json.load(_f)


def get_all_benchmarks() -> dict[str, Any]:
    return NBA_BENCHMARKS


def get_benchmarks_summary() -> dict[str, dict]:
    return {
        name: {
            "position": p["position"],
            "height_cm": p["height_cm"],
            "career_3p_percentage": p["career_3p_percentage"],
            "shooting_style": p["shooting_style"],
        }
        for name, p in NBA_BENCHMARKS.items()
    }


def get_player_benchmark(player_name: str) -> dict[str, Any]:
    return NBA_BENCHMARKS.get(player_name, NBA_BENCHMARKS["Klay Thompson"])
