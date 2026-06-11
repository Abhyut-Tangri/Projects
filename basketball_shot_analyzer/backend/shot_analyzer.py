"""
Shot analysis engine.
Compares extracted pose metrics to an NBA benchmark and produces a form grade,
shooting percentage prediction, and prioritised improvement drills.
"""
from __future__ import annotations

from typing import Any

from nba_benchmarks import NBA_BENCHMARKS

# ── Weights (must sum to 1.0) ──────────────────────────────────────────────
METRIC_WEIGHTS: dict[str, float] = {
    "release_height_percent":  0.25,
    "elbow_angle_degrees":     0.20,
    "hip_shoulder_separation": 0.20,
    "leg_drive_angle":         0.15,
    "follow_through_duration": 0.10,
    "wrist_elevation_degrees": 0.10,
}

# Max shooting-accuracy gain (in %) if each metric is corrected to optimal.
# Based on basketball biomechanics research correlations.
METRIC_SHOOTING_IMPACT: dict[str, dict] = {
    "release_height_percent":  {"max_gain": 3.0, "ref_deviation": 0.05},
    "elbow_angle_degrees":     {"max_gain": 2.0, "ref_deviation": 5.0},
    "hip_shoulder_separation": {"max_gain": 2.0, "ref_deviation": 5.0},
    "leg_drive_angle":         {"max_gain": 2.0, "ref_deviation": 10.0},
    "follow_through_duration": {"max_gain": 1.0, "ref_deviation": 0.10},
    "wrist_elevation_degrees": {"max_gain": 1.0, "ref_deviation": 5.0},
    "release_distance_inches": {"max_gain": 1.0, "ref_deviation": 3.0},
}

# Drill library keyed by metric → direction (low/high)
DRILLS: dict[str, dict] = {
    "release_height_percent": {
        "display": "Release Height", "unit": "%", "scale": 100,
        "low": {
            "problem": "Release point is too low — easier to block and produces a flat, low-arc trajectory.",
            "technique": "Release at maximum arm extension, reaching UP rather than forward. Think fingertip snap at peak height.",
            "drill": "Wall shooting: Stand 3 ft from wall, shoot ball to tap a high mark. Emphasise 'reaching for the sky'. 50 reps daily.",
            "cue": "\"Reach for the rim, not toward it\"",
        },
        "high": {
            "problem": "Extreme release height may introduce balance loss or mechanical strain.",
            "technique": "Keep fluid mechanics; avoid over-extending at the cost of balance and lower-body alignment.",
            "drill": "Catch-and-shoot off pass: focus on rhythm and balance over height. 50 reps.",
            "cue": "\"Controlled height, not maximum height\"",
        },
    },
    "elbow_angle_degrees": {
        "display": "Elbow Angle", "unit": "°", "scale": 1,
        "low": {
            "problem": "Elbow too closed at release — restricts power transfer and creates inconsistent arc.",
            "technique": "Maintain a 45–50° elbow angle at release. Visualise the classic 'L-shape' of the shooting arm.",
            "drill": "One-hand form shooting (right hand only) at 5 ft. Watch elbow angle in a mirror. 40 reps.",
            "cue": "\"L-shape arm at release\"",
        },
        "high": {
            "problem": "Elbow over-extends before release — arm straightens too early, reducing control and backspin.",
            "technique": "Keep the guide hand on longer; release later with proper elbow bend maintained through the shot.",
            "drill": "Elbow-tuck drill: shoot with elbow pointed directly at the basket throughout. 30 reps.",
            "cue": "\"Elbow points at target, wrist finishes the job\"",
        },
    },
    "wrist_elevation_degrees": {
        "display": "Wrist Elevation", "unit": "°", "scale": 1,
        "low": {
            "problem": "Wrist angle too flat — ball leaves on a flat trajectory with insufficient arc.",
            "technique": "Cock wrist further back (load the wrist) and snap through with a full follow-through.",
            "drill": "Wrist-snap drill: hold ball at forehead, snap wrist only (no arm movement). 30 reps, then transfer to full shot.",
            "cue": "\"Shoot down through the ball with your wrist\"",
        },
        "high": {
            "problem": "Over-snapping wrist — hyperextension causes inconsistent finger placement at release.",
            "technique": "Smooth, controlled wrist snap. Aim for consistent gentle backspin rather than violent snap.",
            "drill": "Soft-touch shooting: focus on one consistent rotation of backspin from 5 ft. 40 reps.",
            "cue": "\"Smooth snap, not violent snap\"",
        },
    },
    "hip_shoulder_separation": {
        "display": "Hip-Shoulder Separation", "unit": "°", "scale": 1,
        "low": {
            "problem": "Insufficient hip-shoulder separation — losing rotational torque and power.",
            "technique": "Open hips toward basket while keeping shoulders sideways a beat longer, then rotate through.",
            "drill": "Step-and-shoot: step laterally, load hips, then shoot. Focus on hip-first sequence. 40 reps.",
            "cue": "\"Hips lead, shoulders follow\"",
        },
        "high": {
            "problem": "Over-rotation between hips and shoulders — can throw off balance and consistency.",
            "technique": "Keep hips more square to basket; maintain shoulder rotation but reduce overall twist.",
            "drill": "Feet-planted shooting: no lateral movement, minimal hip-shoulder separation. 30 reps.",
            "cue": "\"Stay balanced through the rotation\"",
        },
    },
    "leg_drive_angle": {
        "display": "Leg Drive", "unit": "°", "scale": 1,
        "low": {
            "problem": "Insufficient knee bend — not loading the legs, so shot relies on arm strength alone.",
            "technique": "Bend knees 30–40° before shooting; drive upward to transfer power through the body chain.",
            "drill": "Jump-shot from squat: start lower, drive up, release at peak. 30 reps.",
            "cue": "\"Sit into the shot, then explode\"",
        },
        "high": {
            "problem": "Excessive knee bend — over-loading can hurt balance, timing and arc consistency.",
            "technique": "Reduce knee bend to 30–40° range for controlled, repeatable power.",
            "drill": "Standing form shooting: minimal leg drive from an upright stance. 40 reps.",
            "cue": "\"Controlled power, not maximum power\"",
        },
    },
    "follow_through_duration": {
        "display": "Follow-Through", "unit": "s", "scale": 1,
        "low": {
            "problem": "Follow-through too short — dropping wrist early causes inconsistent release angle and lost backspin.",
            "technique": "Hold follow-through (arm raised, wrist snapped down) for at least 0.4 s after release.",
            "drill": "Frozen follow-through: shoot and freeze arm position until ball hits rim. 30 reps.",
            "cue": "\"Wave goodbye to the ball\"",
        },
        "high": {
            "problem": "Over-exaggerated follow-through may indicate mechanical tension in the shoulder.",
            "technique": "Let arm fall naturally after 0.4–0.5 s; avoid forced hold.",
            "drill": "Relaxed shooting: focus on smooth, natural arm drop after the snap. 30 reps.",
            "cue": "\"Relax after the snap\"",
        },
    },
    "release_distance_inches": {
        "display": "Release Distance", "unit": "\"", "scale": 1,
        "low": {
            "problem": "Ball released too close to body — reduces arc angle and shot control.",
            "technique": "Push ball slightly forward before the upward motion to reach a 12–16\" release point.",
            "drill": "Extension drill: shoot with arm fully extended forward before upward snap. 40 reps.",
            "cue": "\"Reach out before reaching up\"",
        },
        "high": {
            "problem": "Ball too far from body at release — reduces power transfer and control.",
            "technique": "Keep ball closer to body centreline; release at 12–16\" from the shoulder.",
            "drill": "Close-stance shooting: ball starts at chin position, compact stroke. 30 reps.",
            "cue": "\"Power from centre, not from extension\"",
        },
    },
}


# ── Scoring helpers ────────────────────────────────────────────────────────

def _score_metric(value: float, optimal: float, min_v: float, max_v: float) -> float:
    """
    Score 0–100.
    At optimal → 100. At range boundary → 87.5.
    Each additional half-range of deviation subtracts 12.5 points.
    Derived from spec example: release_height 0.85 vs optimal 0.89 (range 0.87–0.91) → score 75.
      half_range = 0.02, deviation = 0.04, normalised = 2 → 100 - 2*12.5 = 75 ✓
    """
    half_range = (max_v - min_v) / 2.0
    if half_range == 0:
        return 100.0 if value == optimal else 50.0
    normalised = abs(value - optimal) / half_range
    return max(0.0, min(100.0, 100.0 - normalised * 12.5))


def _grade(score: float) -> str:
    if score >= 90: return "A"
    if score >= 80: return "B"
    if score >= 70: return "C"
    if score >= 60: return "D"
    return "F"


def _predict_3p(score: float) -> float:
    """predicted_3p% = 20% + (score/100) × 20%  (spec formula)"""
    return 0.20 + (score / 100.0) * 0.20


def _shooting_gain(metric: str, value: float, optimal: float) -> float:
    if metric not in METRIC_SHOOTING_IMPACT:
        return 0.0
    imp = METRIC_SHOOTING_IMPACT[metric]
    deviation = abs(value - optimal)
    raw = (deviation / imp["ref_deviation"]) * imp["max_gain"]
    return round(min(raw, imp["max_gain"] * 1.5), 1)


# ── Public API ─────────────────────────────────────────────────────────────

def analyze(metrics: dict[str, float], player_name: str = "Klay Thompson") -> dict[str, Any]:
    """
    Compare extracted shot metrics against an NBA benchmark.

    Returns:
        Full analysis dict matching the spec return structure.
    """
    if player_name not in NBA_BENCHMARKS:
        player_name = "Klay Thompson"

    benchmark = NBA_BENCHMARKS[player_name]
    optimal_form = benchmark["optimal_form"]

    # ── Per-metric scores ──────────────────────────────────────────────────
    metric_scores: dict[str, float] = {}
    weighted_sum = 0.0
    weight_used = 0.0

    for metric, weight in METRIC_WEIGHTS.items():
        if metric not in metrics or metric not in optimal_form:
            continue
        bench = optimal_form[metric]
        score = _score_metric(metrics[metric], bench["value"], bench["min"], bench["max"])
        metric_scores[metric] = score
        weighted_sum += score * weight
        weight_used += weight

    overall_score = round(weighted_sum / weight_used if weight_used > 0 else 0.0, 1)
    form_grade = _grade(overall_score)
    predicted_3p = _predict_3p(overall_score)

    # ── Improvement areas ─────────────────────────────────────────────────
    improvement_areas: list[dict] = []
    total_gain = 0.0

    # Ordered by weight descending so highest-impact metrics are considered first
    for metric in sorted(METRIC_WEIGHTS, key=lambda m: METRIC_WEIGHTS[m], reverse=True):
        if metric not in metrics or metric not in optimal_form:
            continue
        score = metric_scores.get(metric, 100.0)
        if score >= 92:  # Already near-perfect
            continue

        value = metrics[metric]
        bench = optimal_form[metric]
        deviation = value - bench["value"]
        gain = _shooting_gain(metric, value, bench["value"])
        total_gain += gain

        drill_info = DRILLS.get(metric, {})
        direction = "low" if deviation < 0 else "high"
        drill = drill_info.get(direction, {})

        scale = drill_info.get("scale", 1)
        unit = drill_info.get("unit", "")

        improvement_areas.append({
            "metric": drill_info.get("display", metric),
            "current_value": f"{value * scale:.1f}{unit}",
            "optimal_value": f"{bench['value'] * scale:.1f}{unit}",
            "deviation": f"{deviation * scale:+.1f}{unit}",
            "score": round(score),
            "priority": 0,  # set below after sorting
            "problem": drill.get("problem", ""),
            "technique": drill.get("technique", ""),
            "drill": drill.get("drill", ""),
            "cue": drill.get("cue", ""),
            "expected_shooting_increase_percent": gain,
            "explanation": (
                f"Fixing {drill_info.get('display', metric)} could add "
                f"{gain:.1f}% to your shooting accuracy."
            ),
        })

    # Sort by impact and assign priorities
    improvement_areas.sort(key=lambda x: x["expected_shooting_increase_percent"], reverse=True)
    for i, area in enumerate(improvement_areas):
        area["priority"] = i + 1

    predicted_with_improvements = round(min(predicted_3p + total_gain / 100.0, 0.55), 3)

    # ── Narrative ─────────────────────────────────────────────────────────
    grade_words = {"A": "Excellent", "B": "Good", "C": "Decent", "D": "Below average", "F": "Poor"}
    n = len(improvement_areas)
    top = improvement_areas[0] if improvement_areas else None

    if top:
        overall_feedback = (
            f"Your form is {grade_words.get(form_grade, '')} ({form_grade} grade). "
            f"With {n} specific adjustment{'s' if n != 1 else ''}, you could reach "
            f"{predicted_with_improvements * 100:.1f}% three-point shooting "
            f"(from current {predicted_3p * 100:.1f}% prediction). "
            f"Focus on {top['metric']} first — biggest single impact."
        )
    else:
        overall_feedback = (
            f"Outstanding form! ({form_grade} grade) Your mechanics are nearly perfect. "
            f"Predicted three-point percentage: {predicted_3p * 100:.1f}%."
        )

    summary = (
        f"You're executing {overall_score:.0f}% of NBA-level mechanics. "
        f"Target: A grade (90+) through consistent technique work. "
        f"Timeline: 2–3 weeks of focused practice."
    )

    confidence = round(len(metric_scores) / len(METRIC_WEIGHTS), 2)

    return {
        "form_grade": form_grade,
        "form_score": round(overall_score),
        "predicted_3p_percentage": round(predicted_3p, 3),
        "predicted_with_improvements": predicted_with_improvements,
        "nba_player_compared": player_name,
        "nba_career_percentage": benchmark["career_3p_percentage"],
        "improvement_areas": improvement_areas,
        "overall_feedback": overall_feedback,
        "summary": summary,
        "confidence": confidence,
        "metric_scores": {k: round(v) for k, v in metric_scores.items()},
        "player_info": {
            "name": player_name,
            "position": benchmark["position"],
            "height_cm": benchmark["height_cm"],
            "shooting_style": benchmark["shooting_style"],
        },
    }
