"""
Pose extraction using MediaPipe Pose.
Processes a basketball shot video and returns biomechanical metrics at the release frame.

MediaPipe is imported lazily inside extract_from_video() so the server starts even if
the library has compatibility issues with the current Python version.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

# MediaPipe landmark indices
class LM:
    L_SHOULDER = 11; R_SHOULDER = 12
    L_ELBOW    = 13; R_ELBOW    = 14
    L_WRIST    = 15; R_WRIST    = 16
    L_HIP      = 23; R_HIP      = 24
    L_KNEE     = 25; R_KNEE     = 26
    L_ANKLE    = 27; R_ANKLE    = 28


# ── Geometry helpers ───────────────────────────────────────────────────────

def _angle(p1: tuple, p2: tuple, p3: tuple) -> float:
    """Angle at p2 in degrees, formed by the line p1-p2-p3."""
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=float)
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def _px(landmarks, idx: int, w: int, h: int) -> tuple[float, float]:
    lm = landmarks.landmark[idx]
    return lm.x * w, lm.y * h


# ── Per-frame metric extraction ────────────────────────────────────────────

def _extract_frame_metrics(landmarks, W: int, H: int) -> Optional[dict]:
    try:
        rs = _px(landmarks, LM.R_SHOULDER, W, H)
        ls = _px(landmarks, LM.L_SHOULDER, W, H)
        re = _px(landmarks, LM.R_ELBOW,    W, H)
        rw = _px(landmarks, LM.R_WRIST,    W, H)
        rh = _px(landmarks, LM.R_HIP,      W, H)
        lh = _px(landmarks, LM.L_HIP,      W, H)
        rk = _px(landmarks, LM.R_KNEE,     W, H)
        ra = _px(landmarks, LM.R_ANKLE,    W, H)

        body_h = ra[1] - rs[1]
        if body_h < 10:
            return None

        # 1. Release height: wrist above ankle / body height (0→1 scale)
        release_height_percent = float(np.clip((ra[1] - rw[1]) / body_h, 0.3, 1.3))

        # 2. Elbow angle (shoulder → elbow → wrist)
        elbow_angle = _angle(rs, re, rw)

        # 3. Wrist elevation: forearm angle above horizontal
        dx = rw[0] - re[0]
        dy = re[1] - rw[1]   # positive = wrist above elbow (Y inverted)
        wrist_elev = max(0.0, float(np.degrees(math.atan2(dy, max(abs(dx), 1e-6)))))

        # 4. Hip-shoulder separation
        shoulder_ang = math.degrees(math.atan2(ls[1] - rs[1], rs[0] - ls[0]))
        hip_ang      = math.degrees(math.atan2(lh[1] - rh[1], rh[0] - lh[0]))
        sep = abs(shoulder_ang - hip_ang)
        if sep > 90:
            sep = 180.0 - sep

        # 5. Leg drive: knee bend (0 = straight, higher = more bent)
        leg_drive = 180.0 - _angle(rh, rk, ra)

        # 6. Release distance from shoulder (normalised to ~17" shoulder width)
        shoulder_width_px = max(abs(rs[0] - ls[0]), 1.0)
        release_dist_in   = (abs(rw[0] - rs[0]) / shoulder_width_px) * 17.0

        return {
            "release_height_percent":  round(release_height_percent, 3),
            "elbow_angle_degrees":     round(elbow_angle, 1),
            "wrist_elevation_degrees": round(wrist_elev, 1),
            "hip_shoulder_separation": round(sep, 1),
            "leg_drive_angle":         round(leg_drive, 1),
            "release_distance_inches": round(release_dist_in, 1),
        }
    except Exception:
        return None


# ── Shot detection helpers ─────────────────────────────────────────────────

def _find_release_frame(heights: list[float]) -> int:
    if len(heights) < 3:
        return int(np.argmax(heights)) if heights else 0
    if len(heights) >= 7:
        smooth = np.convolve(heights, np.ones(5) / 5, mode="valid")
        return int(np.argmax(smooth)) + 2
    return int(np.argmax(heights))


def _follow_through(heights: list[float], release_idx: int, fps: float) -> float:
    if release_idx >= len(heights) - 1 or fps <= 0:
        return 0.35
    threshold = heights[release_idx] * 0.85
    frames = 0
    for h in heights[release_idx + 1:]:
        if h >= threshold:
            frames += 1
        else:
            break
    return round(frames / fps, 2)


# ── Public API ─────────────────────────────────────────────────────────────

def extract_from_video(video_path: str) -> dict:
    """
    Run MediaPipe Pose on every frame, find the release frame, and return
    averaged metrics + a confidence score.

    MediaPipe is imported here (lazily) so import errors don't block the server.
    """
    # Lazy imports — lets server start even if mediapipe has install issues
    try:
        import cv2
        import mediapipe as mp

        # Try legacy solutions API first (mediapipe < 0.10.x style)
        try:
            mp_pose = mp.solutions.pose
        except AttributeError:
            return {
                "error": (
                    "MediaPipe pose API unavailable on this Python version. "
                    "Use the /api/analyze/demo endpoint, or install Python 3.10/3.11 "
                    "and recreate the virtual environment."
                ),
                "confidence": 0.0,
            }
    except ImportError:
        return {"error": "mediapipe / opencv not installed.", "confidence": 0.0}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": f"Cannot open video: {video_path}", "confidence": 0.0}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    all_met: list[Optional[dict]] = []
    wrist_h: list[float] = []

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                m = _extract_frame_metrics(res.pose_landmarks, W, H)
                all_met.append(m)
                wrist_h.append(1.0 - res.pose_landmarks.landmark[LM.R_WRIST].y)
            else:
                all_met.append(None)
                wrist_h.append(0.0)

    cap.release()

    valid_count = sum(1 for h in wrist_h if h > 0)
    if valid_count < 5:
        return {
            "error": (
                "Could not detect a person in the video. "
                "Make sure you are fully in frame and well-lit."
            ),
            "confidence": 0.0,
        }

    release_idx = _find_release_frame(wrist_h)

    window = 3
    start  = max(0, release_idx - window)
    end    = min(len(all_met), release_idx + window + 1)
    valid  = [m for m in all_met[start:end] if m is not None]

    if not valid:
        return {"error": "Could not extract metrics at the release point.", "confidence": 0.0}

    avg: dict[str, float] = {}
    for key in valid[0]:
        vals = [m[key] for m in valid if m.get(key) is not None]
        if vals:
            avg[key] = round(float(np.mean(vals)), 3)

    avg["follow_through_duration"] = _follow_through(wrist_h, release_idx, fps)

    rh_vals = [m.get("release_height_percent", 0.0) for m in valid]
    avg["release_consistency_variance"] = (
        round(float(np.std(rh_vals)), 3) if len(rh_vals) > 1 else 0.07
    )

    return {
        "metrics":       avg,
        "release_frame": release_idx,
        "total_frames":  len(all_met),
        "fps":           fps,
        "confidence":    round(valid_count / max(len(wrist_h), 1), 2),
        "error":         None,
    }
