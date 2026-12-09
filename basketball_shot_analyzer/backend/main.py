"""
FastAPI backend – Basketball Shot Analyzer.
"""
from __future__ import annotations

import os
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from nba_benchmarks import NBA_BENCHMARKS, get_benchmarks_summary
from shot_analyzer import analyze
import pose_extractor

app = FastAPI(title="Basketball Shot Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/benchmarks")
def get_benchmarks():
    """Return NBA benchmark player list and summary profiles."""
    return {
        "players": list(NBA_BENCHMARKS.keys()),
        "profiles": get_benchmarks_summary(),
    }


@app.post("/api/analyze")
async def analyze_shot(
    video: UploadFile = File(...),
    player: str = Form(default="Klay Thompson"),
):
    """
    Analyze a basketball shot video.

    Accepts multipart/form-data with:
      - video: video file (mp4, mov, avi, webm)
      - player: NBA benchmark player name (default: Klay Thompson)

    Returns a full analysis with form grade, shooting-% prediction, and improvement drills.
    """
    ext = os.path.splitext(video.filename or "shot.mp4")[1] or ".mp4"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        content = await video.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        extraction = pose_extractor.extract_from_video(tmp_path)

        if extraction.get("error"):
            raise HTTPException(status_code=422, detail=extraction["error"])

        if player not in NBA_BENCHMARKS:
            player = "Klay Thompson"

        result = analyze(extraction["metrics"], player)
        result["video_confidence"] = extraction["confidence"]
        result["extracted_metrics"] = extraction["metrics"]

        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.post("/api/analyze/demo")
def analyze_demo(player: str = "Klay Thompson"):
    """
    Return a demo analysis result without requiring a real video.
    Useful for frontend development.
    """
    demo_metrics = {
        "release_height_percent":  0.85,
        "elbow_angle_degrees":     44.0,
        "wrist_elevation_degrees": 32.0,
        "hip_shoulder_separation": 14.0,
        "leg_drive_angle":         22.0,
        "release_distance_inches": 11.0,
        "follow_through_duration": 0.28,
    }
    result = analyze(demo_metrics, player)
    result["video_confidence"] = 0.85
    result["extracted_metrics"] = demo_metrics
    result["is_demo"] = True
    return JSONResponse(content=result)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
