"""FastAPI app: a thin HTTP layer over ``autopsy.service.Engine`` (the same functions the CLI
calls, so the numbers are identical). Local use only: no auth, binds to localhost by default."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from autopsy.service import Engine, NotFound


class Game(BaseModel):
    game_id: str
    season: int
    week: int | None
    home_team: str
    away_team: str
    home_score: int | None
    away_score: int | None
    status: str


class WPPoint(BaseModel):
    play_index: int
    period: int
    clock_seconds: float | None
    game_seconds_remaining: float
    elapsed_seconds: float
    wp_home_before: float
    wp_home_after: float
    home_score: int | None
    away_score: int | None


class WPResponse(BaseModel):
    game: Game
    points: list[WPPoint]
    note: str


class KeyPlay(BaseModel):
    play_index: int
    period: int
    clock_seconds: float | None
    team_benefited: str | None
    wpa_home: float
    wp_home_before: float
    wp_home_after: float
    description: str | None


class KeyPlaysResponse(BaseModel):
    game: Game
    plays: list[KeyPlay]


class FourthDown(BaseModel):
    play_index: int
    team: str
    period: int
    actual: str
    alternatives: list[str]
    ytg: float
    yardline_100: float
    score_diff: float
    secs_remaining: float


class MomentumRun(BaseModel):
    team: str
    wp_shift_for_team: float
    first_drive: int
    last_drive: int


class DecisionPoint(BaseModel):
    play_index: int
    period: int
    clock_seconds: float | None
    team: str | None
    decision: str
    actual: str
    leverage: float
    judged: bool


class ReportResponse(BaseModel):
    game: Game
    top_plays: list[KeyPlay]
    momentum_runs: list[MomentumRun]
    decision_points: list[DecisionPoint]
    fourth_down_decisions: list[FourthDown]
    note: str


class WhatIfRequest(BaseModel):
    game_id: str
    play: int = Field(description="play_index of the 4th-down decision")
    decision: Literal["go", "punt", "field_goal"]
    n: int = Field(20000, ge=200, le=200000, description="simulated games per option")
    seed: int = 0
    param_draws: int = Field(30, ge=0, le=100)


class WhatIfState(BaseModel):
    down: int
    ytg: float
    yardline_100: float
    score_diff: float
    secs_remaining: float
    timeouts_offense: int
    timeouts_defense: int


class WhatIfResponse(BaseModel):
    game_id: str
    play_index: int
    team: str
    actual: str
    alternative: str
    state: WhatIfState
    n: int
    seed: int
    label: str
    notes: list[str]
    late_game_caveat: str | None
    wp_alt: float
    wp_actual: float
    wp_alt_ci95: list[float]
    delta: float
    delta_ci80: list[float]
    delta_ci95: list[float]
    p_alt_better: float
    delta_quantiles: list[float]
    param_draws: int
    param_ci80: list[float] | None
    param_ci95: list[float] | None
    param_mean: float | None
    param_sd: float | None
    param_p_alt_better: float | None
    param_wp_alt_ci95: list[float] | None
    headline_interval80: list[float]
    headline_interval95: list[float]
    real_outcome: float
    cached: bool


class TimeoutsRequest(BaseModel):
    game_id: str
    missed: bool = False
    n: int = Field(10000, ge=200, le=100000)
    seed: int = 0
    param_draws: int = Field(10, ge=0, le=100)


class TimeoutItem(BaseModel):
    play_index: int
    next_index: int
    team: str
    caller: str
    actual: str
    clock_in_half: float
    margin: float
    wp_call: float
    wp_no_call: float
    delta: float
    delta_ci80: list[float]
    delta_ci95: list[float]
    param_ci80: list[float] | None
    param_ci95: list[float] | None
    interval80: list[float]
    clock_saved_seconds: float
    confidence: str
    caveat: str
    low_confidence: bool
    in_team_totals: bool


class TimeoutsResponse(BaseModel):
    game: Game
    n: int
    seed: int
    param_draws: int
    label: str
    understated: str
    excluded_from_team_totals: bool
    decisions: list[TimeoutItem]
    cached: bool


def create_app(engine: Engine, web_dir: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="Game Autopsy",
        version="0.1",
        description="Local-only NFL game analysis. What-if and timeout results are "
        "model-based estimates with intervals, not observations.",
    )

    def guard(fn: Any, *a: Any, **k: Any) -> Any:
        # one DuckDB cursor per request: the UI fires several requests at once and a connection
        # refuses concurrent calls ("connection is busy"); cursors share the same database
        eng = replace(engine, con=engine.con.cursor())
        try:
            return getattr(eng, fn.__name__)(*a, **k)
        except NotFound as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_signature": engine.signature}

    @app.get("/games", response_model=list[Game])
    def games() -> Any:
        return guard(engine.games)

    @app.get("/games/{game_id}/wp", response_model=WPResponse)
    def wp(game_id: str) -> Any:
        return guard(engine.wp_series, game_id)

    @app.get("/games/{game_id}/key-plays", response_model=KeyPlaysResponse)
    def key_plays(game_id: str, top: int = Query(10, ge=1, le=50)) -> Any:
        return guard(engine.key_plays, game_id, top)

    @app.get("/games/{game_id}/report", response_model=ReportResponse)
    def report(game_id: str, top: int = Query(10, ge=1, le=50)) -> Any:
        return guard(engine.report, game_id, top)

    @app.get("/games/{game_id}/decisions", response_model=list[FourthDown])
    def decisions(game_id: str) -> Any:
        return guard(engine.fourth_down_decisions, game_id)

    @app.post("/whatif", response_model=WhatIfResponse)
    def whatif(req: WhatIfRequest) -> Any:
        return guard(
            engine.whatif, req.game_id, req.play, req.decision, req.n, req.seed, req.param_draws
        )

    @app.post("/timeouts", response_model=TimeoutsResponse)
    def timeouts(req: TimeoutsRequest) -> Any:
        return guard(engine.timeouts, req.game_id, req.missed, req.n, req.seed, req.param_draws)

    web = web_dir or Path(__file__).resolve().parents[3] / "web"

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:
        f = web / "index.html"
        if not f.exists():
            raise HTTPException(404, "web UI not found")
        return FileResponse(f)

    return app
