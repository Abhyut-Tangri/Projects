from pathlib import Path
from typing import Annotated

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import typer

from autopsy.core.db import connect
from autopsy.decisions.config import DecisionConfig
from autopsy.ingest.raw_store import RawStore
from autopsy.sports.nfl.adapters import nflverse as nv

app = typer.Typer(help="Game Autopsy")

DbOpt = Annotated[Path, typer.Option(help="DuckDB file")]
DataOpt = Annotated[Path, typer.Option(help="Data directory (raw/, cache/)")]


@app.callback()
def main() -> None:
    """Game Autopsy: find pivotal moments and simulate counterfactuals."""


@app.command()
def version() -> None:
    """Print version."""
    typer.echo("autopsy 0.1.0")


@app.command()
def ingest(
    game_id: Annotated[str, typer.Argument(help="nflverse game id, e.g. 2023_01_DET_KC")],
    db: DbOpt = Path("data/autopsy.duckdb"),
    data_dir: DataOpt = Path("data"),
) -> None:
    """Ingest one historical NFL game (nflverse) into the local database. Idempotent."""
    gid = game_id.removeprefix("nfl:")
    try:
        season = int(gid.split("_")[0])
    except ValueError:
        raise typer.BadParameter("expected an id like 2023_01_DET_KC") from None
    db.parent.mkdir(parents=True, exist_ok=True)
    con = connect(db)
    store = RawStore(data_dir / "raw", con)
    record = nv.fetch_season(season, store, cache_dir=data_dir / "cache")
    table = pq.read_table(data_dir / "raw" / record.path, filters=[("game_id", "=", gid)])
    if table.num_rows == 0:
        typer.echo(f"No such game {gid} in season {season}", err=True)
        raise typer.Exit(1)
    game = nv.normalize_game(table, gid, raw_payload_id=record.payload_id)
    nv.load_normalized(con, [game])
    typer.echo(f"nfl:{gid}: {len(game[2])} plays, {len(game[1])} drives loaded into {db}")


@app.command("ingest-seasons")
def ingest_seasons(
    first: Annotated[int, typer.Argument(help="first season, e.g. 2010")],
    last: Annotated[int, typer.Argument(help="last season, e.g. 2023")],
    db: DbOpt = Path("data/autopsy.duckdb"),
    data_dir: DataOpt = Path("data"),
) -> None:
    """Ingest whole nflverse seasons (inclusive range). Idempotent per game."""
    db.parent.mkdir(parents=True, exist_ok=True)
    con = connect(db)
    store = RawStore(data_dir / "raw", con)
    for season in range(first, last + 1):
        record = nv.fetch_season(season, store, cache_dir=data_dir / "cache")
        games = nv.normalize_season(
            data_dir / "raw" / record.path, raw_payload_id=record.payload_id
        )
        n = nv.load_normalized(con, games)
        typer.echo(f"{season}: {n} games")


@app.command("train-wp")
def train_wp(
    db: DbOpt = Path("data/autopsy.duckdb"),
    model_out: Annotated[Path, typer.Option()] = Path("data/models/wp_v2.joblib"),
    metrics_out: Annotated[Path, typer.Option()] = Path("docs/wp_metrics.json"),
) -> None:
    """Train + calibrate the win-probability model and write metrics (needs 2010-2023 ingested)."""
    import json

    from autopsy.analytics.features import load_dataset
    from autopsy.analytics.wp_model import train_and_evaluate

    con = connect(db)
    ds = load_dataset(con, 2010, 2023)
    typer.echo(f"{len(ds)} plays loaded")
    model, result = train_and_evaluate(ds)
    model.save(model_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(result, indent=2))
    t, b = result["test_calibrated_same_rows_as_benchmark"], result["test_nflfastR_wp_benchmark"]
    typer.echo(f"{result['model_version']}  rounds={result['n_rounds']}")
    typer.echo(
        f"test Brier ours={t['brier']:.4f} nflfastR={b['brier']:.4f}  slope={t['cal_slope']:.3f}"
    )


@app.command("train-ep")
def train_ep(
    db: DbOpt = Path("data/autopsy.duckdb"),
    model_out: Annotated[Path, typer.Option()] = Path("data/models/ep_v1.joblib"),
    metrics_out: Annotated[Path, typer.Option()] = Path("docs/ep_metrics.json"),
) -> None:
    """Train the expected-points model (needs 2010-2023 ingested)."""
    import json

    from autopsy.analytics.ep_model import train_and_evaluate_ep
    from autopsy.analytics.rows import load_rows

    con = connect(db)
    rows = load_rows(con, 2010, 2023)
    typer.echo(f"{len(rows)} rows loaded")
    model, result = train_and_evaluate_ep(rows)
    model.save(model_out)
    metrics_out.write_text(json.dumps(result, indent=2))
    typer.echo(
        f"rounds={result['n_rounds']} test RMSE={result['test_rmse_ep_vs_realized_next_score']:.3f} "
        f"(const baseline {result['test_rmse_constant_mean_baseline']:.3f})"
    )


def _load_models(models_dir: Path):  # type: ignore[no-untyped-def]
    from autopsy.analytics.ep_model import EPModel
    from autopsy.analytics.wp_model import WPModel

    wp, ep = WPModel.load(models_dir / "wp_v2.joblib"), EPModel.load(models_dir / "ep_v1.joblib")
    ep.meta.setdefault("version", f"ep-v1-{ep.n_rounds}")
    return wp, ep


@app.command("compute-values")
def compute_values_cmd(
    first: Annotated[int, typer.Option()] = 2010,
    last: Annotated[int, typer.Option()] = 2023,
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Compute WP/EP/WPA/EPA for every play in a season range and build the leverage table."""
    from autopsy.analytics.swings import build_leverage_table
    from autopsy.analytics.values import compute_and_store

    con = connect(db)
    wp, ep = _load_models(models_dir)
    for season in range(first, last + 1):
        n = compute_and_store(con, wp, ep, first=season, last=season)
        typer.echo(f"{season}: {n} play values")
    typer.echo(f"leverage bins: {build_leverage_table(con, max_season=2022)}")


@app.command()
def report(
    game_id: Annotated[str, typer.Argument(help="e.g. 2023_01_DET_KC")],
    top: Annotated[int, typer.Option(help="how many top plays")] = 10,
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Pivotal moments for one ingested game: biggest swings, momentum runs, decision points."""
    from autopsy.analytics import swings
    from autopsy.analytics.values import compute_and_store

    gid = game_id if game_id.startswith("nfl:") else f"nfl:{game_id}"
    con = connect(db)
    game = con.execute(
        "SELECT home_team, away_team, home_score, away_score, season, week FROM games "
        "WHERE game_id = ?",
        [gid],
    ).fetchone()
    if game is None:
        typer.echo(
            f"{gid} not ingested; run: autopsy ingest {game_id.removeprefix('nfl:')}", err=True
        )
        raise typer.Exit(1)
    if con.execute("SELECT count(*) FROM play_values WHERE game_id = ?", [gid]).fetchone()[0] == 0:  # type: ignore[index]
        wp, ep = _load_models(models_dir)
        compute_and_store(con, wp, ep, game_id=gid)
    home, away, hs, as_, season, week = game
    typer.echo(f"{away} @ {home}  {as_}-{hs}  (season {season}, week {week})")
    typer.echo("WP is the home team's win probability; swing = change from this one play.\n")

    def clock(r: dict) -> str:  # type: ignore[type-arg]
        c = r["clock_seconds"]
        return (
            f"Q{r['period']} {int(c // 60)}:{int(c % 60):02d}"
            if c is not None
            else f"Q{r['period']}"
        )

    typer.echo(f"TOP {top} PLAYS BY WIN-PROBABILITY SWING")
    for r in swings.top_plays(con, gid, top):
        typer.echo(
            f"  {clock(r):>8}  {r['team_benefited']:>4} {abs(r['wpa_home']) * 100:5.1f} pts  "
            f"WP {r['wp_home_before'] * 100:4.0f}% -> {r['wp_home_after'] * 100:4.0f}%  "
            f"{(r['description'] or '')[:70]}"
        )
    runs = swings.momentum_runs(con, gid)
    typer.echo("\nMOMENTUM RUNS (3+ consecutive drives shifting WP the same way, >=20 pts total)")
    for m in runs or []:
        typer.echo(
            f"  {m['team']} gained {m['wp_shift_for_team'] * 100:.0f} pts over drives "
            f"{m['first_drive']}-{m['last_drive']}"
        )
    if not runs:
        typer.echo("  none")
    dps = sorted(swings.decision_points(con, gid), key=lambda r: -(r["leverage"] or 0))[:10]
    typer.echo("\nHIGHEST-LEVERAGE DECISION POINTS (detected only, not yet judged)")
    for r in dps:
        typer.echo(
            f"  {clock(r):>8}  {r['posteam'] or '?':>4} {r['decision']}: {r['actual']}  "
            f"leverage {r['leverage'] or 0:.1f}x  "
            f"(4th&{r['ydstogo']} at {r['yardline_100']})"
            if r["decision"] == "fourth_down"
            else f"  {clock(r):>8}  {r['posteam'] or '?':>4} {r['decision']}: {r['actual']}  "
            f"leverage {r['leverage'] or 0:.1f}x"
        )


@app.command("fit-outcomes")
def fit_outcomes_cmd(
    db: DbOpt = Path("data/autopsy.duckdb"),
    out: Annotated[Path, typer.Option()] = Path("data/models/outcomes_v2.joblib"),
    max_season: Annotated[int, typer.Option(help="last season used for fitting")] = 2022,
) -> None:
    """Fit conversion / field-goal / punt / kickoff / clock outcome models for decision analysis."""
    from autopsy.analytics.rows import load_rows
    from autopsy.decisions.outcomes import fit_outcomes

    om = fit_outcomes(load_rows(connect(db), 2010, 2023), max_season)
    om.save(out)
    typer.echo(f"saved {out}: {om.meta}")


@app.command()
def decide(
    diff: Annotated[float, typer.Option(help="your score minus theirs (include the 6 for a try)")],
    secs: Annotated[float, typer.Option(help="game seconds remaining, 0-3600")],
    yl: Annotated[float, typer.Option(help="yards to the opponent goal line")] = 40,
    ytg: Annotated[float, typer.Option(help="yards to go")] = 1,
    kind: Annotated[str, typer.Option(help="fourth_down | try")] = "fourth_down",
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Evaluate a hypothetical decision by expected win probability, with intervals."""
    from autopsy.analytics.wp_model import WPModel
    from autopsy.decisions.fourth_down import evaluate_fourth_down
    from autopsy.decisions.framework import State
    from autopsy.decisions.outcomes import OutcomeModels
    from autopsy.decisions.two_point import evaluate_try

    wp = WPModel.load(models_dir / "wp_v2.joblib")
    om = OutcomeModels.load(models_dir / "outcomes_v2.joblib")
    if kind == "try":
        res = evaluate_try(State(diff, secs, 0, 0, 2), wp, om)
    else:
        res = evaluate_fourth_down(State(diff, secs, 4, ytg, yl), wp, om)
    typer.echo("Expected win probability (95% interval covers fitted-probability noise only;")
    typer.echo("it excludes win-probability-model error and matchup effects):")
    for name, r in sorted(res.items(), key=lambda kv: -kv[1].mean):
        typer.echo(f"  {name:<12} {r.mean * 100:5.1f}%  [{r.lo * 100:.1f}, {r.hi * 100:.1f}]")


@app.command("evaluate-decisions")
def evaluate_decisions_cmd(
    first: Annotated[int, typer.Option()] = 2023,
    last: Annotated[int, typer.Option()] = 2023,
    draws: Annotated[int, typer.Option(help="uncertainty draws per decision")] = 200,
    min_margin: Annotated[
        float, typer.Option(help="smallest WP gap (0.015 = 1.5 pts) called a clear mistake")
    ] = DecisionConfig().min_margin,
    shrink_k: Annotated[
        float, typer.Option(help="conversion shrinkage prior strength (attempts); 0 disables")
    ] = DecisionConfig().shrink_k,
    cache: Annotated[bool, typer.Option(help="reuse cached WP evaluations")] = True,
    workers: Annotated[int, typer.Option(help="processes for a cold run (needs cache)")] = 1,
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Judge every 4th-down and XP/2-pt decision in a season range (stored in decision_evals)."""
    from autopsy.analytics.wp_model import WPModel
    from autopsy.decisions.cache import CachedWP
    from autopsy.decisions.outcomes import OutcomeModels
    from autopsy.decisions.shortcomings import evaluate_decisions

    con = connect(db)
    wp = WPModel.load(models_dir / "wp_v2.joblib")
    om = OutcomeModels.load(models_dir / "outcomes_v2.joblib")
    version = str(wp.meta.get("version", "wp"))
    cwp = CachedWP(wp, version, Path("data/cache") / f"wp_eval_{version}.npz") if cache else wp
    cfg = DecisionConfig(min_margin, shrink_k, DecisionConfig().shrink_range)
    n = evaluate_decisions(
        con,
        cwp,
        om,
        first,
        last,
        draws,
        progress=lambda i, t: typer.echo(f"  {i}/{t}"),
        cfg=cfg,
        workers=workers,
    )
    if isinstance(cwp, CachedWP):
        cwp.save()
        typer.echo(f"WP cache: {cwp.hits} reused, {cwp.misses} computed")
    typer.echo(f"{n} decisions judged and stored")


@app.command()
def shortcomings(
    season: Annotated[int, typer.Argument()] = 2023,
    team: Annotated[str, typer.Option(help="team abbreviation, e.g. DET")] = "",
    top: Annotated[int, typer.Option()] = 10,
    league: Annotated[bool, typer.Option(help="show league go-rate vs model")] = False,
    db: DbOpt = Path("data/autopsy.duckdb"),
) -> None:
    """Ranked missed opportunities (4th down, XP/2-pt) by win-probability cost."""
    from autopsy.decisions import shortcomings as sc

    con = connect(db)
    if con.execute("SELECT count(*) FROM decision_evals").fetchone()[0] == 0:  # type: ignore[index]
        typer.echo("No decisions evaluated yet: run `autopsy evaluate-decisions` first.", err=True)
        raise typer.Exit(1)
    typer.echo("Cost = win-probability points the model says were given up (model-based estimate).")
    typer.echo(
        "'Clear' = interval excludes 0, gap >= 1.5 pt, robust to +-5pt conversion shifts and, when\n"
        "the better option is 'go', to a 10pt conversion haircut. 'lowconf' = other flagged calls\n"
        "(they flip under a plausible assumption). Costs are model-based upper bounds.\n"
    )
    if league:
        typer.echo(f"LEAGUE {season}: how often the model prefers going for it vs coaches")
        for r in sc.league_go_rates(con, season):
            typer.echo(
                f"  4th&{r['ytg_bucket']:<4} {r['field']:<18} n={r['n']:<4} "
                f"model says go {r['model_go'] * 100:3.0f}%   coaches went {r['coaches_go'] * 100:3.0f}%"
            )
        return
    if not team:
        typer.echo(
            f"{'TEAM':<5}{'dec':>5}{'optimal':>9}{'clear':>7}{'lowconf':>9}{'noise':>7}"
            f"{'clear cost':>12}{'lowconf':>10}{'all gaps':>10}"
        )
        for r in sc.team_table(con, season):
            typer.echo(
                f"{r['team']:<5}{r['decisions']:>5}{r['optimal']:>9}{r['clear']:>7}"
                f"{r['lowconf']:>9}{r['noise']:>7}{r['clear_cost'] * 100:>10.1f}pt"
                f"{r['lowconf_cost'] * 100:>8.1f}pt{r['all_gaps'] * 100:>8.1f}pt"
            )
        return
    for r in sc.team_missed(con, team, season, top):
        c = r["clock_seconds"]
        when = (
            f"wk{r['week']:>2} Q{r['period']} {int(c // 60)}:{int(c % 60):02d}"
            if c is not None
            else ""
        )
        spot = (
            f"4th&{r['ytg']:.0f} at {r['yl']:.0f}" if r["decision"] == "fourth_down" else "after TD"
        )
        typer.echo(
            f"  {when:<14} {spot:<14} lead {r['score_diff']:+.0f}  chose {r['actual']:<11}"
            f" model: {r['best']:<11} cost {r['cost'] * 100:4.1f}pt "
            f"[{r['cost_lo'] * 100:.1f}, {r['cost_hi'] * 100:.1f}]"
        )


@app.command("fit-kernel")
def fit_kernel_cmd(
    db: DbOpt = Path("data/autopsy.duckdb"),
    out: Annotated[Path, typer.Option()] = Path("data/models/kernel_v1.joblib"),
    max_season: Annotated[int, typer.Option(help="last season used for fitting")] = 2022,
) -> None:
    """Fit the simulator's play-outcome kernel (resampling pools and 4th-down policy)."""
    from autopsy.analytics.rows import load_rows
    from autopsy.sim.kernel import fit_kernel

    k = fit_kernel(load_rows(connect(db), 2010, 2023), max_season)
    k.save(out)
    typer.echo(f"saved {out}: {k.meta}")


def _load_sim(models_dir: Path, late: bool = True, behavior: bool = True):  # type: ignore[no-untyped-def]
    from autopsy.decisions.outcomes import OutcomeModels
    from autopsy.sim.game import Simulator
    from autopsy.sim.kernel import Kernel
    from autopsy.sim.lategame import LateGameModel

    lm = None
    if late and (models_dir / "late_v1.joblib").exists():
        lm = LateGameModel.load(models_dir / "late_v1.joblib")
    bm = None
    if behavior and (models_dir / "behavior_v1.joblib").exists():
        from autopsy.sim.behavior import Behavior

        bm = Behavior.load(models_dir / "behavior_v1.joblib")
    return Simulator(
        Kernel.load(models_dir / "kernel_v1.joblib"),
        OutcomeModels.load(models_dir / "outcomes_v2.joblib"),
        lm,
        bm,
    )


@app.command("fit-late")
def fit_late_cmd(
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
    max_season: Annotated[int, typer.Option(help="last training season")] = 2022,
    out: Annotated[Path, typer.Option()] = Path("docs/late_model_fit.json"),
) -> None:
    """Fit the pooled late-game behavior model and score it on the next season."""
    import json

    from autopsy.analytics.rows import load_rows
    from autopsy.sim.late_eval import evaluate_late_model
    from autopsy.sim.lategame import fit_late

    r = load_rows(connect(db), 2010, max_season + 1)
    model = fit_late(r, max_season)
    model.save(models_dir / "late_v1.joblib")
    out.write_text(json.dumps(evaluate_late_model(model, r, max_season + 1), indent=1))
    typer.echo(f"wrote {models_dir / 'late_v1.joblib'} and {out}")


@app.command("validate-sim")
def validate_sim_cmd(
    season: Annotated[int, typer.Option()] = 2023,
    states: Annotated[int, typer.Option(help="real game states to simulate from")] = 800,
    trials: Annotated[int, typer.Option(help="simulated games per state")] = 1000,
    out: Annotated[Path, typer.Option()] = Path("docs/sim_validation.json"),
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Check the simulator against real games and the win-probability model (T4.3)."""
    import json

    from autopsy.analytics.wp_model import WPModel
    from autopsy.sim.validate import validate

    res = validate(
        connect(db),
        _load_sim(models_dir),
        WPModel.load(models_dir / "wp_v2.joblib"),
        season,
        states,
        trials,
    )
    out.write_text(json.dumps(res, indent=2))
    typer.echo(f"wrote {out}")


@app.command("validate-late")
def validate_late_cmd(
    season: Annotated[int, typer.Option()] = 2023,
    states: Annotated[int, typer.Option(help="late-game states to simulate from")] = 2400,
    trials: Annotated[int, typer.Option(help="simulated games per state")] = 1000,
    out: Annotated[Path, typer.Option()] = Path("docs/late_validation.json"),
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
    late: Annotated[bool, typer.Option(help="use the pooled late-game model")] = True,
    behavior: Annotated[bool, typer.Option(help="onside kicks and two-point tries")] = True,
) -> None:
    """Late-game accuracy of the simulator, split by trailing / leading team."""
    import json

    from autopsy.analytics.wp_model import WPModel
    from autopsy.sim.validate import validate_late

    res = validate_late(
        connect(db),
        _load_sim(models_dir, late, behavior),
        WPModel.load(models_dir / "wp_v2.joblib"),
        season,
        states,
        trials,
    )
    import numpy as np

    np.savez(out.with_suffix(".npz"), **res.pop("_arrays"))
    out.write_text(json.dumps(res, indent=2))
    typer.echo(f"wrote {out}")


@app.command()
def timeouts(
    game_id: Annotated[str, typer.Argument(help="e.g. nfl:2023_01_DET_KC")],
    missed: Annotated[
        bool, typer.Option(help="also check the last two minutes for timeouts not called")
    ] = False,
    n: Annotated[int, typer.Option(help="simulated games per option")] = 10000,
    seed: Annotated[int, typer.Option()] = 0,
    param_draws: Annotated[int, typer.Option(help="parameter-uncertainty draws; 0 = off")] = 10,
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Was each timeout worth it? Simulate calling it vs letting the clock run (late game only).

    Low confidence under 3 minutes and NOT counted in per-team shortcoming totals."""
    from autopsy.decisions.outcomes import OutcomeModels
    from autopsy.sim.timeouts import evaluate_timeout, timeouts_in_game
    from autopsy.sim.uncertainty import bootstrap_params

    con = connect(db)
    sim = _load_sim(models_dir)
    if sim.late is None:
        raise typer.BadParameter("late-game model missing: run `autopsy fit-late` first")
    decs = timeouts_in_game(con, game_id, include_missed=missed)
    if not decs:
        typer.echo("No timeout decisions in the last five minutes of either half.")
        return
    params = None
    if param_draws > 0:
        om = OutcomeModels.load(models_dir / "outcomes_v2.joblib")
        params = bootstrap_params(con, om, param_draws, seed, late=sim.late)
    typer.echo("clock  team caller   did       call - no call (80% interval)   clock saved")
    for dc in decs:
        e = evaluate_timeout(sim, dc, n=n, seed=seed, params=params)
        lo, hi = e.param_ci80 or e.delta_ci80
        mm, ss = int(dc.in_half // 60), int(dc.in_half % 60)
        typer.echo(
            f"{mm}:{ss:02d}  {dc.team:<4} {dc.caller:<8} {dc.actual:<8} "
            f"{e.delta * 100:+5.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]   "
            f"{e.mean_runoff_secs:4.1f} s   {'LOW CONFIDENCE' if dc.in_half <= 180 else 'reduced'}"
        )
    typer.echo(
        "Intervals understate uncertainty (call/timeout/clock models are not resampled). "
        "These decisions are not counted in per-team shortcoming totals."
    )


@app.command()
def whatif(
    game_id: Annotated[str, typer.Argument(help="e.g. 2023_01_DET_KC")],
    play: Annotated[int, typer.Option(help="play_index of the 4th-down decision")],
    decision: Annotated[str, typer.Option(help="go | punt | field_goal")],
    n: Annotated[int, typer.Option(help="simulated games per option")] = 20000,
    seed: Annotated[int, typer.Option()] = 0,
    param_draws: Annotated[
        int, typer.Option(help="parameter-uncertainty draws (~1 s each); 0 = Monte Carlo only")
    ] = 30,
    db: DbOpt = Path("data/autopsy.duckdb"),
    models_dir: Annotated[Path, typer.Option()] = Path("data/models"),
) -> None:
    """Re-simulate the rest of a game if a 4th-down decision had gone differently."""
    from autopsy.decisions.outcomes import OutcomeModels
    from autopsy.sim.uncertainty import bootstrap_params
    from autopsy.sim.whatif import whatif as run_whatif

    con = connect(db)
    sim = _load_sim(models_dir)
    params = None
    if param_draws > 0:
        om = OutcomeModels.load(models_dir / "outcomes_v2.joblib")
        params = bootstrap_params(con, om, param_draws, seed, late=sim.late)
    r = run_whatif(con, sim, game_id, play, decision, n, seed, params=params)
    s = r.state
    typer.echo(
        f"{r.team}: 4th & {s.ytg:.0f} at yardline {s.yl:.0f}, margin {s.score_diff:+.0f}, "
        f"{int(s.secs // 60)}:{int(s.secs % 60):02d} left. They chose: {r.actual}."
    )
    typer.echo(f"Simulated {r.n:,} games per option (seed {r.seed}); model-based estimate.")
    typer.echo(
        f"  win prob if {r.alternative:<10} {r.wp_alt * 100:5.1f}%  "
        f"95% interval [{r.wp_alt_ci95[0] * 100:.1f}, {r.wp_alt_ci95[1] * 100:.1f}]"
    )
    typer.echo(f"  win prob if {r.actual:<10} {r.wp_actual * 100:5.1f}%  (what they did)")
    typer.echo(
        f"  difference        {r.delta * 100:+5.1f} pts  80% [{r.delta_ci80[0] * 100:+.1f}, "
        f"{r.delta_ci80[1] * 100:+.1f}]  95% [{r.delta_ci95[0] * 100:+.1f}, "
        f"{r.delta_ci95[1] * 100:+.1f}]  P(alternative better) {r.p_alt_better * 100:.0f}%"
    )
    if r.param_ci95 is not None and r.param_ci80 is not None and r.param_wp_alt_ci95 is not None:
        typer.echo(
            f"  with parameter uncertainty ({r.param_draws} draws): difference "
            f"{(r.param_mean or 0) * 100:+.1f} pts  80% [{r.param_ci80[0] * 100:+.1f}, {r.param_ci80[1] * 100:+.1f}]  "
            f"95% [{r.param_ci95[0] * 100:+.1f}, {r.param_ci95[1] * 100:+.1f}]  "
            f"alternative better in {(r.param_p_alt_better or 0) * 100:.0f}% of draws; "
            f"parameter sd {(r.param_sd or 0) * 100:.1f} pts"
        )
        typer.echo(
            "Quote the parameter-uncertainty interval; it is still a lower bound (see docs)."
        )
    else:
        typer.echo("Interval is Monte Carlo noise only: too narrow; rerun with --param-draws.")
    if r.late_game_caveat:
        typer.echo(r.late_game_caveat)
    typer.echo(
        f"What really happened: {'won' if r.real_outcome == 1 else 'lost' if r.real_outcome == 0 else 'tied'}."
    )
