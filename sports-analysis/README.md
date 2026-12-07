# Game Autopsy

Find pivotal moments in NFL games, judge decisions (4th down, extra point vs two-point, timeouts) and
simulate counterfactuals ("what if they had kicked?") with uncertainty. Local only, no paid APIs.
Python 3.12, DuckDB/Parquet, FastAPI, a CLI first and a small web UI.

**Read this first:** every what-if is a *model-based estimate from simulated games*, shown with an
interval and a sample size, never a point estimate and never an observation. The intervals are a
lower bound on the real uncertainty. Known limits are in `docs/limitations.md`.

![Game Autopsy: win-probability chart with key plays and 4th-down decisions for 2023 week 1, DET @ KC](docs/img/ui-report.png)

## Highlights
- **Win-probability model** trained on 2010-2023 NFL play-by-play. In a rolling six-season backtest it is
  statistically indistinguishable from nflfastR's own model in five of six seasons (mean Brier gap +0.0008).
- **Decision layer** values 4th-down, extra-point vs two-point and timeout choices by expected win
  probability, with verdicts (`optimal`, `clear_mistake`, `within_noise`, `assumption_sensitive`) that
  must survive sensitivity checks. Predicted outcomes match the win-probability model to within 0.5
  points across 5,412 decisions in 2023.
- **Counterfactual simulator** replays the rest of a game from any state (20,000 games per option, same
  random numbers for both options) and reports the difference with Monte Carlo and parameter
  intervals. Scoring is within 0.6 points per team in three held-out seasons.
- **Honest about limits:** the simulator's late-game play is its weakest region (trailing teams are about
  1.7 win-probability points too pessimistic). I tried modeling penalties as a fix and it did not help
  (`docs/simulator.md`); a bias in how game-ending kneels were labeled was found and fixed
  (`docs/late-game-model.md`). `docs/limitations.md` lists everything a number does not cover.

## Quickstart (fresh clone)
```bash
uv sync                                   # Python 3.12 environment from uv.lock
make check                                # ruff, mypy and the offline tests (no data needed)

# build the data and models (needs network once: nflverse play-by-play, ~minutes per season)
uv run autopsy ingest-seasons 2010 2023   # raw payloads kept untouched, normalized into DuckDB
uv run autopsy train-wp                   # win-probability model (data/models/wp_v2.joblib)
uv run autopsy train-ep                   # expected-points model
uv run autopsy compute-values 2010 2023   # per-play WP / WPA / EPA
uv run autopsy fit-outcomes               # conversion, field goal, punt, extra point models
uv run autopsy fit-kernel                 # play kernel for the simulator
uv run autopsy fit-late                   # late-game behavior model (+ docs/late_model_fit.json)
uv run autopsy fit-behavior               # onside-kick and two-point behavior

uv run autopsy report 2023_01_DET_KC      # pivotal moments for one game
uv run autopsy whatif 2023_01_DET_KC --play 16 --decision punt
uv run autopsy timeouts 2023_01_DET_KC
uv run autopsy serve                      # API + web UI at http://127.0.0.1:8000/ (link a game: /#nfl:2023_01_DET_KC)
```
Model files and the database live in `data/` (git-ignored). Tests that need them are marked `slow`
(`make slow`); everything else runs offline from fixtures.

## Interfaces
`uv run autopsy serve` starts the local API and web UI at http://127.0.0.1:8000/ ; the CLI
(`autopsy report | whatif | timeouts ...`) prints the same numbers. See `docs/interfaces.md`,
`docs/late-game-model.md`, `docs/timeout-sanity.md` and `docs/open-items.md`. Every what-if is a
model-based estimate with an interval and a sample size, not an observation.
