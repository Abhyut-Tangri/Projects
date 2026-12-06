# Interfaces (Phase 5)

All numbers come from one service layer (`src/autopsy/service.py`); the CLI, the API and the web UI
call the same functions, so they cannot disagree. What-if and timeout results are cached on disk
(`data/cache/`), keyed by the inputs and a signature of the model files, so a repeated request returns
the same numbers instantly (`cached: true`).

## CLI (`autopsy ...`)
`ingest`, `report <game> [--top]`, `whatif <game> --play N --decision go|punt|field_goal [--n --seed
--param-draws --json]`, `timeouts <game> [--missed --n --seed --param-draws --json]`, `serve`. Others:
`ingest-seasons`, `train-wp`, `train-ep`, `fit-outcomes`, `fit-kernel`, `fit-late`, `evaluate-decisions`,
`shortcomings`, `validate-sim`, `validate-late`. Golden-output tests: `tests/golden/`.

## API (`autopsy serve`, local only, http://127.0.0.1:8000)
`GET /games`, `GET /games/{id}/wp`, `GET /games/{id}/key-plays`, `GET /games/{id}/report`,
`GET /games/{id}/decisions` (4th downs a what-if can run on), `POST /whatif`, `POST /timeouts`,
`GET /health`, `GET /` (the UI), `GET /docs` (OpenAPI). The server holds the database open: stop it
before ingesting.

## Web UI (`web/index.html`, served at `/`)
Win-probability chart, annotated key plays, click a 4th-down marker to run a what-if (distribution
strip, 80%/95% intervals, n, seed, cached flag). Timeouts panel per game.

## What every what-if shows
The label "Model-based estimate from simulated games, not an observation", the number of simulated
games and seed, the interval (parameter-uncertainty interval when draws are requested, else Monte
Carlo only with a warning), the "lower bound on real uncertainty" note, and for decisions in the last
ten minutes of a half the late-game note: LOW CONFIDENCE under 3 minutes, intervals understated.
Timeouts additionally state they are excluded from per-team shortcoming totals.

Parity is tested: `tests/unit/test_api_cli.py` compares the CLI `--json` output and text with the API
response for the same what-if and timeout request.
