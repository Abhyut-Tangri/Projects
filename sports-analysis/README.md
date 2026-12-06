# Game Autopsy

Find pivotal moments in games and simulate counterfactuals. See docs/.

## Interfaces
`uv run autopsy serve` starts the local API and web UI at http://127.0.0.1:8000/ ; the CLI
(`autopsy report | whatif | timeouts ...`) prints the same numbers. See `docs/interfaces.md`,
`docs/late-game-model.md`, `docs/timeout-sanity.md` and `docs/open-items.md`. Every what-if is a
model-based estimate with an interval and a sample size, not an observation.
