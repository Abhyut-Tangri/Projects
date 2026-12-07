# Performance and caching (measured on this laptop)

| Task | Cold | Warm |
|---|---|---|
| Evaluate all 2023 4th-down and try decisions (5,412), 7 workers | 9.6 min | 20 s (win-probability evaluations cached by state + model version) |
| Default test suite (offline, ~130 tests) | ~1-3 min | |
| Simulator, 20,000 games from a late-game state | ~4.5 s | |
| Simulator, 5,000 full games from kickoff | ~6.5 s | |
| What-if via API/CLI, 20,000 games, 5 parameter draws | ~95 s | 0.02 s (disk cache) |
| Late-game validation, 2,400 states x 1,000 games, 6 workers | ~6-10 min | |
| Refit the late-game model | ~7 s | |
| Kernel refit (one parameter draw) | ~1 s | |

What dominates, and what was done:
- **Decision evaluation:** ~99% of the time was the win-probability model (2,488 trees evaluated at 9
  score shifts) on sampled states, most of them duplicates. `CachedWP` (`decisions/cache.py`)
  evaluates each distinct state once and keeps results across runs, keyed by state and model
  version; changing only decision rules replays from cache.
- **Late-game simulation:** boosted-tree prediction on small batches is ~5x slower with OpenMP
  threads than single-threaded, so `Simulator.run` limits its own thread pool and validation fans out
  across processes with seeds tied to the state's position (results do not depend on the split).
  Identical feature rows are predicted once per call.
- **Result cache (T6.2):** what-if and timeout results are cached on disk by inputs plus a signature of
  the model files (`service.py`, `data/cache/`). Same request, same numbers, instantly; a model
  change invalidates everything automatically.

Known cost to avoid: parameter draws for the late-game boosted models (call, timeout, clock) would add
~4 minutes per what-if, so they are not resampled (documented as understated uncertainty).
