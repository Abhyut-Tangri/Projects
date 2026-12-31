# Tasks

## 1. Scaffold

- [ ] 1.1 Create `src/`, `tests/`, `pyproject.toml` (Python 3.12, uv, pytest, ruff), `.gitignore`, `run_all.sh` and `CONTEXT.md`; verify `./run_all.sh` passes

## 2. Data

- [ ] 2.1 Document the Kaggle download in README.md; user places it in `data/`; verify `scripts/check_data.py` reports 81 channels and writes checksums
- [ ] 2.2 Loader, label validation and time splits; verify `pytest tests/test_data.py` covers every telemetry-data scenario

## 3. Model and flags

- [ ] 3.1 LSTM training per channel; verify `pytest tests/test_model.py` (repeatability, constant channel)
- [ ] 3.2 Error smoothing, both thresholds, intervals; verify `pytest tests/test_detect.py` (spike, zero error)
- [ ] 3.3 Time 3 channels and record the projected full-run time in CONTEXT.md

## 4. Evaluation

- [ ] 4.1 Event and point-by-point metrics; verify `pytest tests/test_metrics.py` (no flags, flag everything)
- [ ] 4.2 Three baselines; verify each runs end to end on 3 channels
- [ ] 4.3 Synthetic drift and spike injection; verify `pytest tests/test_inject.py`

## 5. Results

- [ ] 5.1 Full run, 3 seeds, all methods; verify the report lists every channel as done or skipped with a reason
- [ ] 5.2 Plots of the worst misses and false alarms, plus a Limits section; verify they are in `results/report.md`
- [ ] 5.3 Finish README.md and the resume line using measured numbers; verify each number matches `results/metrics.json`
