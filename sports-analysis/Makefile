.PHONY: test slow cov lint fmt check serve backtest quickstart
test:           ## fast, offline tests
	uv run pytest
slow:           ## tests that load the fitted models (need data/models)
	uv run pytest -m slow
cov:
	uv run pytest --cov=autopsy --cov-report=term-missing
lint:
	uv run ruff check . && uv run ruff format --check . && uv run mypy src
fmt:
	uv run ruff format . && uv run ruff check . --fix
check: lint test  ## what CI runs
serve:
	uv run autopsy serve
backtest:       ## long: rolling-season WP, decision calibration, rolling simulator
	uv run python scripts/backtest.py
quickstart:     ## see README
	@echo "uv sync && uv run autopsy ingest-seasons --help"
