.PHONY: help install lint fmt typecheck test test-gpu test-all bench serve clean

PY := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Create the venv and install the package with dev extras
	uv venv --python 3.12
	uv pip install -e ".[dev]"

fmt:  ## Format and autofix
	$(RUFF) format src bench eval tests
	$(RUFF) check --fix src bench eval tests

lint:  ## Lint and typecheck
	$(RUFF) check src bench eval tests
	$(RUFF) format --check src bench eval tests
	$(MYPY) src/inferboost bench

typecheck:  ## Typecheck only
	$(MYPY) src/inferboost bench

test:  ## Run everything that does not need a GPU
	$(PYTEST) -m "not gpu" -q

test-gpu:  ## Run CUDA-only tests (on a GPU box)
	$(PYTEST) -m "gpu" -q

test-all:  ## Run the full suite including slow tests
	$(PYTEST) -q

bench:  ## Run a benchmark experiment: make bench EXP=configs/experiment/m1_baseline.yaml
	$(PY) -m bench.runner --experiment $(EXP)

serve:  ## Start the inference API: make serve CONFIG=configs/engine/base.yaml
	$(PY) -m inferboost.cli serve --config $(or $(CONFIG),configs/engine/base.yaml)

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
