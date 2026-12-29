.PHONY: help install canary skill lint typecheck smoke-pr test golden examples ci local-ci audit-prs clean

ifneq ($(wildcard .venv/Scripts/python.exe),)
    DEFAULT_PYTHON := .venv/Scripts/python.exe
else ifneq ($(wildcard .venv/bin/python),)
    DEFAULT_PYTHON := .venv/bin/python
else
    DEFAULT_PYTHON := uv run --no-sync python
endif
PYTHON ?= $(DEFAULT_PYTHON)

help:
	@echo "Available commands (PYTHON=$(PYTHON)):"
	@echo "  make install    - Sync project and dev dependencies with uv"
	@echo "  make canary     - Run <10s import warning gate and tests/meta/ invariants"
	@echo "  make skill      - Run offline skill & package parity smoke gate"
	@echo "  make lint       - Run ruff check and ruff format --check"
	@echo "  make typecheck  - Run strict mypy across src/"
	@echo "  make smoke-pr   - Run canary + skill + lint + typecheck + unit tests"
	@echo "  make test       - Run full pytest suite with 90% coverage gate"
	@echo "  make golden     - Run golden contract tests and offline benchmarks"
	@echo "  make examples   - Run all offline scripts under examples/"
	@echo "  make local-ci   - Run complete stratified local CI (zero GitHub Actions minutes)"
	@echo "  make audit-prs  - Verify zero open PRs and zero lingering remote feature branches"
	@echo "  make clean      - Remove build, cache, and coverage artifacts"

install:
	uv sync --extra dev

canary:
	$(PYTHON) scripts/run_local_ci.py --stage canary

skill:
	$(PYTHON) scripts/run_local_ci.py --stage skill

lint:
	$(PYTHON) scripts/run_local_ci.py --stage lint

typecheck:
	$(PYTHON) scripts/run_local_ci.py --stage typecheck

smoke-pr:
	$(PYTHON) scripts/run_local_ci.py --stage smoke-pr

test:
	$(PYTHON) scripts/run_local_ci.py --stage test

golden:
	$(PYTHON) scripts/run_local_ci.py --stage golden

examples:
	$(PYTHON) scripts/run_local_ci.py --stage examples

ci: local-ci

local-ci:
	$(PYTHON) scripts/run_local_ci.py --stage local-ci

audit-prs:
	$(PYTHON) scripts/github_pr_helper.py --audit

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .ruff_cache .mypy_cache .hypothesis htmlcov/ .coverage coverage.xml
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
