# Sinhala Foundation Model - developer targets.
#   make venv          create .venv (Python 3.11 on Linux/CI; 3.12 on this Windows laptop)
#   make install-dev   light deps for tests + lint
#   make install       full runtime deps (CPU torch locally)
#   make test | test-fast | smoke | lint | format | notebooks | check

ifeq ($(OS),Windows_NT)
  PY_BOOT ?= py -3.12
  VENV_PY := .venv/Scripts/python.exe
else
  PY_BOOT ?= python3.11
  VENV_PY := .venv/bin/python
endif

# Use the venv if it exists, else whatever python is on PATH (CI, Kaggle).
PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)

.PHONY: help venv install-dev install test test-fast smoke lint format notebooks check clean

help:
	@echo "targets: venv install-dev install test test-fast smoke lint format notebooks check clean"

venv:
	$(PY_BOOT) -m venv .venv
	$(VENV_PY) -m pip install -U pip

install-dev:
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

install: install-dev
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

smoke:
	$(PY) -m sfm.smoke

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) scripts/build_notebooks.py --check

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

notebooks:
	$(PY) scripts/build_notebooks.py

check: lint test smoke

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
