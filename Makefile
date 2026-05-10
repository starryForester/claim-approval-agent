.PHONY: help setup install lint format test eda train evaluate api clean

PY := .venv/bin/python
PIP := .venv/bin/pip

help:
	@echo "Targets:"
	@echo "  setup       - create venv + install dependencies"
	@echo "  install     - install / refresh dependencies into .venv"
	@echo "  lint        - run ruff"
	@echo "  format      - run black + ruff --fix"
	@echo "  test        - run pytest"
	@echo "  eda         - regenerate EDA artefacts (figures + summary json)"
	@echo "  train       - train ML model (writes artifacts/models/*.joblib)"
	@echo "  evaluate    - evaluate trained model on holdout"
	@echo "  api         - run FastAPI dev server on :8000"
	@echo "  clean       - remove generated artefacts"

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m black src tests
	$(PY) -m ruff check --fix src tests

test:
	$(PY) -m pytest

eda:
	$(PY) -m claim_agent.data.eda

train:
	$(PY) -m claim_agent.models.train

evaluate:
	$(PY) -m claim_agent.models.evaluate

api:
	$(PY) -m uvicorn claim_agent.api.main:app --reload --host 0.0.0.0 --port 8000

explain:
	$(PY) -m claim_agent.genai.cli explain --index 0 --personas customer claims_adjuster compliance_auditor

synthetic:
	$(PY) -m claim_agent.genai.cli synthetic --batch

clean:
	rm -rf artifacts/models/* artifacts/metrics/* artifacts/figures/* mlruns/
