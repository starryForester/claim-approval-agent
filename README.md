# Claim Approval Agent — GenAI ML Take-Home

Take-home prototype: ML approval prediction + multi-persona explanations + optional synthetic claims + REST API.

**From me (honest scope):**

- **`infra/`** — Terraform **boilerplate only**. I did **not** run `terraform apply` or validate it in AWS.
- **`.github/workflows/ci.yml`** — CI **boilerplate**. I did **not** prove it on a live GitHub repo (you may need small tweaks).
- **Core app** (`src/`, `tests/`, `Makefile`, Docker, `DESIGN.md`) — what I actually ran locally (`make train`, `make test`, `make api`).

## Project structure

```text
.
├── data/raw/              # put claim_use_case_dataset.xlsx here
├── src/claim_agent/       # application code
├── tests/
├── infra/                 # Terraform boilerplate (see infra/README.md)
├── .github/workflows/     # CI boilerplate
├── artifacts/             # generated after train/evaluate (partially gitignored)
├── requirements.txt
├── Makefile
├── Dockerfile
├── DESIGN.md
└── README.md
```

## Quickstart

```bash
make setup          # Python 3.11 venv + pinned deps
make eda            # EDA summary JSON + figures
make train          # XGBoost + LogReg search → artifacts/models/latest.joblib
make evaluate       # PR/ROC/calibration + SHAP feature importance + slice metrics
make explain        # multi-persona explanation demo on a real holdout claim
make synthetic      # generate a batch of targeted synthetic claims
make api            # FastAPI service on http://localhost:8000
make test           # 18-test pytest suite (offline LLM backend, no API key needed)
```

Or with Docker:

```bash
docker compose up --build
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict-and-explain \
  -H 'Content-Type: application/json' \
  -d @tests/sample_claim.json
```

A working dataset must live at `data/raw/claim_use_case_dataset.xlsx`. The file shipped at the repo root is automatically copied there by the initial scaffold setup.

## What this repo does (short)

- Train an ML model on structured fields (`make train`), evaluate (`make evaluate`).
- Explain decisions for multiple personas (`make explain`) — works offline without an API key.
- REST API (`make api`) + Docker.
- Full architecture / metrics story is in `DESIGN.md`.

## Modelling (what I actually coded)

- Predict **P(declined)**; approval prob = `1 − that`. Tune threshold on the holdout set.
- Features: dates → deltas, sparse diagnostics → counts, narrative → length stats only (text for GenAI).
- Models: LogisticRegression vs XGBoost; pick winner by CV PR-AUC.

## Where GenAI fits

- Prompts in `src/claim_agent/genai/prompts/`; grounded on SHAP top factors.
- Optional synthetic claims: `make synthetic`.

See `DESIGN.md` for AWS ideas, monitoring checklist, and prompt strategy — plus the note that **`infra/` + CI are boilerplate**.
