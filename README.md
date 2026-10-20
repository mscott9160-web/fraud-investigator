# Fraud Investigator

An auditable fraud-investigation workflow for IEEE-CIS transactions. It combines Polars-backed account history, an XGBoost risk model, CrewAI review, and a Gradio analyst interface.

## Status

Sprint 1 is in progress. Dataset retrieval is intentionally blocked until the project owner has accepted the IEEE-CIS Kaggle competition rules and configured the local Kaggle token.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run `python -m pytest` and `python -m ruff check src tests` to validate the scaffold. The planned `make data`, `make train`, `make eval`, `make test`, and `make ui` targets are defined in the [Makefile](Makefile).

Never commit datasets, Kaggle credentials, or API keys. Create a local `.env` from `.env.example` only after acquiring an LLM API key.

## Project Brief

The complete project requirements, guardrails, architecture, and sprint plan are in [docs/HANDOFF.md](docs/HANDOFF.md).
