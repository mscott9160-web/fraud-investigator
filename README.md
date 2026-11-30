# Fraud Investigator

An auditable fraud-investigation workflow for IEEE-CIS transactions. It combines Polars-backed account history, an XGBoost risk model, CrewAI review, and a Gradio analyst interface.

## Status

Data ingest, model training, the three tools, the investigator and reviewer crew, the rules-only baseline, batch runs, the offline three-way evaluation, and the Gradio case review UI are in place. Docker packaging is included and still needs a clean-machine test.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
Copy-Item .env.example .env   # then fill in LLM_MODEL and LLM_API_KEY
```

GNU Make is usually not installed on Windows, so the steps below use the `python -m` commands directly.

## Run it

| Step | Command | Output |
| --- | --- | --- |
| 1. Data | Put `train_transaction.csv` and `train_identity.csv` in `data/raw/`, then `python -m fraud_investigator.data.ingest --skip-download` | `data/processed/transactions.parquet` |
| 2. Model | `python -m fraud_investigator.model.train` | `models/risk_model.ubj`, `feature_list.json`, `metrics.json` |
| 3. Rules baseline | `python -m fraud_investigator.crew.runner --mode rules --limit 200` | `results/rules.jsonl` |
| 4. Agent crew | `python -m fraud_investigator.crew.runner --mode crew --limit 20` | `results/crew.jsonl` (tokens and cost per case) |
| 5. Compare | `python -m fraud_investigator.model.evaluate` | Markdown table: model-only vs rules vs crew |
| 6. UI | `python -m fraud_investigator.ui.app` then open http://127.0.0.1:7860 | Case queue, evidence, Agree or Override logged to `results/analyst_log.csv` |
| Docker | `docker compose up --build` | Same UI on port 7860, with `data/`, `models/` and `results/` mounted |

Start the crew run small (`--limit 20`) to check cost, then scale up. Use `--ids 3540000 3540001` to run specific cases.

Run `python -m pytest` and `python -m ruff check src tests` to validate.

Never commit datasets, Kaggle credentials, or API keys. `data/`, `models/`, `results/` and `.env` are git-ignored.

## Project Brief

The complete project requirements, guardrails, architecture, and sprint plan are in [docs/HANDOFF.md](docs/HANDOFF.md).
