# Fraud Investigator Agent: Aurora Handoff Brief

**Owner:** Myles Scott
**Course:** FTEC graduate ML project (replaces the final exam)
**Team:** Aurora Labs agentic scrum team (run with `aurora-sprint`)

## 1. What we are building

For each flagged transaction, an agent crew:

1. Pulls the account's transaction history (only transactions **before** the flagged one)
2. Runs comparison statistics (this transaction vs the account's own baseline and vs the population)
3. Gets a risk score from an XGBoost model exposed as a tool
4. Decides `CLEAR` or `ESCALATE`
5. Writes a short rationale a human analyst can read in under 30 seconds

A reviewer agent checks every decision before it is final. A Gradio UI lets a human browse the case queue, see the evidence, and agree or override. Everything ships in Docker.

**Required stack:** CrewAI, XGBoost, Polars, Gradio, Docker.

## 2. Dataset decision: use IEEE-CIS, not ULB

| | ULB Credit Card Fraud | IEEE-CIS Fraud Detection |
|---|---|---|
| Size | ~285k transactions, 492 fraud | ~590k train transactions, ~3.5% fraud |
| Features | `Time`, `Amount`, PCA components `V1`..`V28` | Raw-ish fields: `card1..card6`, `addr1/2`, email domains, `C`, `D`, `M`, `V` columns, identity table |
| Account / card ID | **None** | Can build one (see below) |

The project's core step is "pull the account's history." ULB has no account or card identifier at all, so that step would be fake. IEEE-CIS has card and address fields that let us build a synthetic account key.

**Account key (`uid`):** start with `card1 + addr1 + P_emaildomain`. Optionally refine with the "first seen day" trick: `floor(TransactionDT / 86400) - D1`, which approximates the day the card was first used. Document the chosen key and its coverage stats (accounts, median history length) in `docs/data.md`.

**Access:** requires a free Kaggle account, accepting the competition rules, and an API token in `~/.kaggle/kaggle.json`. Never commit data or credentials. Download through `make data`.

## 3. Architecture

```
            ┌──────────────────────────── Gradio Case Review UI ───────────────────────────┐
            │  queue of flagged txns │ evidence panel │ decision + rationale │ agree/override │
            └──────────────────────────────────────┬───────────────────────────────────────┘
                                                   │
                                     CrewAI Crew (sequential process)
                   ┌───────────────────────────────┴───────────────────────────────┐
                   │  Investigator agent ──────────────▶ Reviewer agent            │
                   │   uses tools, drafts decision        checks evidence vs claim │
                   └───────┬───────────────┬───────────────┬───────────────────────┘
                           │               │               │
                 get_account_history  compare_stats   score_transaction
                       (Polars)         (Polars)         (XGBoost)
                           │               │               │
                           └────── Parquet store (data/processed/) ──────┘
```

## 4. Components and contracts

### 4.1 Data layer (Polars)
- Convert raw CSVs to Parquet once (`transactions.parquet`, joined with identity).
- Use lazy frames (`pl.scan_parquet`) for all queries.
- **As-of rule:** every history query takes `as_of_dt` and filters `TransactionDT < as_of_dt`. This is the single most important correctness rule in the project. A test must prove no future rows leak.

### 4.2 Risk model (XGBoost)
- **Split by time, not randomly:** first ~80% of `TransactionDT` for train/validation, last ~20% held out. The held-out window is where flagged cases come from.
- Handle imbalance with `scale_pos_weight` and report **PR-AUC** (primary) and ROC-AUC.
- Save the model plus a `feature_list.json`. Include SHAP or XGBoost `pred_contribs` top-5 drivers per prediction so the agent can explain the score.
- Pick a flag threshold on validation (e.g., top N% of scores or a target precision) and document it.

### 4.3 Tools (CrewAI tools, plain Python underneath, unit tested without an LLM)

```python
get_account_history(uid: str, as_of_dt: int, limit: int = 50) -> dict
# rows: amount, product, time, device/email fields; plus count, span_days

compare_stats(transaction_id: int) -> dict
# amount z-score vs account mean/std, amount percentile vs population,
# time since last txn, txn velocity (1h / 24h / 7d), new device/email/addr flags,
# account age in days. Missing history → explicit "insufficient_history": true

score_transaction(transaction_id: int) -> dict
# {"score": 0.0-1.0, "threshold": float, "top_drivers": [{"feature","contribution"}]}
```

All tools return JSON-serializable dicts. No tool returns the `isFraud` label. The label is only used for model training and offline evaluation.

### 4.4 Agents (CrewAI)
- **Investigator:** must call all three tools before deciding. Output is structured (Pydantic):
  ```
  decision: CLEAR | ESCALATE
  confidence: low | medium | high
  rationale: str (≤ 80 words, cites at least 2 specific numbers from tool output)
  evidence: list[str]
  ```
- **Reviewer:** receives the investigator's output plus the raw tool output. Checks that every number in the rationale appears in the evidence, that the decision is consistent with the policy below, and that the rationale is readable. Can approve or flip to `ESCALATE` with a note. Reviewer may never flip `ESCALATE` to `CLEAR` (fail safe).

### 4.5 Decision policy (give agents this explicitly)
- Score ≥ high threshold → `ESCALATE` unless history strongly explains it (and the reviewer must sign off).
- Score in the gray zone → decide using comparison stats (amount anomaly, velocity spike, new device/email).
- `insufficient_history` → lean `ESCALATE`.
- Document the policy in `docs/policy.md`. Also build a **rules-only baseline** (no LLM) that applies the same policy mechanically, so we can show what the agents add.

### 4.6 Gradio UI
- Case queue table (txn id, score, decision, status)
- Case detail: history chart, stats table, score + top drivers, rationale, reviewer note
- Buttons: Agree / Override, with the analyst's choice logged to a CSV or SQLite file
- "Run investigation" button for a single case; batch mode for N cases

### 4.7 Docker
- One image, `docker compose up` brings up the UI on port 7860.
- Data and model mounted as volumes, not baked into the image.
- LLM settings through `.env` (`.env.example` committed, `.env` git-ignored).

## 5. Repo layout

```
fraud-investigator/
├── src/fraud_investigator/
│   ├── data/        # ingest.py, uid.py, store.py
│   ├── model/       # train.py, evaluate.py, explain.py
│   ├── tools/       # history.py, stats.py, score.py
│   ├── crew/        # agents.py, tasks.py, crew.py, schemas.py
│   ├── baseline/    # rules.py
│   └── ui/          # app.py
├── tests/
├── notebooks/       # EDA and model report
├── docs/            # data.md, policy.md, eval.md, architecture.md
├── Dockerfile, docker-compose.yml, Makefile, pyproject.toml, .env.example
└── README.md
```

## 6. Sprint plan

### Sprint 1: Data and model
- [ ] Repo scaffold, `pyproject.toml`, Makefile (`data`, `train`, `eval`, `test`, `ui`), CI running tests and lint
- [ ] Kaggle download + Parquet conversion
- [ ] `uid` construction with coverage stats in `docs/data.md`
- [ ] EDA notebook (fraud rate, amount distributions, history length per uid)
- [ ] Time-based split, XGBoost training, PR-AUC/ROC-AUC report, threshold selection
- **Done when:** `make train` reproduces the model and `docs/eval.md` shows the metrics.

### Sprint 2: Tools and crew
- [ ] Three tools with unit tests, including a leakage test for the as-of rule
- [ ] Pydantic output schema
- [ ] Investigator + reviewer crew, sequential process
- [ ] Rules-only baseline
- [ ] Batch runner: investigate a sample of flagged held-out cases (start with ~200, stratified to include fraud)
- **Done when:** a batch run writes `results.jsonl` with decision, rationale, reviewer note, and token cost per case.

### Sprint 3: UI, packaging, evaluation
- [ ] Gradio case review UI
- [ ] Dockerfile + compose, clean-machine test
- [ ] Evaluation in `docs/eval.md`: model-only vs rules baseline vs agent crew on escalation recall, precision, false-escalation rate, plus reviewer flip rate, average latency, and cost per case
- [ ] Hand-grade 20 rationales for faithfulness (numbers match tool output) and readability
- [ ] README with setup, architecture diagram, results, limitations
- **Done when:** `docker compose up` on a fresh machine runs the demo end to end.

## 7. Guardrails for the team
- No `isFraud` in any tool output, prompt, or UI field before the analyst decides.
- No random train/test split. No future rows in history queries.
- No data files, Kaggle tokens, or API keys in git.
- Pin dependency versions. CrewAI's API moves fast, so check current docs rather than relying on older examples.
- Tools must work and be tested without an LLM; the crew is a layer on top.
- Keep LLM cost visible: log tokens per case.

## 8. Decisions (confirmed by Myles, 2026-10-20)
- **Due date:** December 10, 2026. Target finish is well before that:
  - Sprint 1 (data + model): done by **Oct 31**
  - Sprint 2 (tools + crew): done by **Nov 10**
  - Sprint 3 (UI + Docker + eval): done by **Nov 21**
  - Nov 22 to Dec 10: buffer, polish, and Myles's own walkthrough of the code
- **LLM provider:** hosted API model through CrewAI's LiteLLM layer, set in `.env` (`LLM_MODEL`, API key). Use a small, cheap tool-calling model for batch runs. Keep the model swappable so a local Ollama model can be dropped in by changing `.env` only. Log tokens and cost per case.
- **AI policy:** the course allows an AI-built implementation.
- **Dataset:** IEEE-CIS Fraud Detection.

## 9. Still open (not blocking Sprint 1)
- Final deliverables beyond code (report, slides, live demo?) and the rubric. Build `docs/eval.md` and the README so they can become a report or slides later.

## 10. Prerequisites Myles does by hand (agents cannot)
- Create/sign in to Kaggle, open the IEEE-CIS competition page, and accept its rules
- Download the Kaggle API token to `~/.kaggle/kaggle.json`
- Get an LLM API key and put it in the local `.env`
