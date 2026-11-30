"""Gradio case review UI: browse flagged cases, inspect evidence, agree or override.

The isFraud label is never loaded here. Analysts decide from the same evidence the agents saw.
"""

import csv
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import gradio as gr
import polars as pl

from fraud_investigator.crew.llm import load_settings
from fraud_investigator.crew.runner import (
    DEFAULT_DATA,
    case_context,
    investigate_with_crew,
    investigate_with_rules,
    select_held_out_ids,
)
from fraud_investigator.tools.history import get_account_history
from fraud_investigator.tools.score import score_transaction
from fraud_investigator.tools.stats import compare_stats

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "results"))
ANALYST_LOG = RESULTS_DIR / "analyst_log.csv"
LOG_FIELDS = [
    "logged_at",
    "transaction_id",
    "system_decision",
    "analyst_decision",
    "action",
    "note",
]
QUEUE_COLUMNS = ["transaction_id", "score", "decision", "mode", "status"]


def results_files() -> list[Path]:
    """Crew results first so they win over rules results for the same case."""
    return [RESULTS_DIR / "crew.jsonl", RESULTS_DIR / "rules.jsonl"]


def load_cases() -> dict[int, dict[str, object]]:
    """Latest record per transaction across results files, crew preferred over rules."""
    cases: dict[int, dict[str, object]] = {}
    for path in reversed(results_files()):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if "error" not in record:
                cases[int(record["transaction_id"])] = record
    return cases


def analyst_actions() -> dict[int, dict[str, str]]:
    """Most recent analyst action per case."""
    if not ANALYST_LOG.exists():
        return {}
    with ANALYST_LOG.open(encoding="utf-8", newline="") as handle:
        return {int(row["transaction_id"]): row for row in csv.DictReader(handle)}


def queue_frame():
    """Queue table: highest model score first, with review status."""
    actions = analyst_actions()
    rows = [
        {
            "transaction_id": tid,
            "score": round(float(record.get("score") or 0), 3),
            "decision": record.get("decision"),
            "mode": record.get("mode", "rules"),
            "status": actions[tid]["action"].title() if tid in actions else "Pending",
        }
        for tid, record in load_cases().items()
    ]
    if not rows:
        return pl.DataFrame(schema={column: pl.Utf8 for column in QUEUE_COLUMNS}).to_pandas()
    return pl.DataFrame(rows).sort("score", descending=True).to_pandas()


def stats_table(stats: dict[str, object]) -> pl.DataFrame:
    """Two-column view of comparison statistics."""
    return pl.DataFrame(
        {"statistic": list(stats), "value": [_fmt(value) for value in stats.values()]}
    ).filter(pl.col("statistic") != "transaction_id")


def drivers_table(score: dict[str, object]) -> pl.DataFrame:
    """Top model drivers, pushing the score up (+) or down (-)."""
    drivers = score.get("top_drivers") or []
    return pl.DataFrame(
        {
            "feature": [driver["feature"] for driver in drivers],
            "contribution": [round(float(driver["contribution"]), 3) for driver in drivers],
            "effect": [
                "raises risk" if driver["contribution"] > 0 else "lowers risk" for driver in drivers
            ],
        }
    )


def history_frame(transaction_id: int) -> pl.DataFrame:
    """Prior transactions for the chart, with time in days so the axis is readable."""
    context = case_context(transaction_id)
    if not context["uid"]:
        return pl.DataFrame({"day": [], "amount": [], "kind": []})
    history = get_account_history(context["uid"], context["as_of_dt"], limit=50)
    rows = [
        {"day": row["TransactionDT"] / 86_400, "amount": row["TransactionAmt"], "kind": "prior"}
        for row in history["rows"]
    ]
    current = pl.scan_parquet(DEFAULT_DATA).filter(pl.col("TransactionID") == transaction_id)
    amount = current.select("TransactionAmt").collect().item()
    rows.append({"day": context["as_of_dt"] / 86_400, "amount": amount, "kind": "this case"})
    return pl.DataFrame(rows).sort("day")


def show_case(transaction_id: float | int | None):
    """Load all evidence panels for one case."""
    if not transaction_id:
        return _empty_detail("Pick a case from the queue or type a TransactionID.")
    tid = int(transaction_id)
    record = load_cases().get(tid)
    try:
        score = score_transaction(tid)
        stats = compare_stats(tid)
        history = history_frame(tid)
    except Exception as error:
        return _empty_detail(f"Could not load evidence for {tid}: {error}")

    if record:
        header = (
            f"### Case {tid}: **{record['decision']}**"
            f" ({record.get('mode', 'rules')}"
            + (f", confidence {record['confidence']}" if record.get("confidence") else "")
            + ")"
        )
        rationale = record.get("rationale", "")
        note = record.get("reviewer_note", "")
        if record.get("reviewer_flipped"):
            note = "**Reviewer changed the decision.** " + note
    else:
        header = f"### Case {tid}: not investigated yet"
        rationale, note = "Press Run investigation.", ""

    score_md = (
        f"**Model score:** {score['score']:.3f} &nbsp; **Threshold:** {score['threshold']:.3f}"
        f" &nbsp; ({'above' if score['score'] >= score['threshold'] else 'below'} threshold)"
    )
    return (
        header,
        score_md,
        rationale,
        note,
        history.to_pandas(),
        stats_table(stats).to_pandas(),
        drivers_table(score).to_pandas(),
        tid,
    )


def _empty_detail(message: str):
    empty = pl.DataFrame().to_pandas()
    return (f"### {message}", "", "", "", empty, empty, empty, None)


def record_action(transaction_id: int | None, action: str, note: str):
    """Log an analyst's agree or override decision."""
    if not transaction_id:
        return "Select a case first.", queue_frame()
    record = load_cases().get(int(transaction_id))
    if record is None:
        return "Run the investigation before reviewing it.", queue_frame()
    system = str(record["decision"])
    if action == "agree":
        analyst = system
    else:
        analyst = "CLEAR" if system == "ESCALATE" else "ESCALATE"
    ANALYST_LOG.parent.mkdir(parents=True, exist_ok=True)
    new_file = not ANALYST_LOG.exists()
    with ANALYST_LOG.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "logged_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "transaction_id": int(transaction_id),
                "system_decision": system,
                "analyst_decision": analyst,
                "action": "agreed" if action == "agree" else "overridden",
                "note": note,
            }
        )
    verb = "agreed" if action == "agree" else "overrode"
    return f"Logged: analyst {verb}, final decision {analyst}.", queue_frame()


def run_one(transaction_id: float | int | None, use_crew: bool):
    """Investigate a single case and append it to the matching results file."""
    if not transaction_id:
        return "Type a TransactionID first.", queue_frame()
    tid = int(transaction_id)
    try:
        if use_crew:
            record = investigate_with_crew(tid)
        else:
            record = investigate_with_rules(tid)
    except Exception as error:
        return f"Investigation failed: {error}", queue_frame()
    _append(record)
    return f"Case {tid}: {record['decision']} ({record['mode']}).", queue_frame()


def run_batch_ui(count: float, use_crew: bool, progress=gr.Progress()):
    """Investigate the next N held-out cases that are not in the queue yet."""
    done = set(load_cases())
    candidates = [tid for tid in select_held_out_ids(DEFAULT_DATA, 1_000) if tid not in done]
    todo = candidates[: int(count)]
    for tid in progress.tqdm(todo, desc="Investigating"):
        try:
            record = investigate_with_crew(tid) if use_crew else investigate_with_rules(tid)
            _append(record)
        except Exception as error:
            _append({"transaction_id": tid, "error": repr(error)}, crew=use_crew)
    return f"Investigated {len(todo)} cases.", queue_frame()


def _append(record: dict[str, object], crew: bool | None = None) -> None:
    is_crew = record.get("mode") == "crew" if crew is None else crew
    path = RESULTS_DIR / ("crew.jsonl" if is_crew else "rules.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "n/a" if value is None else str(value)


def build_app() -> gr.Blocks:
    """Assemble the case review interface."""
    crew_available = load_settings() is not None
    with gr.Blocks(title="Fraud Investigator", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            "# Fraud Investigator: case review\n"
            "Agent decisions with the evidence behind them. You make the final call."
        )
        selected = gr.State(None)
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("## Case queue")
                queue = gr.Dataframe(value=queue_frame(), interactive=False, wrap=True)
                with gr.Row():
                    case_id = gr.Number(label="TransactionID", precision=0)
                    use_crew = gr.Checkbox(
                        label="Use agent crew"
                        if crew_available
                        else "Agent crew (set LLM in .env)",
                        value=crew_available,
                        interactive=crew_available,
                    )
                with gr.Row():
                    open_btn = gr.Button("Open case")
                    run_btn = gr.Button("Run investigation", variant="primary")
                with gr.Row():
                    batch_n = gr.Number(label="Batch size", value=5, precision=0, minimum=1)
                    batch_btn = gr.Button("Run batch")
                status = gr.Markdown()
            with gr.Column(scale=3):
                header = gr.Markdown("### Pick a case from the queue")
                score_md = gr.Markdown()
                rationale = gr.Textbox(label="Investigator rationale", lines=4, interactive=False)
                reviewer = gr.Markdown(label="Reviewer note")
                chart = gr.ScatterPlot(
                    x="day",
                    y="amount",
                    color="kind",
                    label="Account history (amount by day)",
                    x_title="Day in dataset",
                    y_title="Amount ($)",
                    height=320,
                )
                with gr.Row():
                    stats = gr.Dataframe(label="Comparison stats", interactive=False)
                    drivers = gr.Dataframe(label="Top model drivers", interactive=False)
                note = gr.Textbox(label="Analyst note (optional)")
                with gr.Row():
                    agree_btn = gr.Button("Agree", variant="primary")
                    override_btn = gr.Button("Override", variant="stop")

        detail = [header, score_md, rationale, reviewer, chart, stats, drivers, selected]

        def on_select(frame, event: gr.SelectData):
            row = event.index[0]
            tid = int(frame.iloc[row]["transaction_id"]) if hasattr(frame, "iloc") else None
            return (tid, *show_case(tid))

        queue.select(on_select, inputs=queue, outputs=[case_id, *detail])
        open_btn.click(show_case, inputs=case_id, outputs=detail)
        run_btn.click(run_one, inputs=[case_id, use_crew], outputs=[status, queue]).then(
            show_case, inputs=case_id, outputs=detail
        )
        batch_btn.click(run_batch_ui, inputs=[batch_n, use_crew], outputs=[status, queue])
        agree_btn.click(
            lambda tid, text: record_action(tid, "agree", text),
            inputs=[selected, note],
            outputs=[status, queue],
        )
        override_btn.click(
            lambda tid, text: record_action(tid, "override", text),
            inputs=[selected, note],
            outputs=[status, queue],
        )
    return app


def main() -> None:
    """Launch on 0.0.0.0:7860 so it also works inside Docker."""
    build_app().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860)


if __name__ == "__main__":
    main()
