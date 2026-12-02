"""Gradio case review UI: browse flagged cases, inspect evidence, agree or override.

The isFraud label is never loaded here. Analysts decide from the same evidence the agents saw.
"""

import csv
import html
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import gradio as gr
import pandas as pd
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
QUEUE_COLUMNS = ["Case", "Risk score", "Decision", "Decided by", "Status"]
STATS_COLUMNS = ["Signal", "Value"]
DRIVER_COLUMNS = ["Model feature", "Contribution", "Effect"]
PRIOR, CURRENT = "earlier transactions", "this transaction"

STAT_LABELS = {
    "insufficient_history": "No prior history",
    "history_count": "Prior transactions",
    "amount_z_score": "Amount vs normal (z-score)",
    "amount_percentile": "Amount percentile for account",
    "seconds_since_last_transaction": "Time since last transaction",
    "velocity_1h": "Transactions in last hour",
    "velocity_24h": "Transactions in last 24 hours",
    "velocity_7d": "Transactions in last 7 days",
    "new_device": "New device",
    "new_email": "New email domain",
    "new_address": "New address",
    "account_age_days": "Account age (days)",
}

CSS = """
.badge{display:inline-block;padding:4px 12px;border-radius:6px;font-weight:700;font-size:15px;
  letter-spacing:.5px;margin:0 4px}
.badge.esc{background:#FFB703;color:#1a1300}
.badge.clr{background:#2EC4B6;color:#06211e}
.badge.none{background:#5b6b70;color:#fff}
.case-head{font-size:22px;font-weight:700;margin:4px 0 6px}
.case-sub{font-size:15px;opacity:.85}
.flow-arrow{font-weight:700;margin:0 4px}
.summary{display:flex;gap:12px;flex-wrap:wrap}
.summary .tile{flex:1;min-width:130px;border:1px solid rgba(127,127,127,.35);border-radius:8px;
  padding:10px 14px}
.summary .num{font-size:26px;font-weight:700}
.summary .lbl{font-size:13px;opacity:.8}
.reviewer{border-left:5px solid #2EC4B6;padding:10px 14px;border-radius:0 6px 6px 0;
  background:rgba(46,196,182,.08);font-size:15px;line-height:1.5}
.reviewer.flipped{border-left-color:#FFB703;background:rgba(255,183,3,.10)}
.reviewer .title{font-weight:700;margin-bottom:4px}
"""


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


def _made_by(record: dict[str, object]) -> str:
    return "Agents" if record.get("mode") == "crew" else "Rules"


def queue_frame() -> pd.DataFrame:
    """Queue table: highest model score first, with review status."""
    actions = analyst_actions()
    rows = [
        {
            "Case": tid,
            "Risk score": round(float(record.get("score") or 0), 3),
            "Decision": record.get("decision"),
            "Decided by": _made_by(record),
            "Status": actions[tid]["action"].title() if tid in actions else "Pending",
        }
        for tid, record in load_cases().items()
    ]
    if not rows:
        return pd.DataFrame(columns=QUEUE_COLUMNS)
    return pd.DataFrame(rows).sort_values("Risk score", ascending=False, ignore_index=True)


def summary_html() -> str:
    """Tiles summarising the queue: size, escalations, reviews and agent cost."""
    cases = load_cases()
    actions = analyst_actions()
    escalated = sum(1 for record in cases.values() if record.get("decision") == "ESCALATE")
    reviewed = sum(1 for tid in cases if tid in actions)
    crew = [record for record in cases.values() if record.get("mode") == "crew"]
    flips = sum(1 for record in crew if record.get("reviewer_flipped"))
    costs = [float(record.get("token_cost") or 0) for record in crew]
    cost = f"${sum(costs) / len(costs):.3f}" if crew and any(costs) else "n/a"
    tiles = [
        (len(cases), "cases in queue"),
        (escalated, "escalated"),
        (f"{reviewed} / {len(cases)}", "reviewed by analyst"),
        (flips, "reviewer changed decision"),
        (cost, "agent cost per case"),
    ]
    cells = "".join(
        f'<div class="tile"><div class="num">{value}</div><div class="lbl">{label}</div></div>'
        for value, label in tiles
    )
    return f'<div class="summary">{cells}</div>'


def badge(decision: object) -> str:
    """Colored decision label that also says the decision in words."""
    text = str(decision or "NOT RUN")
    kind = {"ESCALATE": "esc", "CLEAR": "clr"}.get(text, "none")
    return f'<span class="badge {kind}">{html.escape(text)}</span>'


def _fmt_stat(key: str, value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if key == "amount_percentile" and isinstance(value, int | float):
        return f"{float(value):.0%}"
    if key == "seconds_since_last_transaction" and isinstance(value, int | float):
        seconds = float(value)
        if seconds < 3_600:
            return f"{seconds / 60:.0f} min"
        if seconds < 86_400:
            return f"{seconds / 3_600:.1f} hours"
        return f"{seconds / 86_400:.1f} days"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def stats_table(stats: dict[str, object]) -> pd.DataFrame:
    """Readable view of the comparison statistics."""
    rows = [
        {"Signal": STAT_LABELS.get(key, key), "Value": _fmt_stat(key, value)}
        for key, value in stats.items()
        if key != "transaction_id"
    ]
    return pd.DataFrame(rows, columns=STATS_COLUMNS)


def drivers_table(score: dict[str, object]) -> pd.DataFrame:
    """Top model drivers, pushing the score up or down."""
    rows = [
        {
            "Model feature": driver["feature"],
            "Contribution": round(float(driver["contribution"]), 3),
            "Effect": "raises risk" if driver["contribution"] > 0 else "lowers risk",
        }
        for driver in score.get("top_drivers") or []
    ]
    return pd.DataFrame(rows, columns=DRIVER_COLUMNS)


def history_frame(transaction_id: int) -> pd.DataFrame:
    """Prior transactions for the chart, with time in days so the axis is readable."""
    context = case_context(transaction_id)
    rows: list[dict[str, object]] = []
    if context["uid"]:
        history = get_account_history(context["uid"], context["as_of_dt"], limit=50)
        rows = [
            {"day": row["TransactionDT"] / 86_400, "amount": row["TransactionAmt"], "kind": PRIOR}
            for row in history["rows"]
        ]
    current = pl.scan_parquet(DEFAULT_DATA).filter(pl.col("TransactionID") == transaction_id)
    amount = current.select("TransactionAmt").collect().item()
    rows.append({"day": context["as_of_dt"] / 86_400, "amount": amount, "kind": CURRENT})
    return pd.DataFrame(rows).sort_values("day", ignore_index=True)


def header_html(tid: int, record: dict[str, object] | None, score: dict[str, object]) -> str:
    """Case title with decision badges, who decided, and score versus threshold."""
    if record is None:
        decision_line = f"{badge(None)} <span class='case-sub'>Press Run investigation.</span>"
    elif record.get("mode") == "crew" and record.get("reviewer_flipped"):
        decision_line = (
            f"Investigator {badge(record.get('investigator_decision'))}"
            f"<span class='flow-arrow'>→</span>Reviewer {badge(record.get('decision'))}"
        )
    else:
        decision_line = f"{_made_by(record)} {badge(record.get('decision'))}"
        if record.get("confidence"):
            decision_line += f" <span class='case-sub'>confidence {record['confidence']}</span>"
    above = score["score"] >= score["threshold"]
    score_line = (
        f"Model score <b>{score['score']:.3f}</b> vs threshold <b>{score['threshold']:.3f}</b>"
        f" ({'above' if above else 'below'} threshold)"
    )
    return (
        f"<div class='case-head'>Case {tid}</div><div>{decision_line}</div>"
        f"<div class='case-sub' style='margin-top:6px'>{score_line}</div>"
    )


def reviewer_html(record: dict[str, object] | None) -> str:
    """Reviewer note in a callout; amber when the reviewer changed the decision."""
    if record is None:
        return ""
    if record.get("mode") != "crew":
        return "<div class='reviewer'>Rules-only decision. No reviewer step.</div>"
    flipped = bool(record.get("reviewer_flipped"))
    title = "Reviewer changed the decision" if flipped else "Reviewer agreed"
    note = html.escape(str(record.get("reviewer_note") or ""))
    css = "reviewer flipped" if flipped else "reviewer"
    return f"<div class='{css}'><div class='title'>{title}</div>{note}</div>"


def show_case(transaction_id: float | int | None):
    """Load all evidence panels for one case."""
    if not transaction_id:
        return _empty_detail("Pick a case from the queue or type a case number.")
    tid = int(transaction_id)
    record = load_cases().get(tid)
    try:
        score = score_transaction(tid)
        stats = compare_stats(tid)
        history = history_frame(tid)
    except Exception as error:
        return _empty_detail(f"Could not load evidence for {tid}: {error}")
    rationale = record.get("rationale", "") if record else ""
    return (
        header_html(tid, record, score),
        rationale,
        reviewer_html(record),
        history,
        stats_table(stats),
        drivers_table(score),
        tid,
    )


def _empty_detail(message: str):
    return (
        f"<div class='case-sub'>{html.escape(message)}</div>",
        "",
        "",
        pd.DataFrame(columns=["day", "amount", "kind"]),
        pd.DataFrame(columns=STATS_COLUMNS),
        pd.DataFrame(columns=DRIVER_COLUMNS),
        None,
    )


def record_action(transaction_id: int | None, action: str, note: str):
    """Log an analyst's agree or override decision."""
    if not transaction_id:
        return "Select a case first.", queue_frame(), summary_html()
    record = load_cases().get(int(transaction_id))
    if record is None:
        return "Run the investigation before reviewing it.", queue_frame(), summary_html()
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
    message = f"Logged: analyst {verb} on case {int(transaction_id)}, final decision {analyst}."
    return message, queue_frame(), summary_html()


def run_one(transaction_id: float | int | None, use_crew: bool):
    """Investigate a single case and append it to the matching results file."""
    if not transaction_id:
        return "Type a case number first.", queue_frame(), summary_html()
    tid = int(transaction_id)
    try:
        record = investigate_with_crew(tid) if use_crew else investigate_with_rules(tid)
    except Exception as error:
        return f"Investigation failed: {error}", queue_frame(), summary_html()
    _append(record)
    message = f"Case {tid}: {record['decision']} ({_made_by(record).lower()})."
    return message, queue_frame(), summary_html()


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
    return f"Investigated {len(todo)} cases.", queue_frame(), summary_html()


def _append(record: dict[str, object], crew: bool | None = None) -> None:
    is_crew = record.get("mode") == "crew" if crew is None else crew
    path = RESULTS_DIR / ("crew.jsonl" if is_crew else "rules.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def build_app() -> gr.Blocks:
    """Assemble the case review interface."""
    crew_available = load_settings() is not None
    with gr.Blocks(title="Fraud Investigator", theme=gr.themes.Soft(), css=CSS) as app:
        gr.Markdown(
            "# Fraud Investigator: case review\n"
            "Agent decisions with the evidence behind them. You make the final call."
        )
        summary = gr.HTML(summary_html())
        selected = gr.State(None)
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Case queue")
                queue = gr.Dataframe(
                    value=queue_frame(),
                    interactive=False,
                    column_widths=["24%", "18%", "22%", "18%", "18%"],
                    max_height=420,
                )
                with gr.Row():
                    case_id = gr.Number(label="Case number", precision=0)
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
                header = gr.HTML(
                    "<div class='case-sub'>Pick a case from the queue or type a case number.</div>"
                )
                rationale = gr.Textbox(label="Investigator rationale", lines=3, interactive=False)
                reviewer = gr.HTML()
                chart = gr.ScatterPlot(
                    x="day",
                    y="amount",
                    color="kind",
                    color_map={PRIOR: "#2EC4B6", CURRENT: "#FFB703"},
                    label="Account history: amount by day",
                    x_title="Day in dataset",
                    y_title="Amount ($)",
                    color_title="",
                    height=300,
                )
                with gr.Row():
                    stats = gr.Dataframe(
                        value=pd.DataFrame(columns=STATS_COLUMNS),
                        label="Comparison with the account's normal behavior",
                        interactive=False,
                        wrap=True,
                    )
                    drivers = gr.Dataframe(
                        value=pd.DataFrame(columns=DRIVER_COLUMNS),
                        label="Why the model scored it this way",
                        interactive=False,
                    )
                note = gr.Textbox(label="Analyst note (optional)")
                with gr.Row():
                    agree_btn = gr.Button("Agree", variant="primary")
                    override_btn = gr.Button("Override", variant="stop")

        detail = [header, rationale, reviewer, chart, stats, drivers, selected]
        refresh = [status, queue, summary]

        def on_select(frame, event: gr.SelectData):
            row = event.index[0]
            tid = int(frame.iloc[row]["Case"]) if hasattr(frame, "iloc") else None
            return (tid, *show_case(tid))

        queue.select(on_select, inputs=queue, outputs=[case_id, *detail])
        open_btn.click(show_case, inputs=case_id, outputs=detail)
        run_btn.click(run_one, inputs=[case_id, use_crew], outputs=refresh).then(
            show_case, inputs=case_id, outputs=detail
        )
        batch_btn.click(run_batch_ui, inputs=[batch_n, use_crew], outputs=refresh)
        agree_btn.click(
            lambda tid, text: record_action(tid, "agree", text),
            inputs=[selected, note],
            outputs=refresh,
        )
        override_btn.click(
            lambda tid, text: record_action(tid, "override", text),
            inputs=[selected, note],
            outputs=refresh,
        )
    return app


def main() -> None:
    """Launch on 0.0.0.0:7860 so it also works inside Docker."""
    build_app().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860)


if __name__ == "__main__":
    main()
