"""Offline comparison of model-only, rules-only and agent-crew decisions on held-out cases.

Labels are joined here, after decisions are made, and never shown to the tools or agents.
"""

import argparse
import json
from pathlib import Path

import polars as pl


def load_results(path: Path) -> pl.DataFrame:
    """Read a results JSONL file, dropping cases that errored."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    records = [record for record in records if "error" not in record]
    if not records:
        return pl.DataFrame()
    keep = [
        "transaction_id",
        "decision",
        "score",
        "threshold",
        "reviewer_flipped",
        "token_cost",
        "total_tokens",
        "latency_s",
    ]
    return pl.DataFrame([{key: record.get(key) for key in keep} for record in records])


def decision_metrics(decisions: list[str], labels: list[int]) -> dict[str, float | int]:
    """Escalation recall, precision and false-escalation rate for one system."""
    escalated = [decision == "ESCALATE" for decision in decisions]
    true_pos = sum(1 for flag, label in zip(escalated, labels) if flag and label == 1)
    false_pos = sum(1 for flag, label in zip(escalated, labels) if flag and label == 0)
    positives = sum(labels)
    negatives = len(labels) - positives
    return {
        "cases": len(labels),
        "escalated": sum(escalated),
        "escalation_recall": true_pos / positives if positives else 0.0,
        "escalation_precision": true_pos / (true_pos + false_pos)
        if (true_pos + false_pos)
        else 0.0,
        "false_escalation_rate": false_pos / negatives if negatives else 0.0,
    }


def evaluate(result_paths: dict[str, Path], parquet_path: Path) -> dict[str, dict[str, object]]:
    """Return a metrics table keyed by system name, plus model-only from the scores."""
    labels = pl.read_parquet(parquet_path, columns=["TransactionID", "isFraud"]).rename(
        {"TransactionID": "transaction_id"}
    )
    table: dict[str, dict[str, object]] = {}
    for name, path in result_paths.items():
        if not path.exists():
            continue
        results = load_results(path)
        if results.is_empty():
            continue
        joined = results.join(labels, on="transaction_id", how="inner")
        label_list = joined.get_column("isFraud").to_list()
        if "model-only" not in table:
            model_decisions = [
                "ESCALATE" if score >= threshold else "CLEAR"
                for score, threshold in zip(joined["score"], joined["threshold"])
            ]
            table["model-only"] = decision_metrics(model_decisions, label_list)
        row: dict[str, object] = decision_metrics(joined["decision"].to_list(), label_list)
        row["reviewer_flip_rate"] = float(joined["reviewer_flipped"].cast(pl.Float64).mean() or 0)
        row["avg_latency_s"] = float(joined["latency_s"].mean() or 0)
        row["avg_tokens"] = float(joined["total_tokens"].mean() or 0)
        row["cost_per_case_usd"] = float(joined["token_cost"].mean() or 0)
        table[name] = row
    return table


def to_markdown(table: dict[str, dict[str, object]]) -> str:
    """Render the comparison as a Markdown table for docs/eval.md and the slides."""
    columns = [
        ("cases", "Cases", "{:d}"),
        ("escalation_recall", "Esc. recall", "{:.1%}"),
        ("escalation_precision", "Esc. precision", "{:.1%}"),
        ("false_escalation_rate", "False esc. rate", "{:.1%}"),
        ("reviewer_flip_rate", "Reviewer flips", "{:.1%}"),
        ("avg_latency_s", "Avg latency (s)", "{:.2f}"),
        ("cost_per_case_usd", "Cost/case ($)", "{:.4f}"),
    ]
    lines = [
        "| System | " + " | ".join(title for _, title, _ in columns) + " |",
        "| --- |" + " ---: |" * len(columns),
    ]
    for name, row in table.items():
        cells = [fmt.format(row[key]) if key in row else "n/a" for key, _, fmt in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse result and data locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/transactions.parquet"))
    parser.add_argument("--rules", type=Path, default=Path("results/rules.jsonl"))
    parser.add_argument("--crew", type=Path, default=Path("results/crew.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/comparison.json"))
    return parser.parse_args()


def main() -> None:
    """Print and save the three-way comparison."""
    args = parse_args()
    table = evaluate({"rules-only": args.rules, "agent crew": args.crew}, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(to_markdown(table))


if __name__ == "__main__":
    main()
