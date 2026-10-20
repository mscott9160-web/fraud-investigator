"""Batch investigation runner for offline rules evaluation and later crew execution."""

import argparse
import json
from pathlib import Path

import polars as pl

from fraud_investigator.baseline.rules import decide
from fraud_investigator.tools.score import score_transaction
from fraud_investigator.tools.stats import compare_stats


def select_held_out_ids(parquet_path: Path, limit: int) -> list[int]:
    """Deterministically sample held-out cases, reserving half for known offline fraud examples."""
    transactions = pl.read_parquet(parquet_path).sort("TransactionDT")
    split_dt = transactions.get_column("TransactionDT").quantile(0.8, interpolation="linear")
    holdout = transactions.filter(pl.col("TransactionDT") >= split_dt)
    positive_count = min(limit // 2, holdout.filter(pl.col("isFraud") == 1).height)
    positive_ids = (
        holdout.filter(pl.col("isFraud") == 1).head(positive_count).get_column("TransactionID")
    )
    remaining_ids = (
        holdout.filter(pl.col("isFraud") == 0)
        .head(limit - positive_count)
        .get_column("TransactionID")
    )
    return (positive_ids.append(remaining_ids)).to_list()


def investigate_with_rules(
    transaction_id: int,
    score_fn=score_transaction,
    stats_fn=compare_stats,
) -> dict[str, object]:
    """Create a label-free baseline investigation record from existing tool outputs."""
    score = score_fn(transaction_id)
    stats = stats_fn(transaction_id)
    baseline = decide(score["score"], score["threshold"], stats)
    rationale = (
        f"Score {score['score']:.3f} against threshold {score['threshold']:.3f}; "
        f"prior-history count is {stats['history_count']} "
        f"and one-hour velocity is {stats['velocity_1h']}. "
        f"Decision: {baseline['decision']}."
    )
    return {
        "transaction_id": transaction_id,
        "decision": baseline["decision"],
        "rationale": rationale,
        "evidence": [
            f"score={score['score']:.3f}",
            f"threshold={score['threshold']:.3f}",
            f"history_count={stats['history_count']}",
            f"velocity_1h={stats['velocity_1h']}",
        ],
        "reviewer_note": "Rules-only baseline; no reviewer override applied.",
        "token_cost": 0.0,
    }


def run_rules_batch(transaction_ids: list[int], output_path: Path) -> None:
    """Write one label-free rules investigation record per transaction as JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for transaction_id in transaction_ids:
            output.write(json.dumps(investigate_with_rules(transaction_id)) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse local batch-runner arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/transactions.parquet"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("results.jsonl"))
    return parser.parse_args()


def main() -> None:
    """Run the label-free rules baseline over a held-out case sample."""
    args = parse_args()
    run_rules_batch(select_held_out_ids(args.data, args.limit), args.output)
    print(f"Wrote rules-only results to {args.output}")


if __name__ == "__main__":
    main()