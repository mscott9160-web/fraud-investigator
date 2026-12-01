"""Batch investigation runner for the rules-only baseline and the agent crew."""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl

from fraud_investigator.baseline.rules import decide
from fraud_investigator.crew.llm import LLMSettings, build_llm, load_settings, token_cost
from fraud_investigator.tools.history import get_account_history
from fraud_investigator.tools.score import score_transaction
from fraud_investigator.tools.stats import compare_stats

DEFAULT_DATA = Path("data/processed/transactions.parquet")
POLICY_PATH = Path("docs/policy.md")
FALLBACK_POLICY = (
    "Score >= threshold: ESCALATE. Insufficient history: ESCALATE. Gray zone (score >= half the "
    "threshold): ESCALATE when 2+ of: |amount z| >= 2, 3+ txns in 1h, new device, new email, new "
    "address. Otherwise CLEAR. A reviewer may never change ESCALATE to CLEAR."
)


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


def case_context(transaction_id: int, parquet_path: Path = DEFAULT_DATA) -> dict[str, object]:
    """Return the label-free identifiers the investigator needs: uid and TransactionDT."""
    row = (
        pl.scan_parquet(parquet_path)
        .filter(pl.col("TransactionID") == transaction_id)
        .select("uid", "TransactionDT")
        .collect()
    )
    if row.is_empty():
        raise ValueError(f"Unknown transaction_id: {transaction_id}")
    uid, as_of_dt = row.row(0)
    return {"uid": uid, "as_of_dt": int(as_of_dt)}


def load_policy(policy_path: Path = POLICY_PATH) -> str:
    """Read the documented decision policy so prompts and docs never drift apart."""
    if policy_path.exists():
        return policy_path.read_text(encoding="utf-8")
    return FALLBACK_POLICY


def investigate_with_rules(
    transaction_id: int,
    score_fn=score_transaction,
    stats_fn=compare_stats,
) -> dict[str, object]:
    """Create a label-free baseline investigation record from existing tool outputs."""
    started = time.perf_counter()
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
        "mode": "rules",
        "decision": baseline["decision"],
        "investigator_decision": baseline["decision"],
        "confidence": None,
        "rationale": rationale,
        "evidence": [
            f"score={score['score']:.3f}",
            f"threshold={score['threshold']:.3f}",
            f"history_count={stats['history_count']}",
            f"velocity_1h={stats['velocity_1h']}",
        ],
        "reviewer_note": "Rules-only baseline; no reviewer override applied.",
        "reviewer_flipped": False,
        "score": score["score"],
        "threshold": score["threshold"],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "token_cost": 0.0,
        "latency_s": round(time.perf_counter() - started, 3),
    }


def gather_evidence(
    transaction_id: int,
    context: dict[str, object],
    history_fn=get_account_history,
    stats_fn=compare_stats,
    score_fn=score_transaction,
) -> dict[str, object]:
    """Run the three tools directly so the reviewer can check claims against ground truth."""
    history = history_fn(context["uid"], context["as_of_dt"]) if context["uid"] else None
    return {
        "history": history,
        "stats": stats_fn(transaction_id),
        "score": score_fn(transaction_id),
    }


def investigate_with_crew(
    transaction_id: int,
    crew_factory: Callable[[object], object] | None = None,
    llm: object | None = None,
    settings: LLMSettings | None = None,
    context_fn=case_context,
    evidence_fn=gather_evidence,
    policy: str | None = None,
) -> dict[str, object]:
    """Run the investigator then reviewer crew for one case and return a results record."""
    if crew_factory is None:
        from fraud_investigator.crew.crew import create_investigation_crew

        crew_factory = create_investigation_crew
    if llm is None:
        settings = settings or load_settings()
        if settings is None:
            raise RuntimeError("Set LLM_MODEL (and LLM_API_KEY) in .env to run the agent crew.")
        llm = build_llm(settings)

    started = time.perf_counter()
    context = context_fn(transaction_id)
    evidence = evidence_fn(transaction_id, context)
    crew = crew_factory(llm)
    output = crew.kickoff(
        inputs={
            "transaction_id": transaction_id,
            "uid": context["uid"] or "UNKNOWN (no account key)",
            "as_of_dt": context["as_of_dt"],
            "policy": policy or load_policy(),
            "evidence": json.dumps(evidence, default=str)[:12_000],
        }
    )
    investigation = output.tasks_output[0].pydantic
    review = output.tasks_output[1].pydantic
    usage = output.token_usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return {
        "transaction_id": transaction_id,
        "mode": "crew",
        "decision": review.final_decision,
        "investigator_decision": investigation.decision,
        "confidence": investigation.confidence,
        "rationale": investigation.rationale,
        "evidence": investigation.evidence,
        "reviewer_note": review.note,
        "reviewer_flipped": review.final_decision != investigation.decision,
        "score": evidence["score"]["score"],
        "threshold": evidence["score"]["threshold"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "token_cost": round(token_cost(settings, prompt_tokens, completion_tokens), 6),
        "latency_s": round(time.perf_counter() - started, 3),
    }


def run_batch(
    transaction_ids: list[int],
    output_path: Path,
    investigate: Callable[[int], dict[str, object]],
) -> None:
    """Write one investigation record per transaction as JSONL, logging failures per case."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for index, transaction_id in enumerate(transaction_ids, start=1):
            try:
                record = investigate(transaction_id)
            except Exception as error:  # one bad case must not stop a 200-case run
                record = {"transaction_id": transaction_id, "error": repr(error)}
            output.write(json.dumps(record, default=str) + "\n")
            output.flush()
            print(f"[{index}/{len(transaction_ids)}] {transaction_id}: {record.get('decision')}")


def run_rules_batch(transaction_ids: list[int], output_path: Path) -> None:
    """Write one label-free rules investigation record per transaction as JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for transaction_id in transaction_ids:
            output.write(json.dumps(investigate_with_rules(transaction_id)) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse local batch-runner arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["rules", "crew"], default="rules")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--ids", type=int, nargs="*", help="Specific TransactionIDs to run")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the rules baseline or the agent crew over a held-out case sample."""
    args = parse_args()
    ids = args.ids or select_held_out_ids(args.data, args.limit)
    output = args.output or Path(f"results/{args.mode}.jsonl")
    if args.mode == "rules":
        run_batch(ids, output, investigate_with_rules)
    else:
        settings = load_settings()
        if settings is None:
            raise SystemExit("Set LLM_MODEL and LLM_API_KEY in .env before running --mode crew.")
        # A fresh LLM per case: CrewAI keeps a running token total on each LLM object,
        # so sharing one across the batch would make every case report cumulative usage.
        run_batch(
            ids,
            output,
            lambda tid: investigate_with_crew(tid, llm=build_llm(settings), settings=settings),
        )
    print(f"Wrote {args.mode} results to {output}")


if __name__ == "__main__":
    main()
