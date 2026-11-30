import json

import polars as pl

from fraud_investigator.model.evaluate import decision_metrics, evaluate, to_markdown


def test_decision_metrics() -> None:
    metrics = decision_metrics(["ESCALATE", "ESCALATE", "CLEAR", "CLEAR"], [1, 0, 1, 0])

    assert metrics["escalation_recall"] == 0.5
    assert metrics["escalation_precision"] == 0.5
    assert metrics["false_escalation_rate"] == 0.5


def test_evaluate_joins_labels_only_offline(tmp_path) -> None:
    data = tmp_path / "t.parquet"
    pl.DataFrame({"TransactionID": [1, 2], "isFraud": [1, 0]}).write_parquet(data)
    results = tmp_path / "crew.jsonl"
    rows = [
        {
            "transaction_id": 1,
            "decision": "ESCALATE",
            "score": 0.9,
            "threshold": 0.5,
            "reviewer_flipped": False,
            "token_cost": 0.001,
            "total_tokens": 900,
            "latency_s": 2.0,
        },
        {
            "transaction_id": 2,
            "decision": "ESCALATE",
            "score": 0.2,
            "threshold": 0.5,
            "reviewer_flipped": True,
            "token_cost": 0.003,
            "total_tokens": 1100,
            "latency_s": 4.0,
        },
    ]
    results.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    table = evaluate({"agent crew": results}, data)

    assert table["model-only"]["false_escalation_rate"] == 0.0
    assert table["agent crew"]["escalation_recall"] == 1.0
    assert table["agent crew"]["reviewer_flip_rate"] == 0.5
    assert table["agent crew"]["cost_per_case_usd"] == 0.002
    assert "agent crew" in to_markdown(table)
