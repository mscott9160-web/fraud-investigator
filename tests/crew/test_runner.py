import json
from pathlib import Path

from fraud_investigator.crew.runner import investigate_with_rules, run_rules_batch


def score(_: int) -> dict[str, object]:
    return {"score": 0.3, "threshold": 0.44}


def stats(_: int) -> dict[str, object]:
    return {
        "insufficient_history": False,
        "history_count": 4,
        "velocity_1h": 3,
        "amount_z_score": 2.5,
        "new_device": False,
        "new_email": False,
        "new_address": False,
    }


def test_rules_investigation_is_label_free_and_includes_required_record_fields() -> None:
    result = investigate_with_rules(123, score_fn=score, stats_fn=stats)

    assert result["decision"] == "ESCALATE"
    assert result["token_cost"] == 0.0
    assert "0.300" in result["rationale"]
    assert "isFraud" not in json.dumps(result)


def test_run_rules_batch_writes_jsonl(tmp_path: Path, monkeypatch) -> None:
    output_path = tmp_path / "results.jsonl"
    monkeypatch.setattr(
        "fraud_investigator.crew.runner.investigate_with_rules",
        lambda transaction_id: {"transaction_id": transaction_id, "token_cost": 0.0},
    )

    run_rules_batch([1, 2], output_path)

    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert records == [
        {"transaction_id": 1, "token_cost": 0.0},
        {"transaction_id": 2, "token_cost": 0.0},
    ]
