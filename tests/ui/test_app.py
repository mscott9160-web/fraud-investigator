import json

from fraud_investigator.ui import app


def test_queue_and_analyst_log(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(app, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(app, "ANALYST_LOG", tmp_path / "analyst_log.csv")
    (tmp_path / "rules.jsonl").write_text(
        json.dumps({"transaction_id": 7, "decision": "CLEAR", "score": 0.1, "mode": "rules"}),
        encoding="utf-8",
    )
    (tmp_path / "crew.jsonl").write_text(
        json.dumps({"transaction_id": 7, "decision": "ESCALATE", "score": 0.1, "mode": "crew"}),
        encoding="utf-8",
    )

    queue = app.queue_frame()
    assert queue.iloc[0]["decision"] == "ESCALATE"
    assert queue.iloc[0]["status"] == "Pending"
    assert "isFraud" not in queue.columns

    message, queue = app.record_action(7, "override", "looks like rent")
    assert "CLEAR" in message
    assert queue.iloc[0]["status"] == "Overridden"
