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
        json.dumps(
            {
                "transaction_id": 7,
                "decision": "ESCALATE",
                "investigator_decision": "CLEAR",
                "reviewer_flipped": True,
                "reviewer_note": "<b>check</b>",
                "score": 0.1,
                "mode": "crew",
                "token_cost": 0.01,
            }
        ),
        encoding="utf-8",
    )

    queue = app.queue_frame()
    assert queue.iloc[0]["Decision"] == "ESCALATE"
    assert queue.iloc[0]["Decided by"] == "Agents"
    assert queue.iloc[0]["Status"] == "Pending"
    assert "isFraud" not in queue.columns

    message, queue, summary = app.record_action(7, "override", "looks like rent")
    assert "CLEAR" in message
    assert queue.iloc[0]["Status"] == "Overridden"
    assert "1 / 1" in summary and "$0.010" in summary


def test_case_views_escape_and_label() -> None:
    record = {
        "mode": "crew",
        "decision": "ESCALATE",
        "investigator_decision": "CLEAR",
        "reviewer_flipped": True,
        "reviewer_note": "<script>x</script>",
    }
    head = app.header_html(7, record, {"score": 0.2, "threshold": 0.44})
    assert "Investigator" in head and "Reviewer" in head and "below threshold" in head
    note = app.reviewer_html(record)
    assert "Reviewer changed the decision" in note and "<script>" not in note
    stats = app.stats_table({"transaction_id": 7, "new_device": True, "amount_percentile": 0.9})
    assert stats.to_dict("records") == [
        {"Signal": "New device", "Value": "Yes"},
        {"Signal": "Amount percentile for account", "Value": "90%"},
    ]
