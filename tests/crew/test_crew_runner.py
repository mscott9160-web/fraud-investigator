import json
from types import SimpleNamespace

from fraud_investigator.crew.runner import investigate_with_crew, run_batch
from fraud_investigator.crew.schemas import InvestigationDecision, ReviewDecision


class FakeCrew:
    def __init__(self, review_decision: str) -> None:
        self.inputs: dict[str, object] = {}
        self.review_decision = review_decision

    def kickoff(self, inputs: dict[str, object]) -> SimpleNamespace:
        self.inputs = inputs
        investigation = InvestigationDecision(
            decision="CLEAR",
            confidence="medium",
            rationale="Score 0.120 is below threshold 0.440 with 4 prior transactions.",
            evidence=["score=0.120", "threshold=0.440"],
        )
        review = ReviewDecision(
            investigator_decision="CLEAR",
            final_decision=self.review_decision,
            approved=self.review_decision == "CLEAR",
            note="Checked.",
        )
        return SimpleNamespace(
            tasks_output=[
                SimpleNamespace(pydantic=investigation),
                SimpleNamespace(pydantic=review),
            ],
            token_usage=SimpleNamespace(
                prompt_tokens=1000, completion_tokens=200, total_tokens=1200
            ),
        )


def evidence(_: int, __: dict[str, object]) -> dict[str, object]:
    return {"history": None, "stats": {}, "score": {"score": 0.12, "threshold": 0.44}}


def test_crew_record_reports_reviewer_flip_tokens_and_no_label() -> None:
    crew = FakeCrew(review_decision="ESCALATE")
    record = investigate_with_crew(
        42,
        crew_factory=lambda _: crew,
        llm=object(),
        context_fn=lambda _: {"uid": "1|2|gmail.com", "as_of_dt": 999},
        evidence_fn=evidence,
        policy="policy text",
    )

    assert record["decision"] == "ESCALATE"
    assert record["investigator_decision"] == "CLEAR"
    assert record["reviewer_flipped"] is True
    assert record["total_tokens"] == 1200
    assert crew.inputs["uid"] == "1|2|gmail.com"
    assert crew.inputs["as_of_dt"] == 999
    assert "isFraud" not in json.dumps(record) + json.dumps(crew.inputs)


def test_run_batch_logs_errors_without_stopping(tmp_path) -> None:
    output = tmp_path / "out.jsonl"

    def investigate(tid: int) -> dict[str, object]:
        if tid == 2:
            raise RuntimeError("boom")
        return {"transaction_id": tid, "decision": "CLEAR"}

    run_batch([1, 2, 3], output, investigate)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [record["transaction_id"] for record in records] == [1, 2, 3]
    assert "error" in records[1]


def test_main_builds_a_fresh_llm_per_case(tmp_path, monkeypatch) -> None:
    from fraud_investigator.crew import runner

    built: list[object] = []
    seen: list[object] = []
    monkeypatch.setattr(runner, "load_settings", lambda: object())
    monkeypatch.setattr(runner, "build_llm", lambda _: built.append(object()) or built[-1])
    monkeypatch.setattr(
        runner,
        "investigate_with_crew",
        lambda tid, llm, settings: seen.append(llm) or {"transaction_id": tid, "decision": "CLEAR"},
    )
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--mode", "crew", "--ids", "1", "2", "--output", str(tmp_path / "c.jsonl")],
    )

    runner.main()

    assert len(seen) == 2
    assert seen[0] is not seen[1]
