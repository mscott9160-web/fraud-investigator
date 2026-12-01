import pytest
from pydantic import ValidationError

from fraud_investigator.crew.schemas import InvestigationDecision, ReviewDecision


def test_investigation_decision_accepts_valid_structured_output() -> None:
    result = InvestigationDecision(
        decision="ESCALATE",
        confidence="high",
        rationale="The score is 0.91 and the amount is 3.2 standard deviations above history.",
        evidence=["score=0.91", "amount_z_score=3.2"],
    )

    assert result.decision == "ESCALATE"


def test_investigation_decision_rejects_rationale_over_80_words() -> None:
    with pytest.raises(ValidationError, match="at most 80 words"):
        InvestigationDecision(
            decision="CLEAR",
            confidence="low",
            rationale="word " * 81,
            evidence=["score=0.01"],
        )


def test_reviewer_cannot_clear_an_escalated_case() -> None:
    with pytest.raises(ValidationError, match="may not flip ESCALATE to CLEAR"):
        ReviewDecision(
            investigator_decision="ESCALATE",
            final_decision="CLEAR",
            approved=True,
            note="Unsafe reversal.",
        )


def test_reviewer_can_escalate_a_clear_case() -> None:
    review = ReviewDecision(
        investigator_decision="CLEAR",
        final_decision="ESCALATE",
        approved=False,
        note="The evidence is insufficient to clear the case.",
    )

    assert review.final_decision == "ESCALATE"
