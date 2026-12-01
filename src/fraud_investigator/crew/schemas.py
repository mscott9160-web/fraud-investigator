"""Structured outputs for investigator and reviewer decisions."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Decision = Literal["CLEAR", "ESCALATE"]
Confidence = Literal["low", "medium", "high"]


class InvestigationDecision(BaseModel):
    """An investigator's human-readable recommendation."""

    decision: Decision
    confidence: Confidence
    rationale: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def rationale_is_at_most_80_words(self) -> "InvestigationDecision":
        """Keep the rationale readable within the project review-time limit."""
        if len(self.rationale.split()) > 80:
            raise ValueError("rationale must contain at most 80 words")
        return self


class ReviewDecision(BaseModel):
    """A reviewer approval or fail-safe escalation of an investigator recommendation."""

    investigator_decision: Decision
    final_decision: Decision
    approved: bool
    note: str = Field(min_length=1)

    @model_validator(mode="after")
    def reviewer_never_clears_an_escalation(self) -> "ReviewDecision":
        """Enforce the reviewer fail-safe policy."""
        if self.investigator_decision == "ESCALATE" and self.final_decision == "CLEAR":
            raise ValueError("reviewer may not flip ESCALATE to CLEAR")
        return self
