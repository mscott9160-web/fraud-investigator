"""CrewAI task definitions for the sequential investigation flow."""

from crewai import Agent, Task

from fraud_investigator.crew.schemas import InvestigationDecision, ReviewDecision


def investigation_task(agent: Agent) -> Task:
    """Require the investigator to gather all tool evidence before recommending an outcome."""
    return Task(
        description=(
            "Investigate transaction {transaction_id}. "
            "First obtain its UID and TransactionDT from the input. "
            "Call get_account_history, compare_stats, and score_transaction "
            "before deciding CLEAR or ESCALATE. "
            "Use at least two specific numeric values in an at-most-80-word rationale."
        ),
        expected_output="A structured InvestigationDecision backed by all three tool outputs.",
        agent=agent,
        output_pydantic=InvestigationDecision,
    )


def review_task(agent: Agent, investigation: Task) -> Task:
    """Require the reviewer to assess the investigator output as the next sequential task."""
    return Task(
        description=(
            "Review the investigator's decision and raw tool evidence "
            "for transaction {transaction_id}. "
            "Verify each numeric claim against evidence and readability. "
            "Preserve ESCALATE decisions; "
            "you may only change CLEAR to ESCALATE."
        ),
        expected_output="A structured ReviewDecision that follows the fail-safe escalation rule.",
        agent=agent,
        context=[investigation],
        output_pydantic=ReviewDecision,
    )