"""CrewAI task definitions for the sequential investigation flow."""

from crewai import Agent, Task

from fraud_investigator.crew.schemas import InvestigationDecision, ReviewDecision


def investigation_task(agent: Agent) -> Task:
    """Require the investigator to gather all tool evidence before recommending an outcome."""
    return Task(
        description=(
            "Investigate transaction {transaction_id}. "
            "Its account uid is {uid} and its TransactionDT is {as_of_dt}. "
            "Call get_account_history (with that uid and as_of_dt), compare_stats, and "
            "score_transaction before deciding CLEAR or ESCALATE.\n\n"
            "Decision policy:\n{policy}\n\n"
            "Use at least two specific numeric values copied exactly from tool output in an "
            "at-most-80-word rationale. List those values in evidence as name=value strings."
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
            "for transaction {transaction_id}.\n\n"
            "Raw tool output (the source of truth):\n{evidence}\n\n"
            "Decision policy:\n{policy}\n\n"
            "Verify that every number in the rationale appears in the raw tool output, that the "
            "decision follows the policy, and that an analyst can read it in under 30 seconds. "
            "Preserve ESCALATE decisions; you may only change CLEAR to ESCALATE. "
            "Explain any change or problem in the note."
        ),
        expected_output="A structured ReviewDecision that follows the fail-safe escalation rule.",
        agent=agent,
        context=[investigation],
        output_pydantic=ReviewDecision,
    )
