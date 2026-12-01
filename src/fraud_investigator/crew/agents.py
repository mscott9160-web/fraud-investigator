"""CrewAI agent definitions for fraud investigation."""

from crewai import Agent
from crewai.llms.base_llm import BaseLLM

from fraud_investigator.crew.tools import (
    account_history_tool,
    comparison_stats_tool,
    transaction_score_tool,
)


def investigator_agent(model: str | BaseLLM) -> Agent:
    """Create the investigator that gathers tool evidence before deciding."""
    return Agent(
        role="Fraud Investigator",
        goal="Investigate one flagged transaction using all assigned tools before deciding.",
        backstory=(
            "You produce concise, evidence-based recommendations for human fraud analysts. "
            "You must call account history, comparison statistics, and transaction scoring tools."
        ),
        tools=[account_history_tool, comparison_stats_tool, transaction_score_tool],
        llm=model,
        allow_delegation=False,
    )


def reviewer_agent(model: str | BaseLLM) -> Agent:
    """Create the fail-safe reviewer of investigation evidence and decisions."""
    return Agent(
        role="Fraud Decision Reviewer",
        goal=(
            "Verify that every claim is evidence-backed and apply the fail-safe escalation policy."
        ),
        backstory=(
            "You check the investigator output against raw tool evidence. "
            "You may retain a decision "
            "or escalate a CLEAR case, but you must never clear an ESCALATE case."
        ),
        llm=model,
        allow_delegation=False,
    )
