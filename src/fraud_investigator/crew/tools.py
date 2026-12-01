"""CrewAI adapters for the independently testable investigation tools."""

import json

from crewai.tools import tool

from fraud_investigator.tools.history import get_account_history
from fraud_investigator.tools.score import score_transaction
from fraud_investigator.tools.stats import compare_stats


@tool("get_account_history")
def account_history_tool(uid: str, as_of_dt: int, limit: int = 50) -> str:
    """Return only transactions that occurred before as_of_dt for the specified account."""
    return json.dumps(get_account_history(uid, as_of_dt, limit))


@tool("compare_stats")
def comparison_stats_tool(transaction_id: int) -> str:
    """Return label-free account and population comparison statistics for one transaction."""
    return json.dumps(compare_stats(transaction_id))


@tool("score_transaction")
def transaction_score_tool(transaction_id: int) -> str:
    """Return model score, escalation threshold, and top drivers for one transaction."""
    return json.dumps(score_transaction(transaction_id))
