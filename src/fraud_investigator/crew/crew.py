"""Sequential CrewAI investigation and review orchestration."""

from crewai import Crew, Process
from crewai.llms.base_llm import BaseLLM

from fraud_investigator.crew.agents import investigator_agent, reviewer_agent
from fraud_investigator.crew.tasks import investigation_task, review_task


def create_investigation_crew(model: str | BaseLLM) -> Crew:
    """Build the sequential investigator then reviewer crew without executing it."""
    investigator = investigator_agent(model)
    reviewer = reviewer_agent(model)
    investigation = investigation_task(investigator)
    review = review_task(reviewer, investigation)
    return Crew(
        agents=[investigator, reviewer],
        tasks=[investigation, review],
        process=Process.sequential,
        memory=False,
        tracing=False,
    )
