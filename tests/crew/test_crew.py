from crewai import Process
from crewai.llms.base_llm import BaseLLM

from fraud_investigator.crew.crew import create_investigation_crew


class FakeLLM(BaseLLM):
    """Credential-free LLM double used only to validate CrewAI configuration."""

    def call(self, messages: object, **kwargs: object) -> str:
        return ""


def test_create_investigation_crew_is_sequential_and_has_required_tools() -> None:
    crew = create_investigation_crew(FakeLLM(model="test-model"))

    assert crew.process == Process.sequential
    assert len(crew.agents) == 2
    assert len(crew.tasks) == 2
    assert {tool.name for tool in crew.agents[0].tools} == {
        "get_account_history",
        "compare_stats",
        "score_transaction",
    }
    assert crew.tasks[1].context == [crew.tasks[0]]
