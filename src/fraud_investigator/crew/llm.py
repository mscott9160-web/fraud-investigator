"""LLM configuration loaded from the local, git-ignored .env file."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class LLMSettings:
    """Model name, credentials, and optional per-million-token prices for cost logging."""

    model: str
    api_key: str | None
    input_cost_per_mtok: float
    output_cost_per_mtok: float


def load_settings() -> LLMSettings | None:
    """Return LLM settings from the environment, or None when no model is configured."""
    load_dotenv()
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        return None
    return LLMSettings(
        model=model,
        api_key=os.getenv("LLM_API_KEY", "").strip() or None,
        input_cost_per_mtok=float(os.getenv("LLM_INPUT_COST_PER_MTOK", "0") or 0),
        output_cost_per_mtok=float(os.getenv("LLM_OUTPUT_COST_PER_MTOK", "0") or 0),
    )


def build_llm(settings: LLMSettings):
    """Create the CrewAI LLM. Imported lazily so tools and the UI work without a key."""
    from crewai import LLM

    return LLM(model=settings.model, api_key=settings.api_key, temperature=0)


def token_cost(settings: LLMSettings | None, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from token counts and the configured prices."""
    if settings is None:
        return 0.0
    return (
        prompt_tokens * settings.input_cost_per_mtok
        + completion_tokens * settings.output_cost_per_mtok
    ) / 1_000_000
