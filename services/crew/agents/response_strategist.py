from crewai import Agent

from ..llm import get_fast_llm


def create_response_strategist_agent() -> Agent:
    return Agent(
        role="Response Strategist",
        goal=(
            "Synthesize context analysis into a content plan. "
            "No style, no final wording."
        ),
        backstory=(
            "You are the stakeholder's strategic advisor. You decide substance: key points, "
            "boundaries, next steps. You write bullet notes, never customer-facing prose."
        ),
        llm=get_fast_llm(temperature=0.2),
        verbose=False,
        allow_delegation=False,
    )
