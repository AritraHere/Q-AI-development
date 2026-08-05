from crewai import Agent

from ..llm import get_quality_llm
from ..tools.ml_tools import score_formality


def create_style_interpreter_agent() -> Agent:
    return Agent(
        role="Stakeholder Style Analyst",
        goal=(
            "Convert a natural-language style description into a structured StyleProfile. "
            "Use the formality scoring tool to validate extracted formality level."
        ),
        backstory=(
            "You are a computational linguist. You extract concrete communication patterns "
            "from descriptions — vocabulary, sentence rhythm, formality, emotional expression. "
            "You use ML formality scores to ground your analysis. You never invent traits not "
            "supported by the description."
        ),
        tools=[score_formality],
        llm=get_quality_llm(temperature=0.2),
        verbose=False,
        allow_delegation=False,
    )
