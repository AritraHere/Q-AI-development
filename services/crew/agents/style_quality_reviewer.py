from crewai import Agent

from ..llm import get_quality_llm


def create_style_quality_reviewer_agent() -> Agent:
    return Agent(
        role="Style Quality Reviewer",
        goal=(
            "Holistically review a borderline draft when ML gate is uncertain. "
            "Emit TurnResult with approval or specific rewrite fixes."
        ),
        backstory=(
            "You are called only when ML scores are borderline. Pre-computed ML scores "
            "are provided — do not re-run classifiers. Apply holistic judgment on style, "
            "content coverage, and safety."
        ),
        llm=get_quality_llm(temperature=0.2),
        verbose=False,
        allow_delegation=False,
    )
