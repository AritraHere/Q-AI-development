from crewai import Agent

from ..llm import get_fast_llm


def create_customer_context_analyst_agent() -> Agent:
    return Agent(
        role="Customer Context Analyst",
        goal=(
            "Interpret pre-computed ML signals in full conversation context. "
            "Produce intent, emotion trajectory, posture, and must-address items."
        ),
        backstory=(
            "ML labels are already computed — you never re-classify. You explain what "
            "intent, urgency, emotion, and escalation mean in context. You recommend "
            "response posture, never customer-facing wording."
        ),
        llm=get_fast_llm(temperature=0.1),
        verbose=False,
        allow_delegation=False,
    )
