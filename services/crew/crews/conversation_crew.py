from __future__ import annotations

import json
from typing import Any

from crewai import Crew, Process

from ..agents.customer_context_analyst import create_customer_context_analyst_agent
from ..agents.response_strategist import create_response_strategist_agent
from ..agents.stakeholder_voice import create_stakeholder_voice_agent
from ..orchestrator import compute_ml_signals
from ..tasks.conversation_tasks import (
    create_context_task,
    create_strategist_task,
    create_voice_task,
)


from ..orchestrator import prepare_turn_context


def _json(obj: Any) -> str:
    if obj is None:
        return "{}"
    if hasattr(obj, "model_dump"):
        return json.dumps(obj.model_dump(), indent=2)
    if isinstance(obj, dict):
        return json.dumps(obj, indent=2)
    return str(obj)


def create_conversation_crew() -> Crew:
    context_agent = create_customer_context_analyst_agent()
    strategist_agent = create_response_strategist_agent()
    voice_agent = create_stakeholder_voice_agent()

    context_task = create_context_task(context_agent)
    strategist_task = create_strategist_task(strategist_agent, context_task)
    voice_task = create_voice_task(voice_agent, strategist_task)

    return Crew(
        agents=[context_agent, strategist_agent, voice_agent],
        tasks=[context_task, strategist_task, voice_task],
        process=Process.sequential,
        verbose=False,  # Clean chat UX; use --debug for raw outputs
    )


def run_conversation_turn(
    *,
    stakeholder_name: str,
    stakeholder_style_description: str,
    style_profile: Any,
    conversation_history: str,
    customer_message: str,
    business_context: str = "",
    session_memory_mgr: Any = None,
):
    """Run 3-agent crew with pre-computed ML signals + RAG + mem0 session memory."""
    history = conversation_history or "(no prior turns)"
    turn_ctx = prepare_turn_context(
        customer_message,
        history,
        session_memory_mgr=session_memory_mgr,
        business_context=business_context,
    )
    ml_signals = turn_ctx["ml_signals"]

    result = create_conversation_crew().kickoff(
        inputs={
            "stakeholder_name": stakeholder_name,
            "stakeholder_style_description": stakeholder_style_description,
            "style_profile_json": _json(style_profile),
            "conversation_history": history,
            "customer_message": customer_message,
            "business_context": turn_ctx["combined_context"],
            "rag_context": turn_ctx["rag_context_text"],
            "session_memory_context": turn_ctx["session_memory_text"],
            "knowledge_status_json": _json(turn_ctx["knowledge_status"]),
            "ml_signals_json": _json(ml_signals),
            "reply_mode": ml_signals.reply_mode,
        }
    )
    # Extract draft from crew result — try tasks_output first, then result.raw
    draft = ""
    if result.tasks_output:
        draft = str(getattr(result.tasks_output[-1], "raw", "")).strip()
    # Fallback: use crew-level final output (shown in "Crew Completion" box)
    if not draft:
        draft = str(getattr(result, "raw", "")).strip()

    context_analysis = None
    content_plan = None
    if result.tasks_output and len(result.tasks_output) >= 1:
        t0 = result.tasks_output[0]
        if hasattr(t0, "pydantic") and t0.pydantic is not None:
            context_analysis = t0.pydantic
    if result.tasks_output and len(result.tasks_output) >= 2:
        t1 = result.tasks_output[1]
        if hasattr(t1, "pydantic") and t1.pydantic is not None:
            content_plan = t1.pydantic

    return {
        "draft": draft,
        "ml_signals": ml_signals,
        "context_analysis": context_analysis,
        "content_plan": content_plan,
        "crew_result": result,
        "rag_matches": turn_ctx["rag_matches"],
        "session_memories": turn_ctx["session_memories"],
        "knowledge_status": turn_ctx["knowledge_status"],
    }
