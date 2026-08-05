"""Turn orchestration: 3-agent crew + ML gate + conditional reviewer + max 1 rewrite."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from crewai import Crew, Process

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.schemas import StyleProfile, TurnResult

from .agents.stakeholder_voice import create_stakeholder_voice_agent
from .agents.style_quality_reviewer import create_style_quality_reviewer_agent
from .crews.conversation_crew import run_conversation_turn
from .ml_gate import BEST_EFFORT_FIDELITY, evaluate_draft
from .tasks.conversation_tasks import create_conditional_review_task, create_rewrite_task

SAFE_FALLBACK = (
    "I don't have enough verified info in the knowledge base to answer that cleanly, "
    "and I don't want to guess."
)

def _best_effort_reply(draft: str, rewritten: str, draft_gate, rewrite_gate) -> tuple[str, list[str]]:
    """Prefer the highest-fidelity draft over a generic safe fallback."""
    candidates = [
        (rewritten, rewrite_gate, "rewritten_once"),
        (draft, draft_gate, "original_draft"),
    ]
    best_text, best_gate, label = max(
        candidates,
        key=lambda item: item[1].style_fidelity_score,
    )
    if best_text and best_text.strip():
        return best_text, ["reject", label, "best_effort"]
    return SAFE_FALLBACK, ["reject", label, "safe_fallback"]


def _json(obj: Any) -> str:
    if hasattr(obj, "model_dump"):
        return json.dumps(obj.model_dump(), indent=2)
    if isinstance(obj, dict):
        return json.dumps(obj, indent=2)
    return str(obj)


def _run_conditional_review(
    *,
    draft: str,
    style_profile: Any,
    ml_scores: dict,
    content_plan: Any,
) -> TurnResult:
    try:
        agent = create_style_quality_reviewer_agent()
        task = create_conditional_review_task(agent)
        result = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False).kickoff(
            inputs={
                "style_profile_json": _json(style_profile),
                "ml_scores_json": json.dumps(ml_scores, indent=2),
                "draft_reply": draft,
                "content_plan_json": _json(content_plan),
            }
        )
        if hasattr(result, "pydantic") and result.pydantic is not None:
            return result.pydantic
        if result.tasks_output:
            t = result.tasks_output[-1]
            if hasattr(t, "pydantic") and t.pydantic is not None:
                return t.pydantic
        return TurnResult(
            analysis=str(getattr(result, "raw", result))[:2000],
            customer_reply=draft,
            ml_scores=ml_scores,
            flags=["borderline_llm_review"],
        )
    except Exception as err:
        return TurnResult(
            analysis=f"LLM Review error: {err}",
            customer_reply=draft,
            ml_scores=ml_scores,
            flags=["borderline_llm_review_error"],
        )


def _run_rewrite(
    *,
    stakeholder_name: str,
    stakeholder_style_description: str,
    style_profile: Any,
    prior_draft: str,
    rewrite_fixes: list[str],
    content_plan: Any,
    knowledge_status: Any = None,
    reply_mode: str = "substantive",
) -> str:
    try:
        agent = create_stakeholder_voice_agent()
        task = create_rewrite_task(agent)
        fixes = "\n".join(f"- {f}" for f in rewrite_fixes)
        result = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False).kickoff(
            inputs={
                "stakeholder_name": stakeholder_name,
                "stakeholder_style_description": stakeholder_style_description,
                "style_profile_json": _json(style_profile),
                "prior_draft": prior_draft,
                "rewrite_fixes": fixes,
                "content_plan": _json(content_plan),
                "knowledge_status_json": _json(knowledge_status),
                "reply_mode": reply_mode,
            }
        )
        return str(getattr(result, "raw", result)).strip() or prior_draft
    except Exception:
        return prior_draft


def run_turn(
    *,
    stakeholder_name: str,
    stakeholder_style_description: str,
    style_profile: Any,
    conversation_history: str,
    customer_message: str,
    business_context: str = "",
    session_memory_mgr: Any = None,
) -> TurnResult:
    """Full efficient turn: pre-ML → 3-agent crew → ML gate → conditional review/rewrite."""
    t0 = time.perf_counter()
    turn_out = run_conversation_turn(
        stakeholder_name=stakeholder_name,
        stakeholder_style_description=stakeholder_style_description,
        style_profile=style_profile,
        conversation_history=conversation_history,
        customer_message=customer_message,
        business_context=business_context,
        session_memory_mgr=session_memory_mgr,
    )
    draft = turn_out["draft"]
    content_plan = turn_out["content_plan"]
    ml_signals = turn_out["ml_signals"]
    context_analysis = turn_out["context_analysis"]
    rag_matches = turn_out.get("rag_matches", [])
    session_memories = turn_out.get("session_memories", [])
    knowledge_status = turn_out.get("knowledge_status")

    gate = evaluate_draft(draft, style_profile, reply_mode=ml_signals.reply_mode)
    ml_scores = {
        "style_similarity": gate.style_similarity,
        "ai_tell_confidence": gate.ai_tell_confidence,
        "style_fidelity_score": gate.style_fidelity_score,
        "intent_confidence": ml_signals.intent_confidence,
        "emotion_confidence": ml_signals.emotion_confidence,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }

    analysis_parts = [
        f"ML signals: intent={ml_signals.intent}, emotion={ml_signals.emotion}, escalation={ml_signals.escalation}",
        f"Reply mode: {ml_signals.reply_mode}",
        f"Gate status: {gate.status}",
    ]
    if context_analysis and hasattr(context_analysis, "ml_interpretation"):
        analysis_parts.append(context_analysis.ml_interpretation)

    if gate.status == "approved":
        return TurnResult(
            analysis="\n".join(analysis_parts),
            customer_reply=draft,
            ml_scores=ml_scores,
            style_fidelity_score=gate.style_fidelity_score,
            memory_update={"last_intent": ml_signals.intent, "last_emotion": ml_signals.emotion},
            flags=["approved", "ml_gate_pass"],
            rag_attachments=rag_matches,
            session_memories=session_memories,
            knowledge_status=knowledge_status,
        )

    if gate.status == "borderline":
        review = _run_conditional_review(
            draft=draft,
            style_profile=style_profile,
            ml_scores=ml_scores,
            content_plan=content_plan,
        )
        review.analysis = "\n".join(analysis_parts) + "\n" + (review.analysis or "")
        review.ml_scores = {**ml_scores, **(review.ml_scores or {})}
        review.flags = list(dict.fromkeys([*(review.flags or []), "borderline", "llm_review"]))
        if not review.customer_reply:
            review.customer_reply = draft
        if review.needs_rewrite:
            rewritten = _run_rewrite(
                stakeholder_name=stakeholder_name,
                stakeholder_style_description=stakeholder_style_description,
                style_profile=style_profile,
                prior_draft=review.customer_reply,
                rewrite_fixes=review.rewrite_fixes or gate.rewrite_fixes,
                content_plan=content_plan,
                knowledge_status=knowledge_status,
                reply_mode=ml_signals.reply_mode,
            )
            recheck = evaluate_draft(rewritten, style_profile, reply_mode=ml_signals.reply_mode)
            if recheck.status in ("approved", "borderline"):
                review.customer_reply = rewritten
                review.flags.append("rewritten_once")
            else:
                review.customer_reply, extra_flags = _best_effort_reply(
                    review.customer_reply or draft, rewritten, gate, recheck
                )
                review.flags.extend(extra_flags)
            review.needs_rewrite = False
        review.rag_attachments = rag_matches
        review.session_memories = session_memories
        review.knowledge_status = knowledge_status
        return review

    # reject — max 1 rewrite
    rewritten = _run_rewrite(
        stakeholder_name=stakeholder_name,
        stakeholder_style_description=stakeholder_style_description,
        style_profile=style_profile,
        prior_draft=draft,
        rewrite_fixes=gate.rewrite_fixes,
        content_plan=content_plan,
        knowledge_status=knowledge_status,
        reply_mode=ml_signals.reply_mode,
    )
    recheck = evaluate_draft(rewritten, style_profile, reply_mode=ml_signals.reply_mode)
    if recheck.status in ("approved", "borderline"):
        reply = rewritten
        flags = ["reject", "rewritten_once", "recheck_pass"]
    else:
        reply, flags = _best_effort_reply(draft, rewritten, gate, recheck)

    return TurnResult(
        analysis="\n".join(analysis_parts),
        customer_reply=reply,
        ml_scores={
            **ml_scores,
            "style_similarity": recheck.style_similarity,
            "style_fidelity_score": recheck.style_fidelity_score,
        },
        style_fidelity_score=recheck.style_fidelity_score,
        memory_update={"last_intent": ml_signals.intent, "last_emotion": ml_signals.emotion},
        flags=flags,
        rag_attachments=rag_matches,
        session_memories=session_memories,
        knowledge_status=knowledge_status,
    )


# Backward-compatible alias
run_turn_with_review_gate = run_turn
