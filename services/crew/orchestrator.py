"""Pre-compute ML signals before CrewAI kickoff (no tool-call latency)."""

from __future__ import annotations

import sys
import re
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.schemas import KnowledgeStatus, MLSignals

from .ml.emotion_classifier import predict_emotion
from .ml.escalation_classifier import predict_escalation
from .ml.intent_classifier import predict_intent
from .ml.signal_postprocess import postprocess_ml_signals
from .ml.urgency_classifier import predict_urgency


from .memory_test import SessionMemoryManager
from .rag_test import query_knowledge_base

GROUNDED_DISTANCE_THRESHOLD = 0.45
PARTIAL_DISTANCE_THRESHOLD = 0.80
_KNOWLEDGE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "do",
    "does",
    "in",
    "included",
    "is",
    "of",
    "plan",
    "the",
    "to",
    "what",
    "with",
    "you",
    "your",
}


def compute_ml_signals(message: str, conversation_history: str) -> MLSignals:
    """Run all turn-level ML classifiers in Python (~30ms)."""
    window = conversation_history.strip()
    if window and window != "(no prior turns)":
        conv = f"{window}\nCustomer: {message}"
    else:
        conv = f"Customer: {message}"

    intent, ic = predict_intent(message)
    urgency, uc = predict_urgency(message)
    emotion, ec = predict_emotion(message)
    escalation, esc = predict_escalation(conv)

    raw = MLSignals(
        intent=intent,
        intent_confidence=ic,
        urgency=urgency,
        urgency_confidence=uc,
        emotion=emotion,
        emotion_confidence=ec,
        escalation=escalation,
        escalation_confidence=esc,
    )
    return postprocess_ml_signals(raw, message)


def _best_rag_distance(rag_matches: list[dict]) -> float | None:
    distances = []
    for match in rag_matches:
        try:
            distances.append(float(match["distance"]))
        except (KeyError, TypeError, ValueError):
            continue
    return min(distances) if distances else None


def _rag_token_overlap(message: str, rag_matches: list[dict]) -> float:
    query_tokens = {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", message.lower())
        if len(token) > 2 and token not in _KNOWLEDGE_STOPWORDS
    }
    if not query_tokens:
        return 0.0

    rag_text = " ".join(str(match.get("text", "")) for match in rag_matches).lower()
    rag_tokens = set(re.findall(r"[a-zA-Z0-9]+", rag_text))
    return len(query_tokens & rag_tokens) / len(query_tokens)


def evaluate_knowledge_status(
    *,
    message: str = "",
    ml_signals: MLSignals,
    business_context: str = "",
    session_memories: list[str] | None = None,
    rag_matches: list[dict] | None = None,
) -> KnowledgeStatus:
    """Classify how well internal context supports the answer."""
    memories = session_memories or []
    matches = rag_matches or []
    source_count = len(matches) + (1 if business_context.strip() else 0) + len(memories)

    if ml_signals.reply_mode == "small_talk":
        return KnowledgeStatus(
            answer_mode="grounded_answer",
            confidence=1.0,
            reason="Small-talk turn does not require knowledge-base grounding.",
            source_count=source_count,
        )

    if business_context.strip():
        return KnowledgeStatus(
            answer_mode="grounded_answer",
            confidence=1.0,
            reason="Business context was supplied for this turn.",
            source_count=source_count,
        )

    best_distance = _best_rag_distance(matches)
    overlap = _rag_token_overlap(message, matches) if message else 0.0
    if overlap >= 0.50:
        return KnowledgeStatus(
            answer_mode="grounded_answer",
            confidence=min(1.0, 0.70 + overlap * 0.30),
            reason=f"Retrieved RAG chunks overlap strongly with the question ({overlap:.2f}).",
            source_count=source_count,
        )
    if overlap >= 0.25:
        return KnowledgeStatus(
            answer_mode="partial_answer_with_caveat",
            confidence=min(0.80, 0.45 + overlap),
            reason=f"Retrieved RAG chunks partially overlap with the question ({overlap:.2f}).",
            source_count=source_count,
        )

    if best_distance is not None:
        confidence = max(0.0, min(1.0, 1.0 - best_distance))
        if best_distance <= GROUNDED_DISTANCE_THRESHOLD:
            return KnowledgeStatus(
                answer_mode="grounded_answer",
                confidence=confidence,
                reason=f"Best RAG match distance {best_distance:.2f} is within grounded threshold.",
                source_count=source_count,
            )
        if best_distance <= PARTIAL_DISTANCE_THRESHOLD:
            return KnowledgeStatus(
                answer_mode="partial_answer_with_caveat",
                confidence=confidence,
                reason=f"Best RAG match distance {best_distance:.2f} is only partially relevant.",
                source_count=source_count,
            )

    if memories:
        return KnowledgeStatus(
            answer_mode="partial_answer_with_caveat",
            confidence=0.50,
            reason="Only session memory is available; no strong knowledge-base match was found.",
            source_count=source_count,
        )

    if best_distance is not None:
        return KnowledgeStatus(
            answer_mode="knowledge_gap",
            confidence=0.0,
            reason=f"Best RAG match distance {best_distance:.2f} is below the relevance threshold.",
            source_count=source_count,
        )

    return KnowledgeStatus(
        answer_mode="knowledge_gap",
        confidence=0.0,
        reason="No business context, session memory, or RAG matches are available.",
        source_count=source_count,
    )


def prepare_turn_context(
    message: str,
    conversation_history: str,
    session_memory_mgr: SessionMemoryManager | None = None,
    business_context: str = "",
    top_k_rag: int = 3,
) -> dict:
    """Run pre-ML signals + mem0 session memory search + Docling RAG lookup."""
    ml_signals = compute_ml_signals(message, conversation_history)

    # 1. Fetch relevant mem0 session memories
    session_mems = []
    session_mem_text = ""
    if session_memory_mgr:
        retrieved = session_memory_mgr.search(message, limit=3)
        session_mems = [m["memory"] for m in retrieved if m.get("memory")]
        if session_mems:
            session_mem_text = "\n".join(f"- {m}" for m in session_mems)

    # 2. Conditional RAG Retrieval based on ML Intent
    rag_matches = []
    rag_context_text = ""

    # Intents requiring factual/knowledge base lookup
    FACTUAL_INTENTS = {"pricing", "support", "inquiry", "cancellation", "complaint"}
    if ml_signals.intent in FACTUAL_INTENTS or ml_signals.reply_mode == "substantive":
        try:
            rag_matches = query_knowledge_base(message, top_k=top_k_rag)
            if rag_matches:
                chunks = []
                for idx, match in enumerate(rag_matches, 1):
                    table_indicator = " [TABLE DETECTED]" if match.get("has_table") else ""
                    chunks.append(
                        f"[Doc {idx}: {match['source']} | Pages: {match['pages']}{table_indicator}]\n{match['text']}"
                    )
                rag_context_text = "\n\n".join(chunks)
        except Exception as e:
            print(f"[Orchestrator] RAG query warning: {e}")

    # 3. Build combined business/knowledge context string
    context_blocks = []
    if business_context:
        context_blocks.append(f"Business Context:\n{business_context}")
    if session_mem_text:
        context_blocks.append(f"Retrieved Session Memories:\n{session_mem_text}")
    if rag_context_text:
        context_blocks.append(f"Retrieved RAG Knowledge Base Chunks:\n{rag_context_text}")

    combined_context = "\n\n".join(context_blocks) if context_blocks else "(no prior context or docs retrieved)"
    knowledge_status = evaluate_knowledge_status(
        message=message,
        ml_signals=ml_signals,
        business_context=business_context,
        session_memories=session_mems,
        rag_matches=rag_matches,
    )

    return {
        "ml_signals": ml_signals,
        "session_memories": session_mems,
        "session_memory_text": session_mem_text or "(none)",
        "rag_matches": rag_matches,
        "rag_context_text": rag_context_text or "(none)",
        "combined_context": combined_context,
        "knowledge_status": knowledge_status,
    }
