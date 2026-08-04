"""Pre-compute ML signals before CrewAI kickoff (no tool-call latency)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.schemas import MLSignals

from .ml.emotion_classifier import predict_emotion
from .ml.escalation_classifier import predict_escalation
from .ml.intent_classifier import predict_intent
from .ml.signal_postprocess import postprocess_ml_signals
from .ml.urgency_classifier import predict_urgency


from .memory_test import SessionMemoryManager
from .rag_test import query_knowledge_base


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

    return {
        "ml_signals": ml_signals,
        "session_memories": session_mems,
        "session_memory_text": session_mem_text or "(none)",
        "rag_matches": rag_matches,
        "rag_context_text": rag_context_text or "(none)",
        "combined_context": combined_context,
    }
