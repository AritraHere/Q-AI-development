"""ML unit tests + gate threshold tests (no Groq API required)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from services.crew.ml.ai_tell_detector import predict_ai_tell
from services.crew.ml.emotion_classifier import predict_emotion
from services.crew.ml.escalation_classifier import predict_escalation
from services.crew.ml.formality_scorer import formality_label, predict_formality
from services.crew.ml.intent_classifier import predict_intent
from services.crew.ml.style_similarity import score_style_similarity
from services.crew.ml.urgency_classifier import predict_urgency
from services.crew.ml.signal_postprocess import detect_reply_mode
from services.crew.ml_gate import BORDERLINE_THRESHOLD, STYLE_SIM_THRESHOLD, evaluate_draft
from services.crew.orchestrator import compute_ml_signals, evaluate_knowledge_status
from services.crew.review_loop import SAFE_FALLBACK
from services.crew.tasks.conversation_tasks import VOICE
from packages.shared.schemas import MLSignals, StyleProfile


def _substantive_signals() -> MLSignals:
    return MLSignals(
        intent="inquiry",
        intent_confidence=0.9,
        urgency="low",
        urgency_confidence=0.9,
        emotion="Neutral",
        emotion_confidence=0.9,
        escalation="stable",
        escalation_confidence=0.9,
        reply_mode="substantive",
    )


def test_intent_classifier():
    label, conf = predict_intent("How much does the pro plan cost?")
    assert label == "pricing"
    assert 0.0 <= conf <= 1.0


def test_urgency_classifier():
    label, conf = predict_urgency("URGENT: production is down right now")
    assert label == "high"
    assert conf > 0.0


def test_emotion_classifier():
    label, conf = predict_emotion("I am so frustrated with this delay")
    assert label == "Frustrated"
    assert conf > 0.0


def test_escalation_classifier():
    conv = "Customer: Annoying\nAgent: Sorry\nCustomer: Now I'm angry"
    label, conf = predict_escalation(conv)
    assert label == "escalating"
    assert conf > 0.0


def test_formality_scorer():
    casual = predict_formality("Hey, no worries!")
    formal = predict_formality("We kindly request your response at your earliest convenience.")
    assert casual < formal
    assert formality_label(casual) == "casual"
    assert formality_label(formal) == "formal"


def test_style_similarity():
    samples = ["Hey — got it.", "No worries.", "Here's the next step."]
    high = score_style_similarity("Hey — got it, I'll dig in.", samples)
    low = score_style_similarity("We kindly request your response.", samples)
    assert high >= low


def test_ai_tell_detector():
    ai_label, _ = predict_ai_tell("I'd be happy to help you with that!")
    human_label, _ = predict_ai_tell("Hey — got it. I'll dig in.")
    assert ai_label == "ai_generated"
    assert human_label == "human_like"


def test_compute_ml_signals():
    signals = compute_ml_signals("How much does the pro plan cost?", "(no prior turns)")
    assert signals.intent != "greeting"
    assert signals.reply_mode == "substantive"
    assert signals.emotion
    assert 0.0 <= signals.intent_confidence <= 1.0


def test_ml_gate_approved():
    profile = StyleProfile(
        stakeholder_name="Raj",
        formality="casual",
        formality_score=0.3,
        sample_phrases=["Hey, got it.", "No worries.", "Here is the next step."],
    )
    gate = evaluate_draft("Hey, got it.", profile)
    assert gate.status == "approved"
    assert gate.style_similarity >= STYLE_SIM_THRESHOLD
    assert gate.ai_tell_label == "human_like"


def test_ml_gate_reject():
    profile = StyleProfile(
        stakeholder_name="Raj",
        formality="casual",
        formality_score=0.3,
        sample_phrases=["Hey — got it.", "No worries."],
    )
    gate = evaluate_draft(
        "We kindly request your response at your earliest convenience regarding this matter.",
        profile,
    )
    assert gate.status in ("reject", "borderline")
    assert gate.style_similarity < STYLE_SIM_THRESHOLD or gate.ai_tell_label == "ai_generated"


def test_greeting_signals():
    signals = compute_ml_signals("hi what's up?", "(no prior turns)")
    assert signals.intent == "greeting"
    assert signals.emotion == "Neutral"
    assert signals.ml_reliable is True
    assert signals.reply_mode == "small_talk"


def test_low_confidence_general():
    signals = compute_ml_signals("hi what's up?", "(no prior turns)")
    assert signals.intent != "pricing"


def test_detect_reply_mode_small_talk():
    assert detect_reply_mode("how's everything going?") == "small_talk"
    assert detect_reply_mode("how are things going?") == "small_talk"
    assert detect_reply_mode("hope you're well") == "small_talk"


def test_detect_reply_mode_substantive():
    assert detect_reply_mode("I can't log in") == "substantive"
    assert detect_reply_mode("How much does the pro plan cost?") == "substantive"


def test_ml_gate_small_talk_fixes():
    profile = StyleProfile(
        stakeholder_name="Alex",
        formality="casual",
        formality_score=0.35,
        sample_phrases=[
            "Hey — all good here, thanks for checking in.",
            "Doing well, thanks! What's going on on your end?",
        ],
    )
    gate = evaluate_draft(
        "We kindly request your response at your earliest convenience.",
        profile,
        reply_mode="small_talk",
    )
    assert "Shorten to 1-2 sentences" in gate.rewrite_fixes
    assert "Match StyleProfile sample_phrases more closely" not in gate.rewrite_fixes


def test_knowledge_status_business_context_grounded():
    status = evaluate_knowledge_status(
        ml_signals=_substantive_signals(),
        business_context="Enterprise includes SSO.",
    )
    assert status.answer_mode == "grounded_answer"
    assert status.confidence == 1.0


def test_knowledge_status_strong_rag_grounded():
    status = evaluate_knowledge_status(
        ml_signals=_substantive_signals(),
        rag_matches=[{"distance": 0.30}],
    )
    assert status.answer_mode == "grounded_answer"


def test_knowledge_status_weak_rag_partial():
    status = evaluate_knowledge_status(
        ml_signals=_substantive_signals(),
        rag_matches=[{"distance": 0.60}],
    )
    assert status.answer_mode == "partial_answer_with_caveat"


def test_knowledge_status_no_context_gap():
    status = evaluate_knowledge_status(ml_signals=_substantive_signals())
    assert status.answer_mode == "knowledge_gap"


def test_knowledge_status_irrelevant_rag_gap():
    status = evaluate_knowledge_status(
        ml_signals=_substantive_signals(),
        rag_matches=[{"distance": 0.95}],
    )
    assert status.answer_mode == "knowledge_gap"


def test_knowledge_status_high_distance_but_text_overlap_grounded():
    status = evaluate_knowledge_status(
        message="What is included in the Enterprise plan?",
        ml_signals=_substantive_signals(),
        rag_matches=[
            {
                "distance": 1.06,
                "text": "Enterprise Plan includes unlimited seats, dedicated voice models, 99.9% uptime SLA, and a dedicated account manager.",
            }
        ],
    )
    assert status.answer_mode == "grounded_answer"


def test_knowledge_status_out_of_box_query_with_plan_rag_gap():
    status = evaluate_knowledge_status(
        message="Do you support WhatsApp abandoned cart automation?",
        ml_signals=_substantive_signals(),
        rag_matches=[
            {
                "distance": 1.06,
                "text": "Enterprise Plan includes unlimited seats and a dedicated account manager. Pro includes custom RAG knowledge base integration.",
            }
        ],
    )
    assert status.answer_mode == "knowledge_gap"


def test_voice_prompt_blocks_generic_knowledge_gap_filler():
    assert "knowledge_status.answer_mode=knowledge_gap" in VOICE
    assert "I don't have that in the knowledge base yet" in VOICE
    assert "Do NOT say" in VOICE
    assert "get back to you" in VOICE


def test_rewrite_prompt_preserves_knowledge_gap_policy():
    from services.crew.tasks.conversation_tasks import REWRITE

    assert "Knowledge status: {knowledge_status_json}" in REWRITE
    assert "do not claim support" in REWRITE
    assert "I don't have that in the knowledge base yet" in REWRITE


def test_safe_fallback_is_knowledge_gap_not_generic_followup():
    assert "knowledge base" in SAFE_FALLBACK
    assert "get back to you" not in SAFE_FALLBACK


def run_all() -> None:
    tests = [
        test_intent_classifier,
        test_urgency_classifier,
        test_emotion_classifier,
        test_escalation_classifier,
        test_formality_scorer,
        test_style_similarity,
        test_ai_tell_detector,
        test_compute_ml_signals,
        test_greeting_signals,
        test_low_confidence_general,
        test_detect_reply_mode_small_talk,
        test_detect_reply_mode_substantive,
        test_ml_gate_small_talk_fixes,
        test_knowledge_status_business_context_grounded,
        test_knowledge_status_strong_rag_grounded,
        test_knowledge_status_weak_rag_partial,
        test_knowledge_status_no_context_gap,
        test_knowledge_status_irrelevant_rag_gap,
        test_knowledge_status_high_distance_but_text_overlap_grounded,
        test_knowledge_status_out_of_box_query_with_plan_rag_gap,
        test_voice_prompt_blocks_generic_knowledge_gap_filler,
        test_rewrite_prompt_preserves_knowledge_gap_policy,
        test_safe_fallback_is_knowledge_gap_not_generic_followup,
        test_ml_gate_approved,
        test_ml_gate_reject,
    ]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    run_all()
