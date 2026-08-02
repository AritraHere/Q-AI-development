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
