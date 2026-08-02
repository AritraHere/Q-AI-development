"""Post-process raw ML predictions: reply mode, greeting heuristics + low-confidence gating."""

from __future__ import annotations

import re

from packages.shared.schemas import MLSignals

CONFIDENCE_THRESHOLD = 0.40
ReplyMode = str  # "small_talk" | "substantive"

_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"hi(?:\s+there)?|hey(?:\s+there)?|hello|hiya|yo|sup|howdy|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"what'?s\s+up|whats\s+up|how\s+are\s+you|how\s+you\s+doing"
    r")[\s!?.]*$",
    re.IGNORECASE,
)

_SMALL_TALK_RE = re.compile(
    r"^\s*(?:"
    r"how'?s\s+(?:everything|it|things)(?:\s+going)?|"
    r"how\s+are\s+things(?:\s+going)?|"
    r"how\s+(?:have\s+you\s+been|you\s+been)|"
    r"hope\s+you'?re\s+(?:well|doing\s+well)|"
    r"just\s+(?:checking\s+in|saying\s+hi|wanted\s+to\s+say\s+hi)|"
    r"nice\s+to\s+(?:hear\s+from\s+you|talk\s+to\s+you)"
    r")[\s!?.]*$",
    re.IGNORECASE,
)

_SUPPORT_KEYWORDS = (
    "price",
    "pricing",
    "cost",
    "plan",
    "login",
    "password",
    "cancel",
    "refund",
    "bug",
    "error",
    "broken",
    "issue",
    "problem",
    "help",
    "support",
    "invoice",
    "billing",
    "subscribe",
    "subscription",
)


def detect_reply_mode(message: str) -> ReplyMode:
    """Classify whether the customer message needs a brief chat reply or substantive response."""
    text = message.strip()
    if not text:
        return "substantive"

    lower = text.lower()
    if any(kw in lower for kw in _SUPPORT_KEYWORDS):
        return "substantive"

    if _GREETING_RE.match(text) or _SMALL_TALK_RE.match(text):
        return "small_talk"

    words = re.findall(r"[a-zA-Z']+", lower)
    if len(words) <= 4 and any(w in words for w in ("hi", "hey", "hello", "sup", "yo")):
        return "small_talk"

    if len(words) <= 8 and any(
        phrase in lower
        for phrase in (
            "how's everything",
            "hows everything",
            "how are things",
            "checking in",
            "hope you're",
            "hope your",
        )
    ):
        return "small_talk"

    return "substantive"


def is_casual_greeting(message: str) -> bool:
    """Backward-compatible alias for small-talk detection."""
    return detect_reply_mode(message) == "small_talk"


def postprocess_ml_signals(raw: MLSignals, message: str) -> MLSignals:
    """Apply reply mode, greeting override, and downgrade unreliable low-confidence labels."""
    reply_mode = detect_reply_mode(message)

    if reply_mode == "small_talk":
        return MLSignals(
            intent="greeting",
            intent_confidence=0.95,
            urgency="low",
            urgency_confidence=max(raw.urgency_confidence, 0.8),
            emotion="Neutral",
            emotion_confidence=0.9,
            escalation="stable",
            escalation_confidence=max(raw.escalation_confidence, 0.8),
            ml_reliable=True,
            reply_mode="small_talk",
            signal_notes=(
                "Brief friendly reply — answer the question directly, "
                "no support escalation or next-step closing."
            ),
        )

    notes: list[str] = []
    intent = raw.intent
    intent_conf = raw.intent_confidence
    emotion = raw.emotion
    emotion_conf = raw.emotion_confidence
    reliable = True

    if intent_conf < CONFIDENCE_THRESHOLD:
        reliable = False
        notes.append(
            f"intent '{intent}' confidence {intent_conf:.2f} is low — infer intent from the literal message"
        )
        intent = "general"
        intent_conf = raw.intent_confidence

    if emotion_conf < CONFIDENCE_THRESHOLD:
        reliable = False
        notes.append(
            f"emotion '{raw.emotion}' confidence {emotion_conf:.2f} is low — default to Neutral unless text shows otherwise"
        )
        emotion = "Neutral"
        emotion_conf = raw.emotion_confidence

    return MLSignals(
        intent=intent,
        intent_confidence=intent_conf,
        urgency=raw.urgency,
        urgency_confidence=raw.urgency_confidence,
        emotion=emotion,
        emotion_confidence=emotion_conf,
        escalation=raw.escalation,
        escalation_confidence=raw.escalation_confidence,
        ml_reliable=reliable,
        reply_mode="substantive",
        signal_notes=" ".join(notes),
    )
