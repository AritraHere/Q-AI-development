"""Urgency classifier."""

from __future__ import annotations

from typing import Tuple

from .base import _load_or_train_classifier, _predict_with_confidence, force_retrain_classifier


def generate_synthetic_urgency() -> Tuple[list[str], list[str]]:
    samples = [
        ("Just wondering when you might get to this", "low"),
        ("No rush, whenever you have a chance", "low"),
        ("Curious about this for next quarter", "low"),
        ("FYI only, nothing urgent", "low"),
        ("Take your time, I'm exploring options", "low"),
        ("Would love your thoughts sometime", "low"),
        ("Can look at this next week", "low"),
        ("When you free up, ping me", "low"),
        ("Low priority question about docs", "low"),
        ("Not blocking anything on our side", "low"),
        ("Could you get back to me by Friday?", "medium"),
        ("We need this resolved this week", "medium"),
        ("Please prioritize when you can", "medium"),
        ("Our team is waiting on an answer", "medium"),
        ("I'd like a response within a few days", "medium"),
        ("This is becoming a bit time-sensitive", "medium"),
        ("Can we schedule a call soon?", "medium"),
        ("Need clarification before our meeting tomorrow", "medium"),
        ("Hoping for an update by end of day", "medium"),
        ("We're blocked on onboarding until this is clear", "medium"),
        ("URGENT: production is down right now", "high"),
        ("Need this fixed immediately", "high"),
        ("Critical billing error, please help ASAP", "high"),
        ("Our entire team is locked out", "high"),
        ("Emergency: data not syncing for customers", "high"),
        ("This is blocking our launch today", "high"),
        ("Please escalate immediately", "high"),
        ("Cannot wait — need answer in the next hour", "high"),
        ("System outage affecting all users", "high"),
        ("Urgent refund request before charge posts", "high"),
        ("Whenever is fine honestly", "low"),
        ("Somewhat important but not critical", "medium"),
        ("Drop everything and look at this", "high"),
        ("Mild curiosity about a feature", "low"),
        ("Deadline is tomorrow morning", "high"),
    ]
    texts, labels = zip(*samples)
    return list(texts), list(labels)


_vectorizer, _clf = _load_or_train_classifier("urgency", generate_synthetic_urgency)


def predict_urgency(text: str) -> Tuple[str, float]:
    return _predict_with_confidence(text, _vectorizer, _clf)


def retrain() -> None:
    global _vectorizer, _clf
    _vectorizer, _clf = force_retrain_classifier("urgency", generate_synthetic_urgency)
