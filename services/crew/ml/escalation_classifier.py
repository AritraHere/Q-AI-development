"""Escalation trajectory classifier."""

from __future__ import annotations

from typing import Tuple

from .base import _load_or_train_classifier, _predict_with_confidence, force_retrain_classifier


def generate_synthetic_escalation() -> Tuple[list[str], list[str]]:
    samples = [
        ("Customer: Thanks\nAgent: Happy to help\nCustomer: All good", "stable"),
        ("Customer: Okay\nAgent: More detail\nCustomer: Makes sense", "stable"),
        ("Customer: Checking in\nAgent: Still looking\nCustomer: No problem", "stable"),
        ("Customer: Fine\nAgent: Follow up tomorrow\nCustomer: Sounds good", "stable"),
        ("Customer: Got it\nAgent: Other questions?\nCustomer: Not now", "stable"),
        ("Customer: Hmm\nAgent: Let me clarify\nCustomer: Thanks", "stable"),
        ("Customer: Annoying\nAgent: Sorry\nCustomer: Now I'm angry", "escalating"),
        ("Customer: Still waiting\nAgent: One day\nCustomer: Unacceptable", "escalating"),
        ("Customer: Bug persists\nAgent: Investigating\nCustomer: Cancel us", "escalating"),
        ("Customer: No reply?\nAgent: Apologies\nCustomer: Ridiculous", "escalating"),
        ("Customer: Charged twice\nAgent: Looking\nCustomer: Manager NOW", "escalating"),
        ("Customer: Keeps happening\nAgent: Fixed part\nCustomer: Fix all", "escalating"),
        ("Customer: Furious\nAgent: Refund\nCustomer: Thank you", "de-escalating"),
        ("Customer: Broken\nAgent: Rolled back\nCustomer: Better now", "de-escalating"),
        ("Customer: Disappointed\nAgent: Credit issued\nCustomer: Appreciate it", "de-escalating"),
        ("Customer: Frustrated\nAgent: Priority support\nCustomer: Thanks", "de-escalating"),
        ("Customer: Almost cancelled\nAgent: Root cause found\nCustomer: Continue", "de-escalating"),
        ("Customer: Ignored\nAgent: Owner handling\nCustomer: Another chance", "de-escalating"),
        ("Customer: All set\nAgent: Great\nCustomer: Perfect", "stable"),
        ("Customer: Concern\nAgent: Policy explained\nCustomer: Fair enough", "stable"),
        ("Customer: Worse each day\nAgent: Wait\nCustomer: Done waiting", "escalating"),
        ("Customer: Upset yesterday\nAgent: Fixed overnight\nCustomer: Better today", "de-escalating"),
        ("Customer: Hello\nAgent: Welcome\nCustomer: Same as before", "stable"),
        ("Customer: Threaten leave\nAgent: We hear you\nCustomer: Lawyer letter", "escalating"),
        ("Customer: Blow up\nAgent: Apology plus fix\nCustomer: Calmer now", "de-escalating"),
        ("Customer: Routine question\nAgent: Answered\nCustomer: Cool", "stable"),
        ("Customer: Outage killing us\nAgent: ETA unknown\nCustomer: Unacceptable", "escalating"),
        ("Customer: Angry outage\nAgent: Credit issued\nCustomer: Acceptable", "de-escalating"),
        ("Customer: Status check\nAgent: On track\nCustomer: Thanks", "stable"),
        ("Customer: Second complaint\nAgent: Noted\nCustomer: Third is last", "escalating"),
    ]
    texts, labels = zip(*samples)
    return list(texts), list(labels)


_vectorizer, _clf = _load_or_train_classifier("escalation", generate_synthetic_escalation)


def predict_escalation(conversation: str) -> Tuple[str, float]:
    return _predict_with_confidence(conversation, _vectorizer, _clf)


def retrain() -> None:
    global _vectorizer, _clf
    _vectorizer, _clf = force_retrain_classifier("escalation", generate_synthetic_escalation)
