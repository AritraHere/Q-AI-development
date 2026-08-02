"""Emotion classifier."""

from __future__ import annotations

from typing import Tuple

from .base import _load_or_train_classifier, _predict_with_confidence, force_retrain_classifier


def generate_synthetic_emotions() -> Tuple[list[str], list[str]]:
    samples = [
        ("I am so frustrated with this delay", "Frustrated"),
        ("This is unacceptable", "Frustrated"),
        ("I'm furious right now", "Frustrated"),
        ("I've had enough of these bugs", "Frustrated"),
        ("Why does this keep breaking?", "Frustrated"),
        ("I'm getting really annoyed", "Frustrated"),
        ("This wasted my entire afternoon", "Frustrated"),
        ("Why are you always like this?", "Accusatory"),
        ("You never listen to me", "Accusatory"),
        ("You clearly don't care about customers", "Accusatory"),
        ("This is all your fault", "Accusatory"),
        ("You promised and then failed", "Accusatory"),
        ("I guess that makes sense", "Neutral"),
        ("It's fine, don't worry about it", "Neutral"),
        ("Okay, thanks for the info", "Neutral"),
        ("Understood, I'll wait", "Neutral"),
        ("Got it, that clarifies things", "Neutral"),
        ("Sure, that works for me", "Neutral"),
        ("I'm sorry you're upset", "Empathetic"),
        ("I understand how that could hurt", "Empathetic"),
        ("That must have been stressful", "Empathetic"),
        ("I appreciate you sharing that", "Empathetic"),
        ("Please stop blaming me", "Defensive"),
        ("I didn't do anything wrong", "Defensive"),
        ("That's not fair to say", "Defensive"),
        ("You're twisting my words", "Defensive"),
        ("I'm really happy with the product", "Satisfied"),
        ("This is exactly what I needed", "Satisfied"),
        ("Love how smooth this feels", "Satisfied"),
        ("Great experience so far", "Satisfied"),
        ("I'm confused about the next step", "Confused"),
        ("I don't understand what you mean", "Confused"),
        ("Can you explain that again?", "Confused"),
        ("This doesn't make sense to me", "Confused"),
        ("I'm worried this won't work", "Anxious"),
        ("What if we lose our data?", "Anxious"),
        ("I'm nervous about migrating", "Anxious"),
        ("This is making me uneasy", "Anxious"),
        ("Thank you so much!", "Grateful"),
        ("I really appreciate the help", "Grateful"),
        ("You've been wonderful", "Grateful"),
        ("Hi!", "Neutral"),
        ("Hey what's up?", "Neutral"),
        ("Hello there", "Neutral"),
        ("Good morning!", "Neutral"),
    ]
    texts, labels = zip(*samples)
    return list(texts), list(labels)


_vectorizer, _clf = _load_or_train_classifier("emotion", generate_synthetic_emotions)


def predict_emotion(text: str) -> Tuple[str, float]:
    return _predict_with_confidence(text, _vectorizer, _clf)


def retrain() -> None:
    global _vectorizer, _clf
    _vectorizer, _clf = force_retrain_classifier("emotion", generate_synthetic_emotions)
