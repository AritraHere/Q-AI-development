"""Formality scorer."""

from __future__ import annotations

import os
import pickle
import re
import warnings
from typing import Tuple

import numpy as np
from sklearn.linear_model import LinearRegression

from .base import MODEL_DIR

_CONTRACTIONS = {"i'm", "you're", "we're", "don't", "can't", "won't", "it's", "gonna", "wanna", "gotta"}
_CASUAL = {"hey", "yeah", "cool", "ok", "okay", "btw", "lol", "folks"}
_FORMAL = {"regarding", "therefore", "furthermore", "however", "kindly", "sincerely", "respectfully", "moreover"}


def _features(text: str) -> np.ndarray:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n = max(len(tokens), 1)
    avg_len = sum(len(s.split()) for s in sents) / max(len(sents), 1) if text else 0.0
    return np.array([
        avg_len,
        sum(1 for t in tokens if t in _CONTRACTIONS) / n,
        sum(1 for t in tokens if t in _CASUAL) / n,
        sum(1 for t in tokens if t in _FORMAL) / n,
        sum(len(t) for t in tokens) / n,
        text.count("!") / max(len(text), 1),
    ], dtype=float)


def generate_synthetic_formality() -> Tuple[list[str], list[float]]:
    samples = [
        ("Hey, no worries — we'll sort it out.", 0.15),
        ("Yeah cool, let's do that.", 0.1),
        ("Ok got it, thanks!", 0.2),
        ("Gonna ship this today.", 0.2),
        ("Thanks for flagging — looking into it now.", 0.4),
        ("That makes sense. Let me walk you through it.", 0.5),
        ("Please find attached the requested documentation.", 0.85),
        ("We kindly request your response at your earliest convenience.", 0.9),
        ("Regarding your inquiry, please see the details below.", 0.85),
        ("Furthermore, the policy remains unchanged.", 0.9),
        ("I remain available should you require additional clarification.", 0.95),
        ("Respectfully, we must decline this request.", 0.9),
        ("Hello — happy to clarify the pricing options.", 0.55),
        ("No problem at all.", 0.25),
        ("We apologize for the inconvenience caused.", 0.8),
        ("Could you share a bit more context?", 0.55),
        ("Awesome, glad that worked!", 0.2),
        ("Pursuant to our agreement, payment is due.", 0.95),
        ("Hey folks, quick update from my side.", 0.2),
        ("Let us know if you have any further questions.", 0.7),
        ("I'll get this sorted today.", 0.35),
        ("Please advise on the preferred course of action.", 0.85),
        ("Cool, we're aligned.", 0.15),
        ("I'm on it — expect an update shortly.", 0.4),
        ("Thanks a ton!", 0.15),
        ("Kindly disregard the previous message.", 0.85),
        ("Let's keep this simple.", 0.35),
        ("Moreover, additional fees may apply.", 0.85),
        ("Appreciate you!", 0.2),
        ("I would be pleased to schedule a call.", 0.8),
        ("What's up with the invoice?", 0.25),
        ("Let's hop on a quick call if easier.", 0.35),
        ("Nevertheless, we value your partnership.", 0.85),
        ("We hereby confirm receipt of your application.", 0.95),
        ("Sure thing, ping me anytime.", 0.25),
        ("Got it — I'll dig in and ping you back.", 0.3),
        ("Understood, I'll wait.", 0.45),
        ("Consequently, the service was suspended.", 0.85),
        ("Happy to help with that.", 0.45),
        ("Not ideal. Rolling back now.", 0.35),
    ]
    texts, scores = zip(*samples)
    return list(texts), list(scores)


def _load_or_train() -> LinearRegression:
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "formality_regressor.pkl")
    if os.path.exists(path):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with open(path, "rb") as f:
                    return pickle.load(f)
        except Exception:
            pass
    texts, scores = generate_synthetic_formality()
    X = np.vstack([_features(t) for t in texts])
    model = LinearRegression()
    model.fit(X, np.array(scores, dtype=float))
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return model


_model = _load_or_train()


def predict_formality(text: str) -> float:
    score = float(_model.predict(_features(text).reshape(1, -1))[0])
    return max(0.0, min(1.0, score))


def formality_label(score: float) -> str:
    if score < 0.33:
        return "casual"
    if score <= 0.66:
        return "neutral"
    return "formal"


def retrain() -> None:
    global _model
    path = os.path.join(MODEL_DIR, "formality_regressor.pkl")
    if os.path.exists(path):
        os.remove(path)
    _model = _load_or_train()
