"""Style similarity via sentence-transformers with token-overlap fallback."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

_model = None
_USE_TRANSFORMERS = True


def _get_model():
    global _model, _USE_TRANSFORMERS
    if not _USE_TRANSFORMERS:
        return None
    if _model is not None:
        return _model
    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        return _model
    except Exception:
        _USE_TRANSFORMERS = False
        return None


def _overlap(draft: str, samples: Sequence[str]) -> float:
    dt = set(re.findall(r"[a-zA-Z']+", draft.lower()))
    if not dt or not samples:
        return 0.0
    scores = []
    for s in samples:
        st = set(re.findall(r"[a-zA-Z']+", s.lower()))
        if not st:
            continue
        scores.append(len(dt & st) / len(dt | st))
    return float(np.max(scores)) if scores else 0.0


def score_style_similarity(draft: str, sample_phrases: Sequence[str]) -> float:
    phrases = [p for p in sample_phrases if p and p.strip()]
    if not draft.strip() or not phrases:
        return 0.0
    model = _get_model()
    if model is None:
        return _overlap(draft, phrases)
    try:
        embs = model.encode([draft, *phrases], normalize_embeddings=True)
        sims = embs[1:] @ embs[0]
        return float(np.clip(np.max(sims), 0.0, 1.0))
    except Exception:
        return _overlap(draft, phrases)
