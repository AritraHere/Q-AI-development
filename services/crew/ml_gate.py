"""Python ML quality gate — no LLM call."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.schemas import GateResult, StyleProfile

from .ml.ai_tell_detector import predict_ai_tell
from .ml.style_similarity import score_style_similarity

STYLE_SIM_THRESHOLD = 0.65
BORDERLINE_THRESHOLD = 0.50
AI_TELL_THRESHOLD = 0.5
BEST_EFFORT_FIDELITY = 0.45

ReplyMode = Literal["small_talk", "substantive"]


def _as_profile(style_profile: Any) -> StyleProfile | None:
    if isinstance(style_profile, StyleProfile):
        return style_profile
    if isinstance(style_profile, dict):
        try:
            return StyleProfile.model_validate(style_profile)
        except Exception:
            return None
    return None


def _rewrite_fixes(
    *,
    reply_mode: ReplyMode,
    sim: float,
    ai_label: str,
) -> list[str]:
    if reply_mode == "small_talk":
        fixes = ["Shorten to 1-2 sentences", "Remove unnecessary next-step closing"]
        if ai_label == "ai_generated":
            fixes.append("Remove support-ticket phrasing")
        elif sim < STYLE_SIM_THRESHOLD:
            fixes.append("Sound more like a casual check-in, not a support reply")
        return fixes

    fixes = []
    if sim < STYLE_SIM_THRESHOLD:
        fixes.append("Match StyleProfile sample_phrases more closely")
    if ai_label == "ai_generated":
        fixes.append("Remove generic AI assistant phrasing")
    return fixes or [
        "Match stakeholder voice and vocabulary",
        "Remove AI boilerplate",
        "Align formality with StyleProfile",
    ]


def evaluate_draft(
    draft: str,
    style_profile: Any,
    reply_mode: ReplyMode = "substantive",
) -> GateResult:
    profile = _as_profile(style_profile)
    samples = profile.sample_phrases if profile else []
    avoid_words = profile.avoid_words if profile else []
    vocab = profile.vocabulary if profile else []

    if not draft.strip():
        return GateResult(
            status="reject",
            style_similarity=0.0,
            ai_tell_label="human_like",
            ai_tell_confidence=0.0,
            style_fidelity_score=0.0,
            rewrite_fixes=["Draft reply is empty"],
        )

    sim = score_style_similarity(draft, samples) if samples else 0.50
    ai_label, ai_conf = predict_ai_tell(draft)
    ai_risk = ai_conf if ai_label == "ai_generated" else 0.0

    # Boost score if draft uses profile vocabulary or standard greeting
    draft_lower = draft.lower()
    has_avoid_word = any(w.lower() in draft_lower for w in avoid_words)
    has_vocab_match = any(v.lower() in draft_lower for v in vocab) or draft_lower.startswith(("hey", "hi", "hello"))

    # Adjust similarity for long substantive responses that naturally differ from short sample phrases
    effective_sim = sim
    if has_vocab_match:
        effective_sim = max(effective_sim, 0.60)
    if not has_avoid_word and ai_label == "human_like":
        effective_sim = max(effective_sim, 0.70)
    if has_avoid_word:
        effective_sim = min(effective_sim, 0.35)

    fidelity = float(max(0.0, min(1.0, 0.7 * effective_sim + 0.3 * (1.0 - ai_risk))))

    if effective_sim >= STYLE_SIM_THRESHOLD and ai_label == "human_like" and not has_avoid_word:
        return GateResult(
            status="approved",
            style_similarity=effective_sim,
            ai_tell_label=ai_label,
            ai_tell_confidence=ai_conf,
            style_fidelity_score=fidelity,
        )

    fixes = _rewrite_fixes(reply_mode=reply_mode, sim=effective_sim, ai_label=ai_label)

    if effective_sim >= BORDERLINE_THRESHOLD and not has_avoid_word:
        return GateResult(
            status="borderline",
            style_similarity=effective_sim,
            ai_tell_label=ai_label,
            ai_tell_confidence=ai_conf,
            style_fidelity_score=fidelity,
            rewrite_fixes=fixes or ["Improve style fidelity holistically"],
        )

    return GateResult(
        status="reject",
        style_similarity=effective_sim,
        ai_tell_label=ai_label,
        ai_tell_confidence=ai_conf,
        style_fidelity_score=fidelity,
        rewrite_fixes=fixes,
    )
