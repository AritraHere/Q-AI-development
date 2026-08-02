"""CrewAI @tool — formality scorer only (StyleInterpreter setup)."""

from __future__ import annotations

from crewai.tools import tool

from ..ml.formality_scorer import formality_label, predict_formality


@tool("Score Formality")
def score_formality(text: str) -> str:
    """Score formality 0.0 (casual) to 1.0 (formal) with mapped label."""
    score = predict_formality(text)
    return f"Formality score: {score:.2f} | label: {formality_label(score)}"
