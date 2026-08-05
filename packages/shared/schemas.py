"""Shared Pydantic contracts for Q-AI Stakeholder Voice (efficient architecture)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class StyleProfile(BaseModel):
    stakeholder_name: str
    formality: Literal["casual", "neutral", "formal"]
    formality_score: float = Field(ge=0.0, le=1.0)
    tone_markers: list[str] = Field(default_factory=list)
    vocabulary: list[str] = Field(default_factory=list)
    avoid_words: list[str] = Field(default_factory=list)
    sentence_style: str = ""
    greeting_style: str = ""
    closing_style: str = ""
    humor_level: Literal["none", "light", "frequent"] = "none"
    empathy_style: str = ""
    sample_phrases: list[str] = Field(default_factory=list)
    style_summary: str = ""


class MLSignals(BaseModel):
    """Pre-computed ML labels injected before LLM agents run."""

    intent: str
    intent_confidence: float = Field(ge=0.0, le=1.0)
    urgency: str
    urgency_confidence: float = Field(ge=0.0, le=1.0)
    emotion: str
    emotion_confidence: float = Field(ge=0.0, le=1.0)
    escalation: str
    escalation_confidence: float = Field(ge=0.0, le=1.0)
    ml_reliable: bool = True
    signal_notes: str = ""
    reply_mode: Literal["small_talk", "substantive"] = "substantive"


class KnowledgeStatus(BaseModel):
    """How well internal context can support a factual answer."""

    answer_mode: Literal["grounded_answer", "partial_answer_with_caveat", "knowledge_gap"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    source_count: int = Field(default=0, ge=0)


class ContextAnalysis(BaseModel):
    """Output of CustomerContextAnalyst — intent + emotion interpretation."""

    primary_intent: str
    secondary_intents: list[str] = Field(default_factory=list)
    key_entities: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    must_address: list[str] = Field(default_factory=list)
    emotion_trajectory: Literal["escalating", "stable", "improving"] = "stable"
    recommended_posture: Literal[
        "empathetic", "reassuring", "direct", "celebratory", "apologetic", "neutral"
    ] = "neutral"
    pitfalls_to_avoid: list[str] = Field(default_factory=list)
    ml_interpretation: str = ""


class ContentPlan(BaseModel):
    """Output of ResponseStrategist — what to say, not how."""

    key_points: list[str] = Field(default_factory=list)
    boundaries: list[str] = Field(default_factory=list)
    next_step: str = ""
    posture: str = "neutral"
    escalation_flag: bool = False


class GateResult(BaseModel):
    """Output of Python ML quality gate."""

    status: Literal["approved", "borderline", "reject"]
    style_similarity: float = Field(ge=0.0, le=1.0)
    ai_tell_label: str = "human_like"
    ai_tell_confidence: float = Field(ge=0.0, le=1.0)
    style_fidelity_score: float = Field(ge=0.0, le=1.0)
    rewrite_fixes: list[str] = Field(default_factory=list)


class TurnResult(BaseModel):
    analysis: str = ""
    customer_reply: str = ""
    ml_scores: dict[str, float] = Field(default_factory=dict)
    style_fidelity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    memory_update: dict[str, Any] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    needs_rewrite: bool = False
    rewrite_fixes: list[str] = Field(default_factory=list)
    rag_attachments: list[dict[str, Any]] = Field(default_factory=list)
    session_memories: list[str] = Field(default_factory=list)
    knowledge_status: KnowledgeStatus | None = None


class SessionInput(BaseModel):
    stakeholder_name: str
    stakeholder_style_description: str
    style_profile: StyleProfile | None = None
    conversation_history: str = ""
    customer_message: str = ""
    business_context: str = ""
