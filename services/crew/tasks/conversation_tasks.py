from __future__ import annotations

import sys
from pathlib import Path

from crewai import Agent, Task

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.schemas import ContentPlan, ContextAnalysis, TurnResult


CONTEXT = """Interpret pre-computed ML signals for the customer message. Do NOT re-run classifiers.

Conversation history:
{conversation_history}

Latest message:
\"\"\"{customer_message}\"\"\"

Pre-computed ML signals:
{ml_signals_json}

Retrieved Session Memory (past user facts):
{session_memory_context}

Retrieved RAG Knowledge Base Chunks:
{rag_context}

CRITICAL rules:
- Always read the literal customer message first. It overrides weak ML labels.
- If ml_reliable is false OR any confidence is below 0.40, treat ML intent/emotion as hints only.
- Cross-reference retrieved RAG Knowledge Base Chunks for factual accuracy.
- A casual greeting (e.g. "hi", "hey", "what's up") is NOT pricing, support, or frustration.
- Never invent pricing, billing, or escalation topics unless the customer explicitly mentions them or retrieved docs specify them.
- If signal_notes is present, follow that guidance.

Output ContextAnalysis:
- primary_intent (one sentence grounded in the actual message)
- secondary_intents, key_entities, open_questions, must_address (bullets)
- emotion_trajectory: escalating | stable | improving (use ML emotion + escalation when reliable)
- recommended_posture: empathetic | reassuring | direct | celebratory | apologetic | neutral
- pitfalls_to_avoid
- ml_interpretation (brief summary of how ML labels fit — or why they were overridden)
"""

STRATEGIST = """Create a response CONTENT PLAN (not final wording).

Use ContextAnalysis from the prior task.
Business & RAG Knowledge Context: {business_context}
Reply mode: {reply_mode}

Output ContentPlan:
- key_points (ordered bullets — use exact facts from retrieved RAG knowledge base if present)
- boundaries (what NOT to promise)
- next_step
- posture (from context analysis)
- escalation_flag: true ONLY if escalation is "escalating", OR emotion is Frustrated/Angry/Accusatory with confidence >= 0.40

Rules for reply_mode=small_talk:
- Max 1–2 key_points; mirror a normal human chat response
- next_step MUST be empty string
- escalation_flag MUST be false
- Do NOT plan support escalation, pricing, or "wait to hear back" filler

Rules for reply_mode=substantive:
- Full plan with key_points, boundaries, and next_step when there is a real action

General: no customer-facing prose; no stakeholder style; use business_context facts only.
"""

VOICE = """Write the customer-facing reply AS {stakeholder_name} would write it.

=== STYLE ===
\"\"\"{stakeholder_style_description}\"\"\"
{style_profile_json}

=== CONTENT (from strategist — do not add facts) ===
Use ContentPlan from prior task.

=== CUSTOMER ===
Latest message: \"\"\"{customer_message}\"\"\"
Reply mode: {reply_mode}

Rules (both modes):
1. Sound like {stakeholder_name}, not an AI
2. Use StyleProfile vocabulary only when it fits naturally — never stack multiple signature phrases
3. Never mention being AI
4. Do NOT use "No worries" unless the customer apologized

Rules for reply_mode=small_talk:
- 1–2 sentences only; answer the question directly
- Do NOT use "Here's the next step", "got it, looking into this", or support-ticket phrasing
- End naturally — no forced action closing

Rules for reply_mode=substantive:
- 2–4 sentences unless the topic requires more
- Include a clear next step only when the content plan has a real action
- If escalation_flag, drop humor; increase empathy

Output ONLY the reply text.
"""

REVIEW = """Review a borderline draft (ML gate was uncertain).

StyleProfile:
{style_profile_json}

Pre-computed ML scores:
{ml_scores_json}

Draft reply:
\"\"\"{draft_reply}\"\"\"

Content plan:
{content_plan_json}

Checklist: sounds like stakeholder? covers plan? safe? avoid_words used?

Output TurnResult JSON with analysis, customer_reply, ml_scores, style_fidelity_score,
memory_update, flags, needs_rewrite, rewrite_fixes.

Approve if acceptable; otherwise set needs_rewrite=true with specific fixes.
"""

REWRITE = """Rewrite AS {stakeholder_name}. Apply fixes:
{rewrite_fixes}

Style:
\"\"\"{stakeholder_style_description}\"\"\"
{style_profile_json}

Prior draft:
\"\"\"{prior_draft}\"\"\"

Content plan:
{content_plan}

Reply mode: {reply_mode}

If reply_mode=small_talk: keep 1–2 sentences, remove support-ticket phrasing and unnecessary closings.

Output ONLY revised reply text.
"""


def create_context_task(agent: Agent) -> Task:
    return Task(
        description=CONTEXT,
        expected_output="ContextAnalysis JSON.",
        agent=agent,
        output_pydantic=ContextAnalysis,
    )


def create_strategist_task(agent: Agent, context_task: Task) -> Task:
    return Task(
        description=STRATEGIST,
        expected_output="ContentPlan JSON.",
        agent=agent,
        context=[context_task],
        output_pydantic=ContentPlan,
    )


def create_voice_task(agent: Agent, strategist_task: Task) -> Task:
    return Task(
        description=VOICE,
        expected_output="Only the customer-facing reply text.",
        agent=agent,
        context=[strategist_task],
    )


def create_conditional_review_task(agent: Agent) -> Task:
    return Task(
        description=REVIEW,
        expected_output="TurnResult JSON.",
        agent=agent,
        output_pydantic=TurnResult,
    )


def create_rewrite_task(agent: Agent) -> Task:
    return Task(
        description=REWRITE,
        expected_output="Only the revised reply text.",
        agent=agent,
    )
