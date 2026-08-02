from __future__ import annotations

import sys
from pathlib import Path

from crewai import Agent, Task

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.schemas import ContentPlan, ContextAnalysis, StyleProfile, TurnResult


INTERPRET_STYLE = """Analyze this stakeholder style description and produce a StyleProfile JSON.

Stakeholder name: {stakeholder_name}
Style description:
\"\"\"{stakeholder_style_description}\"\"\"

Steps:
1. Extract tone, vocabulary, avoid_words, greeting/closing patterns
2. Write 3–5 sample_phrases in the stakeholder's voice
3. Use Score Formality tool on each sample phrase; average for formality_score
4. Map formality_score: <0.33 casual, 0.33–0.66 neutral, >0.66 formal
5. Output valid StyleProfile JSON
"""


def create_interpret_style_task(agent: Agent) -> Task:
    return Task(
        description=INTERPRET_STYLE,
        expected_output="Valid StyleProfile JSON.",
        agent=agent,
        output_pydantic=StyleProfile,
    )
