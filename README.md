# Q-AI Stakeholder Voice (Efficient Architecture)

Text conversation agent that replies to customers in a stakeholder's speaking style using CrewAI + ML.

## Mock stakeholder (MVP default)

For now the app uses a **general mock stakeholder** (`Alex`) — a casual, warm, direct small-business owner voice. Defined in [`packages/shared/mock_stakeholder.py`](packages/shared/mock_stakeholder.py):

- `MOCK_STYLE_DESCRIPTION` — natural-language style fed to Voice Agent
- `MOCK_STYLE_PROFILE` — pre-built profile used by ML gate (skips StyleSetupCrew by default)

Custom stakeholder descriptions can be added later for production.

## Efficient design

- **Pre-ML orchestrator** — all classifiers run in Python before any LLM call (~30ms)
- **3-agent ConversationCrew** — Context Analyst (8b) -> Strategist (8b) -> Voice (70b)
- **Python ML gate** — approve / borderline / reject without LLM
- **Conditional StyleQualityReviewer** — 70b LLM only on borderline drafts
- **Max 1 rewrite** via Voice agent, then safe fallback

## Setup

**Requires Python 3.10–3.13** (CrewAI/chromadb break on Python 3.14+).

```bash
cd Q-AI
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # add GROQ_API_KEY
```

## Run ML tests (no API key)

```bash
python eval/test_ml_models.py
python eval/run_eval.py
python -m services.crew.ml.train
```

## Run CLI demo (requires GROQ_API_KEY)

```bash
# Default: uses pre-built mock StyleProfile (fast)
python -m services.crew.main

# Optional: run StyleSetupCrew on mock description (validates StyleInterpreter)
python -m services.crew.main --setup
```

## Architecture

```
Mock StyleProfile loaded (default) OR StyleSetupCrew with --setup

Per turn:
  orchestrator.compute_ml_signals()
  ConversationCrew: ContextAnalyst -> Strategist -> VoiceComposer
  ml_gate.evaluate_draft()
  if borderline -> StyleQualityReviewer (conditional)
  if reject -> max 1 Voice rewrite -> recheck
```
