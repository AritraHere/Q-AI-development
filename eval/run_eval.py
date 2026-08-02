"""Run ML eval on scenario messages using mock stakeholder (no Groq required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from packages.shared.mock_stakeholder import MOCK_STYLE_PROFILE
from services.crew.ml_gate import evaluate_draft
from services.crew.orchestrator import compute_ml_signals


def main() -> int:
    data = json.loads((Path(__file__).parent / "scenarios.json").read_text(encoding="utf-8"))
    results = []
    profile = MOCK_STYLE_PROFILE
    for scenario in data["scenarios"]:
        msg = scenario["message"]
        signals = compute_ml_signals(msg, "(no prior turns)")
        if signals.reply_mode == "small_talk":
            draft = "Hey — doing well, thanks for checking in. What's going on on your end?"
        else:
            draft = f"Hey — got your note. I'll dig in on {scenario['id']}."
        gate = evaluate_draft(draft, profile, reply_mode=signals.reply_mode)
        entry = {
            "stakeholder": profile.stakeholder_name,
            "scenario": scenario["id"],
            "reply_mode": signals.reply_mode,
            "intent": signals.intent,
            "urgency": signals.urgency,
            "emotion": signals.emotion,
            "escalation": signals.escalation,
            "gate_status": gate.status,
            "style_similarity": round(gate.style_similarity, 3),
        }
        if scenario["id"] == "small_talk":
            entry["verbose_flag"] = len(draft) > 200 or "here's the next step" in draft.lower()
        results.append(entry)
    out = Path(__file__).parent / "eval_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Evaluated {len(results)} scenarios -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
