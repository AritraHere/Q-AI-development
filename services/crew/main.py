"""Q-AI Stakeholder Voice CLI — efficient architecture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dotenv import load_dotenv

load_dotenv(_REPO / ".env")

from services.crew.runtime_check import require_supported_python

require_supported_python()

from packages.shared.mock_stakeholder import (
    MOCK_STAKEHOLDER_NAME,
    MOCK_STYLE_DESCRIPTION,
    MOCK_STYLE_PROFILE,
)
from packages.shared.schemas import StyleProfile, TurnResult
from services.crew.crews.style_setup_crew import run_style_setup
from services.crew.review_loop import run_turn


def _history(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{role}: {text}" for role, text in turns)


def _print_profile(profile: StyleProfile) -> None:
    print("\n=== StyleProfile ===")
    print(json.dumps(profile.model_dump(), indent=2))
    print("====================\n")


def _print_turn(result: TurnResult) -> None:
    print("\n--- Analysis ---")
    print((result.analysis or "(none)")[:1500])
    print("\n--- ML scores ---")
    print(json.dumps(result.ml_scores, indent=2))
    print(f"style_fidelity_score: {result.style_fidelity_score:.2f}")
    print(f"flags: {result.flags}")
    print("\n=== Customer reply ===")
    print(result.customer_reply)
    print("======================\n")


def _resolve_profile(stakeholder_name: str, style_description: str, run_setup: bool) -> StyleProfile:
    if not run_setup:
        print("Using pre-built mock StyleProfile (skip StyleSetupCrew).")
        return MOCK_STYLE_PROFILE

    print("Running StyleSetupCrew with mock style description...")
    profile_raw = run_style_setup(stakeholder_name, style_description)
    if isinstance(profile_raw, StyleProfile):
        return profile_raw
    if hasattr(profile_raw, "model_dump"):
        return StyleProfile.model_validate(profile_raw.model_dump())
    print("Warning: StyleSetupCrew failed; falling back to mock StyleProfile.")
    return MOCK_STYLE_PROFILE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Q-AI Stakeholder Voice demo")
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run StyleSetupCrew on mock description instead of using pre-built profile",
    )
    args = parser.parse_args(argv)

    stakeholder_name = MOCK_STAKEHOLDER_NAME
    style_description = MOCK_STYLE_DESCRIPTION

    print("Q-AI Stakeholder Voice — efficient architecture demo")
    print(f"Mock stakeholder: {stakeholder_name}")
    print("Type 'quit' to exit.\n")
    print("--- Mock style description ---")
    print(style_description)
    print("------------------------------\n")

    business_context = input("Optional business context (Enter to skip): ").strip()
    profile = _resolve_profile(stakeholder_name, style_description, args.setup)
    _print_profile(profile)

    history: list[tuple[str, str]] = []
    memory: dict = {}

    while True:
        try:
            customer_message = input("Customer> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not customer_message or customer_message.lower() in {"quit", "exit", "q"}:
            print("Bye.")
            break

        print("\nRunning turn (pre-ML -> 3-agent crew -> ML gate)...")
        turn = run_turn(
            stakeholder_name=stakeholder_name,
            stakeholder_style_description=style_description,
            style_profile=profile,
            conversation_history=_history(history),
            customer_message=customer_message,
            business_context=business_context,
        )
        _print_turn(turn)
        history.append(("Customer", customer_message))
        history.append((stakeholder_name, turn.customer_reply))
        if turn.memory_update:
            memory.update(turn.memory_update)

    if memory:
        print("Session memory:", json.dumps(memory, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
