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


from services.crew.memory_test import SessionMemoryManager


def _history(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{role}: {text}" for role, text in turns)


def _print_debug_turn(result: TurnResult) -> None:
    print("\n--- [DEBUG] Analysis & Pre-ML ---")
    print((result.analysis or "(none)")[:1500])

    if result.session_memories:
        print("\n--- [DEBUG] Retained Session Memories ---")
        for idx, mem in enumerate(result.session_memories, 1):
            print(f"  [{idx}] {mem}")

    if result.rag_attachments:
        print(f"\n--- [DEBUG] RAG Matches ({len(result.rag_attachments)}) ---")
        for idx, rag in enumerate(result.rag_attachments, 1):
            if isinstance(rag, dict):
                src = rag.get("source", rag.get("source_file", "Unknown"))
                pgs = rag.get("pages", rag.get("page_numbers", "N/A"))
                box = rag.get("bboxes", "N/A")
                elem = rag.get("element_types", "text")
                table_flag = " [TABLE DETECTED]" if rag.get("has_table") else ""
                print(f"  [{idx}] Source: {src} (Pages: {pgs}){table_flag}")
                print(f"      Elements: {elem} | BBoxes: {box}")
            else:
                print(f"  [{idx}] {rag}")

    print("\n--- [DEBUG] ML Scores ---")
    print(json.dumps(result.ml_scores, indent=2))
    print(f"Style Fidelity: {result.style_fidelity_score:.2f}")
    print(f"Flags: {result.flags}\n")


def _print_clean_reply(stakeholder_name: str, result: TurnResult) -> None:
    print(f"\n{stakeholder_name}> {result.customer_reply}\n")

    # Render attached tables or document citations cleanly if present
    if result.rag_attachments:
        for rag in result.rag_attachments:
            if isinstance(rag, dict) and rag.get("has_table") and rag.get("table_snippet"):
                src = rag.get("source", rag.get("source_file", "Unknown"))
                print("┌─────────────────────────────────────────────────────────────┐")
                print(f"│ 📊 Attached Reference Table ({src})")
                print("└─────────────────────────────────────────────────────────────┘")
                print(f"{rag['table_snippet']}\n")


def _resolve_profile(stakeholder_name: str, style_description: str, run_setup: bool) -> StyleProfile:
    if not run_setup:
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
    parser = argparse.ArgumentParser(description="Q-AI Stakeholder Voice Dynamic Chat CLI")
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run StyleSetupCrew on mock description instead of using pre-built profile",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show detailed ML scores, analysis, and RAG debug outputs for every turn",
    )
    args = parser.parse_args(argv)

    stakeholder_name = MOCK_STAKEHOLDER_NAME
    style_description = MOCK_STYLE_DESCRIPTION

    print("=======================================================================")
    print(f"  💬 Q-AI Stakeholder Voice Chat — Talking with {stakeholder_name}")
    print("=======================================================================")
    print("  • RAG Knowledge Base: Active (Docling + ChromaDB)")
    print("  • Session Memory: Active (mem0 ephemeral state)")
    print("  • Type '/memory' to view retained session facts.")
    print("  • Type 'quit' or 'exit' to end session.")
    print("=======================================================================\n")

    profile = _resolve_profile(stakeholder_name, style_description, args.setup)
    session_mgr = SessionMemoryManager()

    history: list[tuple[str, str]] = []

    while True:
        try:
            customer_message = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n[{stakeholder_name}]: Bye! Take care.")
            break

        if not customer_message:
            continue

        if customer_message.lower() in {"quit", "exit", "q"}:
            print(f"\n[{stakeholder_name}]: Bye! Talk to you later.")
            break

        if customer_message.lower() == "/memory":
            mems = session_mgr.get_all()
            if not mems:
                print("\n[Session Memory is currently empty for this session.]\n")
            else:
                print(f"\n--- Retained Session Facts ({len(mems)}) ---")
                for idx, m in enumerate(mems, 1):
                    mem_text = m.get("memory", m.get("text", str(m)))
                    print(f"  [{idx}] {mem_text}")
                print("-------------------------------------------\n")
            continue

        # Dynamic thinking indicator
        print(f"⏳ [{stakeholder_name} is processing turn (Pre-ML -> RAG -> CrewAI)...]", end="\r", flush=True)

        turn = run_turn(
            stakeholder_name=stakeholder_name,
            stakeholder_style_description=style_description,
            style_profile=profile,
            conversation_history=_history(history),
            customer_message=customer_message,
            session_memory_mgr=session_mgr,
        )

        # Clear thinking line
        print(" " * 75, end="\r", flush=True)

        if args.debug:
            _print_debug_turn(turn)

        _print_clean_reply(stakeholder_name, turn)

        # Update turn in ephemeral session memory & dialogue history
        session_mgr.add(customer_message)
        history.append(("Customer", customer_message))
        history.append((stakeholder_name, turn.customer_reply))

    # Wipe ephemeral session memory on session exit
    session_mgr.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
