"""Per-Session Memory module using mem0 (ephemeral session state)."""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path
from typing import Any, List, Dict

# Silence ChromaDB anonymous telemetry warnings
os.environ["ANONYMIZED_TELEMETRY"] = "False"

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dotenv import load_dotenv
load_dotenv(_REPO / ".env")

from mem0 import Memory

_DB_DIR = _REPO / "data" / "mem0_db"

def _get_mem0_config(in_memory: bool = False):
    vector_config = {"collection_name": "q_ai_session_memory"}
    if not in_memory:
        _DB_DIR.mkdir(parents=True, exist_ok=True)
        vector_config["path"] = str(_DB_DIR)

    config = {
        "vector_store": {
            "provider": "chroma",
            "config": vector_config
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": "sentence-transformers/all-MiniLM-L6-v2"
            }
        },
        "version": "v1.1"
    }

    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key and groq_key != "your_groq_api_key_here":
        config["llm"] = {
            "provider": "groq",
            "config": {
                "model": "llama-3.1-8b-instant",
                "temperature": 0.1,
                "max_tokens": 1000
            }
        }
    return config


class SessionMemoryManager:
    """Manages ephemeral turn-by-turn memory for a specific session ID using mem0."""

    def __init__(self, session_id: str | None = None, in_memory: bool = False):
        self.session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"
        config = _get_mem0_config(in_memory=in_memory)
        self.memory = Memory.from_config(config)
        print(f"[mem0] Initialized session memory for Session ID: {self.session_id}")

    def add(self, user_message: str, metadata: dict | None = None) -> Any:
        """Extract and save key facts from user input into session memory."""
        meta = metadata or {}
        meta["session_id"] = self.session_id
        try:
            res = self.memory.add(
                messages=[{"role": "user", "content": user_message}],
                user_id=self.session_id,
                metadata=meta,
                infer=False,
            )
            return res
        except Exception:
            res = self.memory.add(
                user_message,
                user_id=self.session_id,
                metadata=meta,
            )
            return res

    def search(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Retrieve relevant past memories for the current session."""
        try:
            results = self.memory.search(
                query=query,
                filters={"user_id": self.session_id},
                limit=limit,
            )
            formatted = []
            items = results.get("results", []) if isinstance(results, dict) else results
            for item in items:
                memory_text = item.get("memory", item.get("text", ""))
                score = item.get("score", 0.0)
                formatted.append({
                    "memory": memory_text,
                    "score": round(score, 4),
                    "id": item.get("id", ""),
                })
            return formatted
        except Exception as e:
            # Fallback for different mem0 versions
            try:
                results = self.memory.search(query=query, user_id=self.session_id, limit=limit)
                items = results.get("results", []) if isinstance(results, dict) else results
                return [{"memory": i.get("memory", i.get("text", "")), "score": round(i.get("score", 0.0), 4), "id": i.get("id", "")} for i in items]
            except Exception as ex:
                print(f"[mem0] Search error: {ex}")
                return []

    def get_all(self) -> List[Dict[str, Any]]:
        """Retrieve all active memories stored for this session."""
        try:
            all_mems = self.memory.get_all(user_id=self.session_id)
            items = all_mems.get("results", []) if isinstance(all_mems, dict) else all_mems
            return items
        except Exception:
            try:
                all_mems = self.memory.get_all(filters={"user_id": self.session_id})
                items = all_mems.get("results", []) if isinstance(all_mems, dict) else all_mems
                return items
            except Exception as e:
                print(f"[mem0] Fetch error: {e}")
                return []

    def clear(self) -> None:
        """Wipe all memories for this session (called on session termination)."""
        try:
            self.memory.delete_all(user_id=self.session_id)
            print(f"[mem0] Successfully cleared all session memory for: {self.session_id}")
        except Exception:
            try:
                self.memory.delete_all(filters={"user_id": self.session_id})
                print(f"[mem0] Successfully cleared all session memory for: {self.session_id}")
            except Exception as e:
                print(f"[mem0] Clear session error: {e}")


def interactive_cli():
    session_mgr = SessionMemoryManager()
    print("\n=== Q-AI Session Memory CLI (mem0) ===")
    print("Type facts or customer statements to store them in session memory.")
    print("Commands:")
    print("  add <fact/message>      - Store a turn memory")
    print("  search <query>          - Search active session memory")
    print("  list                    - View all stored session memories")
    print("  clear                   - Explicitly clear active session memory")
    print("  quit                    - Exit (automatically wipes session memory)\n")

    while True:
        try:
            user_input = input("Memory-CLI> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting session...")
            break

        if not user_input or user_input.lower() in {"quit", "exit", "q"}:
            print("Session terminating...")
            break

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "add":
            if not arg:
                print("Usage: add <statement/fact>")
                continue
            res = session_mgr.add(arg)
            print(f"[mem0] Memory stored.")

        elif cmd == "search":
            if not arg:
                print("Usage: search <query>")
                continue
            mems = session_mgr.search(arg)
            if not mems:
                print("No relevant session memories found.")
            else:
                print(f"\n--- Relevant Session Memories ---")
                for i, m in enumerate(mems, 1):
                    print(f"[{i}] {m['memory']} (Score: {m['score']})")
                print("---------------------------------\n")

        elif cmd == "list":
            mems = session_mgr.get_all()
            if not mems:
                print("Session memory is currently empty.")
            else:
                print(f"\n--- Active Session Memories ({len(mems)}) ---")
                for i, m in enumerate(mems, 1):
                    mem_text = m.get("memory", m.get("text", str(m)))
                    print(f"[{i}] {mem_text}")
                print("-----------------------------------------\n")

        elif cmd == "clear":
            session_mgr.clear()

        else:
            # Default behavior: treat typed text as a new user message turn to store & search
            session_mgr.add(user_input)
            mems = session_mgr.search(user_input)
            if mems:
                print(f"\n--- Relevant Context Retained ---")
                for i, m in enumerate(mems, 1):
                    print(f"[{i}] {m['memory']}")
                print("---------------------------------\n")

    # Clean up session state on termination
    session_mgr.clear()
    print("Session terminated. Memory wiped successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="mem0 Session Memory Test CLI")
    parser.add_argument("--add", type=str, help="Add a fact to memory")
    parser.add_argument("--search", type=str, help="Search session memory")
    args = parser.parse_args()

    if args.add:
        mgr = SessionMemoryManager(session_id="test_session")
        mgr.add(args.add)
        print("Memory added.")
    elif args.search:
        mgr = SessionMemoryManager(session_id="test_session")
        results = mgr.search(args.search)
        for r in results:
            print(f"- {r['memory']} (score: {r['score']})")
    else:
        interactive_cli()
