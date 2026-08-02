"""Runtime checks before importing CrewAI."""

from __future__ import annotations

import sys


def require_supported_python() -> None:
    if sys.version_info >= (3, 14):
        raise RuntimeError(
            "Q-AI requires Python 3.11–3.13. CrewAI/chromadb break on Python 3.14+ "
            f"(current: {sys.version.split()[0]}). Use py -3.13 or a venv with 3.11–3.13."
        )
