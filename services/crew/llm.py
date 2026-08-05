"""Groq LLM factory — with cache_breakpoint sanitisation.

CrewAI >= 0.80 injects a ``cache_breakpoint`` key into messages for
prompt-cache-aware providers (Anthropic, Gemini).  Groq does *not*
support this property and rejects the request outright.

We subclass ``crewai.LLM`` and override ``call`` to strip the
unsupported key before the request reaches LiteLLM -> Groq.
"""

from __future__ import annotations

import os
import inspect
from typing import Any

from crewai import LLM
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

# litellm/CrewAI 1.15+ — use groq/ prefix
FAST_MODEL = os.getenv("FAST_MODEL", "groq/llama-3.1-8b-instant")
QUALITY_MODEL = os.getenv("QUALITY_MODEL", "groq/llama-3.3-70b-versatile")

_UNSUPPORTED_MSG_KEYS = {"cache_breakpoint"}


class GroqLLM(LLM):
    """LLM wrapper that strips Groq-unsupported message properties."""

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        # Strip keys that Groq rejects (e.g. cache_breakpoint)
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict):
                    for key in _UNSUPPORTED_MSG_KEYS:
                        msg.pop(key, None)

        kwargs = {
            "tools": tools,
            "callbacks": callbacks,
            "available_functions": available_functions,
            "from_task": from_task,
            "from_agent": from_agent,
        }
        if "response_model" in inspect.signature(super().call).parameters:
            kwargs["response_model"] = response_model

        return super().call(messages, **kwargs)


def get_llm(model: str | None = None, temperature: float = 0.3) -> GroqLLM:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")

    return GroqLLM(
        model=model or QUALITY_MODEL,
        api_key=api_key,
        temperature=temperature,
    )


def get_fast_llm(temperature: float = 0.1) -> GroqLLM:
    return get_llm(model=FAST_MODEL, temperature=temperature)


def get_quality_llm(temperature: float = 0.3) -> GroqLLM:
    return get_llm(model=QUALITY_MODEL, temperature=temperature)
