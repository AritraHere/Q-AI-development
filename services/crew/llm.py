"""Groq LLM factory."""

from __future__ import annotations

import os

from crewai import LLM
from dotenv import load_dotenv

load_dotenv()

# litellm/CrewAI 1.15+ — use groq/ prefix; do NOT pass custom_openai (Groq rejects it)
FAST_MODEL = os.getenv("FAST_MODEL", "groq/llama-3.1-8b-instant")
QUALITY_MODEL = os.getenv("QUALITY_MODEL", "groq/llama-3.3-70b-versatile")


def get_llm(model: str | None = None, temperature: float = 0.3) -> LLM:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")

    return LLM(
        model=model or QUALITY_MODEL,
        api_key=api_key,
        temperature=temperature,
    )


def get_fast_llm(temperature: float = 0.1) -> LLM:
    return get_llm(model=FAST_MODEL, temperature=temperature)


def get_quality_llm(temperature: float = 0.3) -> LLM:
    return get_llm(model=QUALITY_MODEL, temperature=temperature)
