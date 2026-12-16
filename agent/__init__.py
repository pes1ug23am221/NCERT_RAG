# agent/__init__.py
"""Agentic RAG layer (Milestone 4a+).

- ``llm_client``: Gemini/LM-Studio LLM wrapper with 429 rotation,
  per-query token budgets, timeouts, and automatic local fallback.
- ``profile``: persistent student profile (~/.ncert_rag/profile.json)
  with per-session overrides.
"""

from . import llm_client, profile  # noqa: F401

__all__ = ["llm_client", "profile"]
