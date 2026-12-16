# agent/router.py
"""Milestone 4b Gemini-powered query router (NOT rule-based).

``route()`` asks Gemini (via ``agent.llm_client.generate_structured``) for a
structured routing decision:

    {
      "needs_retrieval": bool,
      "standalone_queries": [str, ...],   # self-contained search queries
      "grade_scope": "same" | "include_lower" | "any",
      "subjects": [str, ...],             # NCERT subject names, may be empty
      "summary": str                       # updated rolling conversation summary
    }

Follow-up pronouns ("it", "that reaction", "the same book") are resolved by
the model itself because the prompt includes the rolling conversation
summary plus the last few verbatim turns (``SessionMemory``).

The router NEVER filters by itself -- it only decides. ``agent.pipeline``
turns ``subjects``/``grade_scope`` into retrieval filters, with the student
profile acting as a soft default that the router output overrides.

All print() output is ASCII-only (Windows cp1252 safety).
"""

from __future__ import annotations

import json
from typing import Any

GRADE_SCOPES = ("same", "include_lower", "any")

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_retrieval": {"type": "boolean"},
        "standalone_queries": {
            "type": "array",
            "items": {"type": "string"},
        },
        "grade_scope": {
            "type": "string",
            "enum": list(GRADE_SCOPES),
        },
        "subjects": {
            "type": "array",
            "items": {"type": "string"},
        },
        "summary": {"type": "string"},
    },
    "required": ["needs_retrieval", "standalone_queries",
                 "grade_scope", "subjects", "summary"],
}

ROUTER_SYSTEM = """You are the routing layer of an NCERT textbook RAG system for \
Indian school students (classes 6-12).

Given the student's profile, a rolling conversation summary, recent turns, \
and the latest user message, output ONE JSON object deciding how to answer.

Field rules:
- needs_retrieval: false ONLY for pure conversational turns (greetings, \
thanks, farewells, 'what can you do', questions about the assistant \
itself). ANY question seeking factual information is true -- EVEN topics \
unlikely to appear in NCERT textbooks (current events, sports scores, \
medical procedures, homework help). Whether the textbooks cover it is \
decided later by retrieval, never by you.
- standalone_queries: rewrite the user's message into one or more \
SELF-CONTAINED search queries that a textbook retriever can use. Resolve \
pronouns and references ('it', 'that', 'the previous chapter', 'the same \
book') using the conversation summary and recent turns so each query makes \
sense with NO conversation context. Split genuinely multi-part questions \
into separate queries. Keep each query concise and keyword-rich. Empty \
list when needs_retrieval is false.
- grade_scope: which NCERT classes retrieval may use.
    "same"           -> only the student's own class (default).
    "include_lower"  -> the student's class AND lower classes (prerequisite \
                         concepts the student already studied).
    "any"            -> any class 6-12 (look-ahead or cross-grade queries \
                         the student explicitly asks about).
- subjects: NCERT subject names the query is about, e.g. "Physics", \
"Chemistry", "Biology", "History", "Geography", "Political Science", \
"Economics", "Business Studies", "Sociology", "Psychology", \
"Mathematics", "English", "Hindi", "Social Science", "Computer Science", \
"Biotechnology", "Home Science", "Informatics Practices". Use [] when the \
query is subject-agnostic or conversational. For cross-subject questions \
list EVERY relevant subject.
- summary: a compact (<=60 words) rolling summary of the conversation so \
far INCLUDING this turn, preserving key entities (topics, books, grades, \
subjects, names) needed to resolve future follow-ups.

Rules:
- Output ONLY the JSON object, no markdown, no commentary.
- Prefer the student's own class/subject UNLESS the query clearly needs \
another class or subject (cross-grade look-ahead -> "any"; cross-subject \
-> list that subject in subjects).
"""


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


class SessionMemory:
    """Rolling conversation memory: verbatim recent turns + LLM summary.

    ``summary`` is updated by the router on every routed turn (the router
    returns a refreshed ``summary`` field). ``turns`` keeps the last
    ``max_turns`` (user, assistant) pairs verbatim for pronoun resolution.
    """

    def __init__(self, max_turns: int = 6):
        self.summary = ""
        self.turns: list[tuple[str, str]] = []
        self.max_turns = int(max_turns)

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def render_history(self, max_turns: int | None = None) -> str:
        """Verbatim recent turns as 'User: ... / Assistant: ...' lines."""
        turns = self.turns if max_turns is None else self.turns[-max_turns:]
        if not turns:
            return "(no prior conversation)"
        lines = []
        for u, a in turns:
            lines.append(f"User: {u}")
            lines.append(f"Assistant: {_ascii(a)[:400]}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"summary": self.summary,
                "turns": [list(t) for t in self.turns]}

    @classmethod
    def from_dict(cls, data: dict, max_turns: int = 6) -> "SessionMemory":
        mem = cls(max_turns=max_turns)
        if isinstance(data, dict):
            mem.summary = str(data.get("summary", "") or "")
            for pair in data.get("turns", []) or []:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    mem.turns.append((str(pair[0]), str(pair[1])))
        mem.turns = mem.turns[-mem.max_turns:]
        return mem


def _normalise_route(data: dict, query: str) -> dict:
    """Validate/coerce router JSON into the canonical route dict."""
    if not isinstance(data, dict):
        raise ValueError("router output is not a JSON object")

    needs = bool(data.get("needs_retrieval", True))

    queries = data.get("standalone_queries")
    if not isinstance(queries, list):
        queries = [query] if needs else []
    cleaned = []
    for q in queries:
        q = str(q).strip()
        if q and q not in cleaned:
            cleaned.append(q)
    if needs and not cleaned:
        cleaned = [query]

    scope = str(data.get("grade_scope", "same")).strip().lower()
    if scope not in GRADE_SCOPES:
        scope = "same"

    subjects = data.get("subjects")
    if not isinstance(subjects, list):
        subjects = []
    subjects = [str(s).strip() for s in subjects if str(s).strip()]

    return {
        "needs_retrieval": needs,
        "standalone_queries": cleaned,
        "grade_scope": scope,
        "subjects": subjects,
        "summary": str(data.get("summary", "") or ""),
    }


def route(query: str, *, memory: SessionMemory | None = None,
          profile: dict | None = None,
          llm=None) -> dict:
    """Route ``query`` via Gemini structured output.

    ``llm`` may be any object/module exposing ``generate_structured``
    (defaults to ``agent.llm_client``). ``memory`` supplies the rolling
    summary + recent turns so follow-up pronouns resolve BEFORE retrieval.
    Returns the normalised route dict (see module docstring).
    """
    if llm is None:
        from . import llm_client as llm

    profile = profile or {}
    memory = memory or SessionMemory()

    profile_line = (
        f"Student profile: class={profile.get('grade')}, "
        f"subject={profile.get('subject')}, stream={profile.get('stream')}"
    )
    prompt = (
        f"{profile_line}\n\n"
        f"Conversation summary so far:\n{memory.summary or '(none yet)'}\n\n"
        f"Recent turns:\n{memory.render_history()}\n\n"
        f"Latest user message:\n{query}\n\n"
        "Return the routing JSON object now."
    )

    result = llm.generate_structured(
        prompt, system=ROUTER_SYSTEM, schema=ROUTER_SCHEMA,
        temperature=0.1, max_output_tokens=512)
    route_dict = _normalise_route(result.get("data") or {}, query)
    route_dict["router_backend"] = result.get("backend_used", "gemini")
    route_dict["router_tokens"] = result.get("tokens", {})
    # Keep the rolling summary fresh for the next turn.
    if memory is not None and route_dict.get("summary"):
        memory.summary = route_dict["summary"]
    return route_dict
