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
        "target_books": {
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
itself). ANY question seeking factual, literary, historical, or textbook \
information MUST be true -- EVEN for subjects, books, or topics NOT in the \
76-book catalog (e.g. Sanskrit, Hindi Sparsh, current events, sports, \
medical procedures). When a book is NOT in the catalog, set \
needs_retrieval=true and target_books=[] so retrieval and the disclosure \
layer handle it honestly. Never set needs_retrieval=false for an academic \
or textbook question.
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
- target_books: list of 0 to 4 exact ``book_id`` values chosen ONLY from \
the provided NCERT textbook catalog that are most likely to cover the \
question (include BOTH books for cross-grade or cross-subject questions, \
e.g. Computer Science + Informatics Practices, or Class 10 Science + \
Class 12 Physics). Use [] if conversational or unsure. Never invent an ID \
not in the catalog.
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

    raw_books = data.get("target_books")
    if not isinstance(raw_books, list):
        raw_books = []
    target_books = [str(b).strip() for b in raw_books if str(b).strip()]
    try:
        from . import catalog as _catalog
        valid = _catalog.filter_valid_books(target_books, max_books=4)
        if valid:
            target_books = valid
        elif _catalog.valid_book_ids():
            # Catalog loaded -> drop any hallucinated book_ids
            target_books = []
    except Exception:
        target_books = target_books[:4]

    return {
        "needs_retrieval": needs,
        "standalone_queries": cleaned,
        "grade_scope": scope,
        "subjects": subjects,
        "target_books": target_books,
        "summary": str(data.get("summary", "") or ""),
    }


# ── Milestone 11: LLM query cleanup for FAISS + BM25 retrieval ───────────────
#
# The fast path feeds the RAW user message to hybrid_search. Real student
# messages contain profile chatter ("I am a Class 11 Biology student."),
# typos and Hinglish/romanised Hindi that wreck both dense and BM25
# retrieval. ``cleanup_search_query`` rewrites the message into clean
# English search terms. It is used ONLY for retrieval -- the original query
# (plus the student profile) is still what the answer generator sees.

CLEANUP_SCHEMA = {
    "type": "object",
    "properties": {
        "search_query": {"type": "string"},
    },
    "required": ["search_query"],
}

CLEANUP_SYSTEM = """You prepare a student's chat message for textbook \
search. Rewrite it as ONE clean, concise English search query:
- Remove conversational filler, greetings, thanks, and profile chatter \
(e.g. "I am a Class 11 Biology student.", "I have an exam tomorrow").
- Fix spelling mistakes and translate Hinglish / romanised Hindi into \
proper English search terms.
- Keep the factual content and key terms; do NOT answer the question.
- If the message is already a clean question, return it lightly \
normalized, unchanged in meaning.
Output ONLY the JSON object."""


def cleanup_search_query(query: str, *, llm=None) -> str:
    """LLM cleanup/rewrite of ``query`` into clean retrieval search terms.

    Returns the cleaned query, or the stripped original when the LLM call
    fails or returns nothing usable. Never raises for backend failure --
    retrieval must not break because cleanup did.
    """
    if llm is None:
        from . import llm_client as llm
    prompt = (
        f"Student message:\n{query}\n\n"
        "Return the retrieval search query JSON object now."
    )
    try:
        result = llm.generate_structured(
            prompt, system=CLEANUP_SYSTEM, schema=CLEANUP_SCHEMA,
            temperature=0.0, max_output_tokens=128)
    except Exception:
        return str(query).strip()
    data = result.get("data") or {}
    cleaned = str(data.get("search_query") or "").strip()
    return cleaned or str(query).strip()


def route(query: str, *, memory: SessionMemory | None = None,
          profile: dict | None = None,
          llm=None,
          include_catalog: bool = True) -> dict:
    """Route ``query`` via Gemini structured output.

    ``llm`` may be any object/module exposing ``generate_structured``
    (defaults to ``agent.llm_client``). ``memory`` supplies the rolling
    summary + recent turns so follow-up pronouns resolve BEFORE retrieval.
    M19: passes the compact 76-book catalog from ``data/metadata.json`` so
    the router can speculate exact ``target_books`` for additive targeted
    retrieval.
    """
    if llm is None:
        from . import llm_client as llm

    profile = profile or {}
    memory = memory or SessionMemory()

    catalog_block = ""
    if include_catalog:
        try:
            from . import catalog as _catalog
            catalog_block = _catalog.render_catalog_prompt()
        except Exception:
            catalog_block = ""

    profile_line = (
        f"Student profile: class={profile.get('grade')}, "
        f"subject={profile.get('subject')}, stream={profile.get('stream')}"
    )
    prompt = (
        (f"{catalog_block}\n\n" if catalog_block else "")
        + f"{profile_line}\n\n"
        f"Conversation summary so far:\n{memory.summary or '(none yet)'}\n\n"
        f"Recent turns:\n{memory.render_history()}\n\n"
        f"Latest user message:\n{query}\n\n"
        "Return the routing JSON object now."
    )

    last_exc = None
    result = None
    for attempt in range(2):
        try:
            result = llm.generate_structured(
                prompt, system=ROUTER_SYSTEM, schema=ROUTER_SCHEMA,
                temperature=0.1 if attempt == 0 else 0.0,
                max_output_tokens=768)
            break
        except Exception as exc:
            # Retry once on JSON parse / schema errors (e.g. transient
            # truncated structured output); re-raise backend/auth failures.
            if type(exc).__name__ == "StructuredParseError" or isinstance(exc, ValueError):
                last_exc = exc
                continue
            raise

    if result is None:
        # Graceful fallback when structured JSON parse fails twice:
        # preserve retrieval instead of crashing the query.
        fallback_q = query
        if memory is not None and memory.turns:
            prev_u = memory.turns[-1][0]
            fallback_q = f"{prev_u} {query}".strip()
        route_dict = _normalise_route({
            "needs_retrieval": True,
            "standalone_queries": [fallback_q],
            "grade_scope": "any",
            "subjects": [],
            "target_books": [],
            "summary": memory.summary if memory is not None else "",
        }, fallback_q)
        route_dict["router_backend"] = "gemini"
        route_dict["router_model"] = None
        route_dict["router_tokens"] = {}
        route_dict["router_parse_fallback"] = str(last_exc)[:160]
        return route_dict

    route_dict = _normalise_route(result.get("data") or {}, query)
    route_dict["router_backend"] = result.get("backend_used", "gemini")
    route_dict["router_model"] = result.get("model")
    route_dict["router_tokens"] = result.get("tokens", {})
    # Keep the rolling summary fresh for the next turn.
    if memory is not None and route_dict.get("summary"):
        memory.summary = route_dict["summary"]
    return route_dict
