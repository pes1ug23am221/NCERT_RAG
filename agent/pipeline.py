# agent/pipeline.py
"""Milestone 4b agentic RAG pipeline.

Loop implemented by ``AgentPipeline.ask``:

  1. ROUTE      - agent.router.route() (Gemini structured JSON) resolves
                  follow-up pronouns via rolling memory and returns
                  {needs_retrieval, standalone_queries, grade_scope,
                  subjects}.
  2. RETRIEVE   - filtered hybrid_search + Milestone-3 reranker/raw-page
                  expansion, run once per standalone_query.
  3. SUFFICIENCY- every sub-query must surface a result whose reranker
                  score >= AGENT_SUFFICIENCY_THRESHOLD (tuned on
                  eval_tune.json only). On failure allow AT MOST ONE retry:
                  widen grade_scope (same -> include_lower -> any) or, when
                  scope is already "any", rewrite the standalone queries.
  4. ANSWER     - streamed grounded generation citing [Book, p. N]; figure
                  references ("Fig. X.Y") are surfaced when present.
  5. REFUSAL    - strict canned refusal when textbooks do not cover the
                  question (insufficient context after the single retry,
                  or the model declines).

Soft profile filtering: the student profile (grade/subject/stream) supplies
default filters; router ``subjects`` and ``grade_scope`` override it for
cross-subject / look-ahead queries.

Every call returns a structured ``trace``:
    {router_output, filters, reranker_scores, retries, backend_used,
     tokens, llm_calls}

All print() output is ASCII-only (Windows cp1252 safety).
"""

from __future__ import annotations

import config

from . import router as router_mod

# Tuned on eval_tune.json ONLY (see GATE_REPORT.md / scripts/verify_m4b.py
# and eval_tune_m4b_thresholds.json). Cross-encoder scores are unbounded
# logits, so the floor is negative.
DEFAULT_SUFFICIENCY_THRESHOLD = -1.65
MAX_RETRIES = 1
REFUSAL_ANSWER = (
    "The NCERT textbooks in this collection do not cover this question, "
    "so I cannot answer it from the provided context."
)

_SCOPE_ORDER = {"same": 0, "include_lower": 1, "any": 2}
_SCOPE_NEXT = {"same": "include_lower", "include_lower": "any", "any": "any"}

GRADE_MIN, GRADE_MAX = 6, 12

# Leaf NCERT subjects whose books may be tagged with a broader umbrella
# subject in the corpus (e.g. Class <=10 "Science" covers Physics/chemistry/
# biology; "Social Science" covers History/Geography/polity/economics).
_SUBJECT_FAMILY = {
    "physics": "Science",
    "chemistry": "Science",
    "biology": "Science",
    "mathematics": "Science",
    "biotechnology": "Science",
    "history": "Social Science",
    "geography": "Social Science",
    "political science": "Social Science",
    "economics": "Social Science",
    "sociology": "Social Science",
    "psychology": "Social Science",
    "home science": "Social Science",
}


def _expand_subjects(subjects: list[str]) -> list[str]:
    """Add umbrella subjects so leaf subjects still match school-level books."""
    out: list[str] = []
    for s in subjects:
        s = str(s).strip()
        if not s:
            continue
        if s not in out:
            out.append(s)
        umbrella = _SUBJECT_FAMILY.get(s.lower())
        if umbrella and umbrella not in out:
            out.append(umbrella)
    return out


# ── helpers ──────────────────────────────────────────────────────────────────

def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _warn(msg):
    print(f"[WARN] {_ascii(msg)}", flush=True)


def _grade_number(value) -> int | None:
    """Extract an int grade (6-12) from int/str profile values."""
    if value is None:
        return None
    if isinstance(value, int):
        return value if GRADE_MIN <= value <= GRADE_MAX else None
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if not digits:
        return None
    try:
        n = int(digits)
    except ValueError:
        return None
    return n if GRADE_MIN <= n <= GRADE_MAX else None


def build_filters(route_output: dict, profile: dict | None,
                  grade_scope: str | None = None) -> dict:
    """Turn router output + student profile into retrieval filters.

    Soft-boost semantics:
      * subjects: router ``subjects`` win; otherwise the profile subject is
        the default filter.
      * class:   driven by ``grade_scope`` (router) against the profile
        grade. "same" -> own class only, "include_lower" -> own class and
        below, "any" -> no class restriction. No profile grade -> no class
        filter regardless of scope.
      * stream:  profile stream is kept only while the subject filter still
        comes from the profile (cross-subject router output drops it, since
        e.g. a Science-stream student reading History must not be excluded
        by a Science stream filter).
    """
    profile = profile or {}
    filters: dict = {}

    router_subjects = _expand_subjects(
        [s for s in (route_output.get("subjects") or [])
         if str(s).strip()])
    if router_subjects:
        filters["subject"] = router_subjects
    elif profile.get("subject"):
        filters["subject"] = _expand_subjects([str(profile["subject"])])
        if profile.get("stream"):
            filters["stream"] = [str(profile["stream"])]

    scope = grade_scope or route_output.get("grade_scope") or "same"
    grade = _grade_number(profile.get("grade"))
    if grade is not None and scope != "any":
        if scope == "include_lower":
            filters["class"] = list(range(GRADE_MIN, grade + 1))
        else:
            filters["class"] = [grade]
    return {k: v for k, v in filters.items() if v}


def _result_score(res: dict) -> float:
    """Best available relevance score for a retrieval result."""
    for key in ("rerank_score", "score"):
        v = res.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


def _is_sufficient(per_query_results: list[list[dict]],
                   threshold: float) -> tuple[bool, dict]:
    """Sufficiency = EVERY standalone query surfaced >=1 result at/above the
    reranker threshold (sub-query coverage)."""
    scores = []
    covered = True
    for results in per_query_results:
        if not results:
            scores.append(0.0)
            covered = False
            continue
        best = max((_result_score(r) for r in results), default=0.0)
        scores.append(round(best, 4))
        if best < threshold:
            covered = False
    return covered, {"subquery_best_scores": scores,
                     "threshold": threshold}


def _merge_results(per_query_results: list[list[dict]],
                   top_n: int) -> list[dict]:
    """Merge per-sub-query result lists, dedupe by chunk_id keeping the
    best score, and return the top ``top_n`` for answer context."""
    best: dict[str, dict] = {}
    for results in per_query_results:
        for res in results:
            key = res.get("chunk_id") or res.get("source_filename") or \
                res.get("chunk_text", "")[:64]
            cur = best.get(key)
            if cur is None or _result_score(res) > _result_score(cur):
                best[key] = res
    merged = sorted(best.values(), key=_result_score, reverse=True)
    return merged[:top_n]


# ── prompts ──────────────────────────────────────────────────────────────────

_ANSWER_SYSTEM = """You are a careful study assistant answering ONLY from \
provided NCERT textbook excerpts. Cite every factual claim with a bracketed \
source of the form [Book Title, p. N] using the page label given for each \
excerpt. If an excerpt mentions a figure (e.g. "Fig. 3.2"), refer to it as \
(see Fig. X.Y, [Book Title, p. N]). If the excerpts do not contain the \
answer, reply exactly: "The NCERT textbooks in this collection do not cover \
this question." Be concise and student-friendly."""

_NO_RETRIEVAL_SYSTEM = """You are a friendly study assistant. The user's \
message does not need textbook retrieval. Reply briefly and helpfully."""

_REWRITE_SYSTEM = """Rewrite the user's question into standalone textbook \
search queries. Resolve pronouns using the conversation context given. \
Output ONLY JSON: {"standalone_queries": ["...", ...]}."""

_REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "standalone_queries": {"type": "array",
                               "items": {"type": "string"}},
    },
    "required": ["standalone_queries"],
}


def _citation_label(res: dict) -> str:
    """'[Book Title, p. N]' style label for one retrieval result."""
    title = (res.get("title") or "").strip()
    label = (res.get("class_label") or "").strip()
    book = title or res.get("source_filename") or "NCERT"
    if label and label.lower() not in book.lower():
        book = f"{label} {book}".strip()
    page = res.get("printed_label")
    if page in (None, ""):
        page = res.get("pdf_idx")
    if page in (None, ""):
        return f"[{book}]"
    return f"[{book}, p. {page}]"


def _format_context(results: list[dict]) -> str:
    blocks = []
    for i, res in enumerate(results, start=1):
        cite = _citation_label(res)
        text = (res.get("chunk_text") or "").strip()
        blocks.append(f"[{i}] {text}\n    Source: {cite}")
    return "\n\n".join(blocks)


def _build_answer_prompt(query: str, context_results: list[dict],
                         history_note: str = "") -> str:
    ctx = _format_context(context_results)
    hist = f"Conversation context:\n{history_note}\n\n" if history_note else ""
    return (
        f"{hist}Textbook excerpts:\n{ctx}\n\n"
        f"Student question: {query}\n\n"
        "Answer using ONLY the excerpts above, with [Book, p. N] citations."
    )


# ── pipeline ─────────────────────────────────────────────────────────────────

class AgentPipeline:
    """Route -> retrieve -> sufficiency-check (<=1 retry) -> grounded answer.

    ``llm`` defaults to ``agent.llm_client``; ``search_fn`` defaults to
    ``rag_pipeline.hybrid_search``. Both are injectable for tests.
    """

    def __init__(self, llm=None, search_fn=None,
                 threshold: float | None = None,
                 max_retries: int = MAX_RETRIES,
                 retrieval_k: int | None = None,
                 context_k: int | None = None):
        if llm is None:
            from . import llm_client as llm
        self.llm = llm
        self.search_fn = search_fn
        self.threshold = float(
            threshold if threshold is not None
            else getattr(config, "AGENT_SUFFICIENCY_THRESHOLD",
                         DEFAULT_SUFFICIENCY_THRESHOLD))
        self.max_retries = int(max_retries)
        self.retrieval_k = int(retrieval_k or getattr(
            config, "AGENT_RETRIEVAL_K", max(config.TOP_K * 2, 10)))
        self.context_k = int(context_k or getattr(
            config, "AGENT_CONTEXT_K", config.TOP_K))

    # -- internals ---------------------------------------------------------

    def _search(self, query: str, filters: dict) -> list[dict]:
        if self.search_fn is not None:
            return list(self.search_fn(query, k=self.retrieval_k,
                                       filters=filters) or [])
        import rag_pipeline
        return list(rag_pipeline.hybrid_search(
            query, k=self.retrieval_k, filters=filters) or [])

    def _retrieve(self, standalone_queries: list[str],
                  filters: dict) -> list[list[dict]]:
        return [self._search(q, filters) for q in standalone_queries]

    def _llm_call_meta(self, trace: dict, result: dict, tag: str,
                       extra: dict | None = None) -> None:
        entry = {
            "tag": tag,
            "backend_used": result.get("backend_used"),
            "model": result.get("model"),
            "tokens": result.get("tokens", {}),
        }
        if extra:
            entry.update(extra)
        trace["llm_calls"].append(entry)
        trace["backend_used"].append(result.get("backend_used"))
        tok = result.get("tokens") or {}
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            trace["tokens"][k] = trace["tokens"].get(k, 0) + \
                int(tok.get(k, 0) or 0)

    def _collect_stream(self, prompt: str, system: str,
                        trace: dict, tag: str,
                        on_delta=None) -> tuple[str, dict]:
        """Consume llm.stream(); return (full_text, done_event).

        Records ``ttft_s`` (request -> first delta) and ``stream_s``
        (total stream wall time) on the llm_calls entry for this tag."""
        import time as _time
        parts: list[str] = []
        done: dict = {}
        stream_t0 = _time.time()
        first_delta_t = None
        for event in self.llm.stream(prompt, system=system,
                                     temperature=0.2,
                                     max_output_tokens=768):
            etype = event.get("type")
            if etype == "delta":
                if first_delta_t is None:
                    first_delta_t = _time.time()
                parts.append(event.get("text", ""))
                if on_delta:
                    on_delta(event.get("text", ""))
            elif etype == "done":
                done = event
        stream_end = _time.time()
        if not done:
            done = {"backend_used": "unknown", "tokens": {}}
        text = "".join(parts) or done.get("text", "")
        extra = {
            "ttft_s": (round(first_delta_t - stream_t0, 3)
                       if first_delta_t is not None else None),
            "stream_s": round(stream_end - stream_t0, 3),
        }
        self._llm_call_meta(trace, done, tag, extra=extra)
        return text, done

    def _rewrite_queries(self, query: str, route_output: dict,
                         memory, trace: dict) -> list[str] | None:
        """One-shot LLM rewrite of standalone queries for the retry."""
        hist = memory.render_history() if memory else ""
        prompt = (
            f"Original question: {query}\n"
            f"Current standalone queries: "
            f"{route_output.get('standalone_queries')}\n"
            f"Conversation context:\n{hist}\n\n"
            "Produce improved standalone search queries."
        )
        try:
            result = self.llm.generate_structured(
                prompt, system=_REWRITE_SYSTEM, schema=_REWRITE_SCHEMA,
                temperature=0.2, max_output_tokens=256)
        except Exception as exc:  # noqa: BLE001
            _warn(f"query rewrite failed: {exc}")
            return None
        self._llm_call_meta(trace, result, "rewrite")
        data = result.get("data") or {}
        qs = data.get("standalone_queries")
        if not isinstance(qs, list):
            return None
        cleaned = [str(q).strip() for q in qs if str(q).strip()]
        return cleaned or None

    # -- public API ----------------------------------------------------------

    def ask(self, query: str, *, profile: dict | None = None,
            memory: router_mod.SessionMemory | None = None,
            on_delta=None) -> dict:
        """Run the full agent loop. Returns {answer, sources, refused,
        retrieved, trace}; ``on_delta(text)`` is called for each streamed
        token when provided. ``retrieved`` is the full merged reranked
        result list (``sources`` is only the context slice fed to the
        answer model)."""
        profile = dict(profile or {})
        memory = memory if memory is not None else router_mod.SessionMemory()

        trace = {
            "router_output": None,
            "filters": [],
            "reranker_scores": [],
            "retries": [],
            "backend_used": [],
            "tokens": {"input_tokens": 0, "output_tokens": 0,
                       "total_tokens": 0},
            "llm_calls": [],
        }

        # 1. ROUTE ---------------------------------------------------------
        route_output = router_mod.route(
            query, memory=memory, profile=profile, llm=self.llm)
        trace["router_output"] = {
            k: route_output.get(k)
            for k in ("needs_retrieval", "standalone_queries",
                      "grade_scope", "subjects")
        }
        self._llm_call_meta(trace, {
            "backend_used": route_output.get("router_backend", "gemini"),
            "tokens": route_output.get("router_tokens", {}),
        }, "route")

        # 2/3. RETRIEVE + SUFFICIENCY (<=1 retry) ---------------------------
        if not route_output.get("needs_retrieval"):
            answer, _done = self._collect_stream(
                query, _NO_RETRIEVAL_SYSTEM, trace, "answer", on_delta)
            memory.add_turn(query, answer)
            return {"answer": answer, "sources": [], "refused": False,
                    "retrieved": [], "trace": trace}

        standalone = list(route_output["standalone_queries"]) or [query]
        scope = route_output.get("grade_scope") or "same"
        filters = build_filters(route_output, profile, grade_scope=scope)
        trace["filters"].append(filters)

        per_query = self._retrieve(standalone, filters)
        sufficient, suff = _is_sufficient(per_query, self.threshold)

        # AT MOST ONE retry: widen grade_scope, else rewrite queries.
        if not sufficient and len(trace["retries"]) < self.max_retries:
            retry = {"attempt": 1}
            if _SCOPE_ORDER.get(scope, 0) < _SCOPE_ORDER["any"]:
                new_scope = _SCOPE_NEXT[scope]
                retry["type"] = "widen_grade_scope"
                retry["from"] = scope
                retry["to"] = new_scope
                scope = new_scope
                filters = build_filters(route_output, profile,
                                        grade_scope=scope)
                trace["filters"].append(filters)
            else:
                new_queries = self._rewrite_queries(
                    query, route_output, memory, trace)
                if new_queries:
                    retry["type"] = "rewrite_queries"
                    retry["from"] = standalone
                    retry["to"] = new_queries
                    standalone = new_queries
                else:
                    retry["type"] = "none"
                    retry["reason"] = "rewrite unavailable"
            trace["retries"].append(retry)
            if retry["type"] != "none":
                per_query = self._retrieve(standalone, filters)
                sufficient, suff = _is_sufficient(per_query,
                                                  self.threshold)
        trace["sufficiency"] = suff

        merged = _merge_results(per_query, self.context_k * 3)
        trace["reranker_scores"] = [
            round(_result_score(r), 4) for r in merged[:10]
        ]

        # 5. REFUSAL ---------------------------------------------------------
        if not sufficient:
            memory.add_turn(query, REFUSAL_ANSWER)
            return {"answer": REFUSAL_ANSWER, "sources": merged,
                    "refused": True, "retrieved": merged, "trace": trace}

        context = merged[:self.context_k]

        # 4. STREAMED GROUNDED ANSWER ----------------------------------------
        hist_note = memory.render_history(max_turns=4) \
            if memory.turns else ""
        prompt = _build_answer_prompt(query, context, hist_note)
        answer, _done = self._collect_stream(
            prompt, _ANSWER_SYSTEM, trace, "answer", on_delta)
        memory.add_turn(query, answer)
        return {"answer": answer, "sources": context, "refused": False,
                "retrieved": merged, "trace": trace}


def ask(query: str, **kwargs) -> dict:
    """Convenience wrapper: one-shot AgentPipeline.ask."""
    return AgentPipeline(**{
        k: v for k, v in kwargs.items()
        if k in ("llm", "search_fn", "threshold", "max_retries",
                 "retrieval_k", "context_k")
    }).ask(query, **{
        k: v for k, v in kwargs.items()
        if k in ("profile", "memory", "on_delta")
    })
