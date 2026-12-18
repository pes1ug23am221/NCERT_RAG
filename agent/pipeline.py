# agent/pipeline.py
"""Milestone 4b agentic RAG pipeline.

Loop implemented by ``AgentPipeline.ask``:

  1. ROUTE      - agent.router.route() (Gemini structured JSON) resolves
                  follow-up pronouns via rolling memory and returns
                  {needs_retrieval, standalone_queries, grade_scope,
                  subjects}.
  2. RETRIEVE   - filtered hybrid_search + Milestone-3 reranker/raw-page
                  expansion, run once per standalone_query.
  3. SUFFICIENCY- POOLED evidence gate (Milestone 8): the max reranker
                  score across ALL retrieved chunks from ALL sub-queries
                  is compared against ACCEPT_THRESHOLD / REJECT_THRESHOLD
                  (calibrated on eval_tune_v2.json via ROC). Scores below
                  REJECT_THRESHOLD allow AT MOST ONE retry (widen
                  grade_scope or rewrite queries); the borderline band
                  [REJECT, ACCEPT) triggers a single Gemini sufficiency
                  check. Below REJECT after the retry, or a negative
                  sufficiency check -> strict refusal.
  4. ANSWER     - partial-answer grounded generation: every question part
                  supported by the excerpts is answered with [Book, p. N]
                  citations; unsupported parts (or ideas the books do not
                  explicitly connect) are stated plainly. Figure references
                  ("Fig. X.Y") are surfaced when present.
  5. REFUSAL    - strict canned refusal ONLY when pooled evidence is below
                  REJECT_THRESHOLD after the single retry, or when the
                  borderline Gemini check confirms zero relevant evidence.

Soft profile filtering: the student profile (grade/subject/stream) supplies
default filters; router ``subjects`` and ``grade_scope`` override it for
cross-subject / look-ahead queries.

Every call returns a structured ``trace``:
    {router_output, filters, reranker_scores, retries, backend_used,
     tokens, llm_calls}

All print() output is ASCII-only (Windows cp1252 safety).
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import config

from . import router as router_mod

# Tuned on eval_tune.json ONLY (see GATE_REPORT.md / scripts/verify_m4b.py
# and eval_tune_m4b_thresholds.json). Cross-encoder scores are unbounded
# logits, so the floor is negative. Milestone 8 supersedes this single
# floor with the pooled ACCEPT/REJECT pair below (kept for backward
# compatibility with the ``threshold`` constructor kwarg).
DEFAULT_SUFFICIENCY_THRESHOLD = -1.65

# Milestone 8 pooled-gating thresholds. Calibrated on eval_tune_v2.json
# via ROC (see scripts/tune_m8.py -> tuning_roc_m8.md). Scores are pooled
# max reranker logits across all sub-queries:
#   >= ACCEPT            -> sufficient, answer
#   [REJECT, ACCEPT)     -> borderline, one Gemini sufficiency check
#   <  REJECT            -> insufficient (one retry, then refuse)
# Defaults mirror config.AGENT_ACCEPT_THRESHOLD / AGENT_REJECT_THRESHOLD
# (calibrated on eval_tune_v2.json via ROC, see tuning_roc_m8.md).
DEFAULT_ACCEPT_THRESHOLD = -1.6397
DEFAULT_REJECT_THRESHOLD = -6.3698
MAX_RETRIES = 1

# Milestone 7 fast path: M3 retrieval (hybrid_search + TinyBERT reranker +
# verbatim page expansion) on the RAW query + a single streamed generation
# is the default. The Gemini router is invoked only when one of the cheap
# triggers below fires, or when fast-path retrieval confidence is low.
#
# Cheap score gate: when the best reranker score is below REJECT_THRESHOLD
# the query is refused without any LLM call; when it is in the borderline
# band [REJECT, ACCEPT) the router gets a chance to widen scope / rewrite
# queries (and the router path then runs the Gemini sufficiency check).
FAST_REFUSAL_MARGIN = 1.0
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
    """LEGACY per-sub-query coverage check (pre-Milestone-8).

    Kept for backward compatibility; ``AgentPipeline.ask`` now uses
    ``_pooled_evidence`` + ``_evidence_band`` instead."""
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


# ── Milestone 8: pooled evidence gating ──────────────────────────────────────
#
# The M4b gate required EVERY sub-query to clear a single score floor,
# which over-refused multi-part / cross-grade questions (one weak
# sub-query sank the whole query). M8 pools the reranker scores of ALL
# retrieved chunks across ALL sub-queries and thresholds the pooled max:
#
#   pooled_max >= ACCEPT_THRESHOLD          -> accept, answer
#   REJECT_THRESHOLD <= pooled_max < ACCEPT -> borderline: ONE Gemini
#                                              sufficiency check decides
#   pooled_max <  REJECT_THRESHOLD          -> reject (one retry, then
#                                              canned refusal)


def _pooled_evidence(per_query_results: list[list[dict]],
                     top_k: int = 5) -> dict:
    """Pool reranker scores across every sub-query's result list.

    Returns the max score (primary gate signal), the mean of the top-``k``
    scores, per-sub-query best scores, and the total chunk count."""
    subquery_best = []
    all_scores = []
    for results in per_query_results:
        scores = [_result_score(r) for r in results]
        subquery_best.append(round(max(scores), 4) if scores else None)
        all_scores.extend(scores)
    all_scores.sort(reverse=True)
    top = all_scores[:top_k]
    return {
        "max": round(all_scores[0], 4) if all_scores else None,
        "topk_mean": round(sum(top) / len(top), 4) if top else None,
        "top_k": top_k,
        "n_results": len(all_scores),
        "subquery_best_scores": subquery_best,
    }


def _evidence_band(pooled_max: float | None,
                   accept: float, reject: float) -> str:
    """Map a pooled max score to 'accept' | 'borderline' | 'reject'."""
    if pooled_max is None:
        return "reject"
    if pooled_max >= accept:
        return "accept"
    if pooled_max < reject:
        return "reject"
    return "borderline"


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


# ── Milestone 7: cheap router-trigger detection ──────────────────────────────
#
# The Gemini router costs one extra LLM call, so it runs ONLY when a cheap
# heuristic says the raw query cannot be trusted standalone:
#   (a) follow_up    - SessionMemory non-empty AND the query is short or
#                      elliptical (pronouns / references to prior turns);
#   (b) multi_part   - multiple '?', comparison/difference markers, or an
#                      'and'-joined question;
#   (c) cross_grade  - explicit other-class intent (earlier class,
#                      prerequisite, 'Class N', ...);
#   (d) low_confidence - added later, AFTER fast-path retrieval, when the
#                      best reranker score is below the sufficiency
#                      threshold (but not far enough below to refuse).

_CONVERSATIONAL_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|yo|thanks?|thank\s+you|bye+|good\s+"
    r"(morning|afternoon|evening|night)|how\s+are\s+you|"
    r"what\s+can\s+you\s+do|who\s+are\s+you)\b[\s.!?]*$",
    re.IGNORECASE)

_MULTIPART_RE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|differ|differs|difference|"
    r"both)\b", re.IGNORECASE)

_CROSS_GRADE_RE = re.compile(
    r"\b(earlier\s+class|previous\s+class|prerequisite|foundational|"
    r"class\s*\d{1,2}|grade\s*\d{1,2}|std\.?\s*\d{1,2})\b",
    re.IGNORECASE)

_FOLLOWUP_RE = re.compile(
    r"\b(it|its|that|this|these|those|they|them|same|previous|earlier|"
    r"above|discussed|also|too|what\s+about|how\s+about)\b",
    re.IGNORECASE)


def _is_conversational(query: str) -> bool:
    """Cheap greeting/chitchat check so 'hi' never hits retrieval."""
    q = query.strip()
    return len(q.split()) <= 8 and bool(_CONVERSATIONAL_RE.match(q))


def _is_multipart(query: str) -> bool:
    q = query.strip()
    if q.count("?") >= 2:
        return True
    if _MULTIPART_RE.search(q):
        return True
    # 'X and Y?' style compound questions.
    return "?" in q and re.search(r"\band\b", q, re.IGNORECASE) is not None


def _is_cross_grade(query: str) -> bool:
    return _CROSS_GRADE_RE.search(query) is not None


def _is_elliptical_followup(query: str) -> bool:
    """Short query (<=8 words) or one full of pronouns/references."""
    q = query.strip()
    return len(q.split()) <= 8 or _FOLLOWUP_RE.search(q) is not None


def _router_triggers(query: str,
                     memory: "router_mod.SessionMemory | None") -> list[str]:
    """Cheap pre-retrieval router triggers (conditions a-c). Condition (d),
    low fast-path retrieval confidence, is decided after retrieval."""
    triggers: list[str] = []
    memory_active = bool(memory is not None and
                         (memory.turns or memory.summary))
    if memory_active and _is_elliptical_followup(query):
        triggers.append("follow_up")
    if _is_multipart(query):
        triggers.append("multi_part")
    if _is_cross_grade(query):
        triggers.append("cross_grade")
    return triggers


def _best_score(results: list[dict]) -> float:
    """Best reranker/score across results; -inf for an empty list."""
    if not results:
        return float("-inf")
    return max((_result_score(r) for r in results), default=0.0)


def _filters_match(a: dict, b: dict) -> bool:
    """Filter-dict equality treating list values as unordered sets."""
    if set(a.keys()) != set(b.keys()):
        return False
    for key in a:
        va, vb = a[key], b[key]
        if isinstance(va, list) and isinstance(vb, list):
            if {str(x) for x in va} != {str(x) for x in vb}:
                return False
        elif va != vb:
            return False
    return True


# ── prompts ──────────────────────────────────────────────────────────────────

_ANSWER_SYSTEM = """You are a careful study assistant answering ONLY from \
provided NCERT textbook excerpts. Answer EVERY part of the student's \
question that is supported by the excerpts; if the question has several \
parts and the excerpts support only some of them, answer the supported \
parts and clearly state which parts are not covered. If the excerpts \
discuss two ideas but do not explicitly connect them, say so plainly and \
present what each excerpt says separately instead of inventing a link. \
Cite every factual claim with a bracketed source of the form \
[Book Title, p. N] using the page label given for each excerpt. If an \
excerpt mentions a figure (e.g. "Fig. 3.2"), refer to it as \
(see Fig. X.Y, [Book Title, p. N]). If the excerpts contain no relevant \
information at all, reply exactly: "The NCERT textbooks in this \
collection do not cover this question." Be concise and student-friendly."""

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

# Milestone 8: single borderline-band sufficiency check (one Gemini
# structured call, no retry loop).
_SUFFICIENCY_SYSTEM = """You are the sufficiency gate of an NCERT textbook \
RAG system. Given a student question and the retrieved textbook excerpts, \
decide whether the excerpts contain enough relevant information to answer \
AT LEAST PART of the question. Partial coverage counts as sufficient -- \
the answer stage will handle unsupported parts separately. Reply with \
sufficient=false ONLY when the excerpts are clearly irrelevant or \
contain zero usable information for the question."""

_SUFFICIENCY_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["sufficient", "reason"],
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
                 accept_threshold: float | None = None,
                 reject_threshold: float | None = None,
                 max_retries: int = MAX_RETRIES,
                 retrieval_k: int | None = None,
                 context_k: int | None = None,
                 enable_fast_path: bool = True):
        if llm is None:
            from . import llm_client as llm
        self.llm = llm
        self.search_fn = search_fn
        self.enable_fast_path = bool(enable_fast_path)
        # Milestone 8: pooled gating needs an ACCEPT/REJECT pair.
        # ``threshold`` is the legacy single-floor kwarg: it maps onto
        # accept_threshold, and reject defaults to threshold -
        # FAST_REFUSAL_MARGIN so pre-M8 callers keep a 1.0-wide borderline
        # band identical to the old fast-path grey zone.
        cfg_accept = getattr(config, "AGENT_ACCEPT_THRESHOLD",
                             DEFAULT_ACCEPT_THRESHOLD)
        cfg_reject = getattr(config, "AGENT_REJECT_THRESHOLD",
                             DEFAULT_REJECT_THRESHOLD)
        if accept_threshold is not None:
            self.accept_threshold = float(accept_threshold)
        elif threshold is not None:
            self.accept_threshold = float(threshold)
        else:
            self.accept_threshold = float(cfg_accept)
        if reject_threshold is not None:
            self.reject_threshold = float(reject_threshold)
        elif threshold is not None:
            self.reject_threshold = self.accept_threshold - FAST_REFUSAL_MARGIN
        else:
            self.reject_threshold = float(cfg_reject)
        # Backward-compatible alias used by older traces/callers.
        self.threshold = self.accept_threshold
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

    def _route_and_retrieve(self, query: str, profile: dict,
                            memory, trace: dict,
                            spec_results: list[dict] | None = None,
                            spec_filters: dict | None = None,
                            speculate: bool = True
                            ) -> tuple[dict, list[str], dict, list[list[dict]] | None]:
        """Run the Gemini router and produce per-query retrieval results.

        Speculative parallel retrieval (Milestone 7): a raw-query M3 search
        with the fast-path (profile-default) filters is launched in a thread
        CONCURRENTLY with the router call. Its result is reused only when the
        router resolves to exactly ``[raw_query]`` AND the router-derived
        filters match the fast-path filters; otherwise it is discarded and
        retrieval runs normally for the standalone queries.

        ``spec_results``/``spec_filters`` let the caller pass an
        already-computed raw-query retrieval (the fast path ran it before
        deciding confidence was low) so no duplicate search is issued.
        ``speculate=False`` disables the parallel raw-query search
        entirely (legacy always-route behaviour).

        Returns ``(route_output, standalone, filters, per_query)`` where
        ``per_query`` is None when ``needs_retrieval`` is False.
        """
        fast_filters = spec_filters if spec_filters is not None else \
            build_filters({}, profile, grade_scope="same")

        executor = ThreadPoolExecutor(max_workers=2)
        future = None
        if spec_results is None and speculate:
            future = executor.submit(self._search, query, fast_filters)
        try:
            route_output = router_mod.route(
                query, memory=memory, profile=profile, llm=self.llm)
        finally:
            executor.shutdown(wait=True)
        if future is not None:
            spec_results = future.result()

        trace["router_output"] = {
            k: route_output.get(k)
            for k in ("needs_retrieval", "standalone_queries",
                      "grade_scope", "subjects")
        }
        self._llm_call_meta(trace, {
            "backend_used": route_output.get("router_backend", "gemini"),
            "tokens": route_output.get("router_tokens", {}),
        }, "route")

        if not route_output.get("needs_retrieval"):
            trace["speculative_reused"] = False
            return route_output, [], {}, None

        standalone = list(route_output["standalone_queries"]) or [query]
        scope = route_output.get("grade_scope") or "same"
        filters = build_filters(route_output, profile, grade_scope=scope)
        trace["filters"].append(filters)

        if (spec_results is not None
                and speculate
                and [str(q).strip() for q in standalone]
                == [query.strip()]
                and _filters_match(filters, fast_filters)):
            trace["speculative_reused"] = True
            return route_output, standalone, filters, [list(spec_results)]

        trace["speculative_reused"] = False
        return route_output, standalone, filters, \
            self._retrieve(standalone, filters)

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

    def _gemini_sufficiency_check(self, query: str,
                                  context_results: list[dict],
                                  trace: dict) -> bool:
        """Single borderline-band check: does Gemini judge the retrieved
        excerpts sufficient to answer at least part of ``query``?

        Exactly ONE structured LLM call (tag "sufficiency"). Returns True
        only on an explicit ``sufficient=true``; parse/transport failures
        are treated as insufficient (conservative: avoids hallucinated
        answers on weak evidence) and recorded in the trace.
        """
        ctx = _format_context(context_results[:self.context_k])
        prompt = (
            f"Student question: {query}\n\n"
            f"Textbook excerpts:\n{ctx}\n\n"
            "Do these excerpts contain enough relevant information to "
            "answer at least part of the question?")
        try:
            result = self.llm.generate_structured(
                prompt, system=_SUFFICIENCY_SYSTEM, schema=_SUFFICIENCY_SCHEMA,
                temperature=0.1, max_output_tokens=256)
        except Exception as exc:  # noqa: BLE001
            _warn(f"sufficiency check failed: {exc}")
            trace["llm_calls"].append({
                "tag": "sufficiency", "backend_used": None,
                "model": None, "tokens": {},
                "error": str(exc)[:200]})
            return False
        self._llm_call_meta(trace, result, "sufficiency")
        data = result.get("data") or {}
        sufficient = bool(data.get("sufficient"))
        trace["sufficiency_llm"] = {
            "sufficient": sufficient,
            "reason": str(data.get("reason", ""))[:200],
        }
        return sufficient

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
            "path": None,             # "fast" | "router"
            "router_triggers": [],
            "speculative_reused": False,
            "router_output": None,
            "filters": [],
            "reranker_scores": [],
            "retries": [],
            "backend_used": [],
            "tokens": {"input_tokens": 0, "output_tokens": 0,
                       "total_tokens": 0},
            "llm_calls": [],
        }

        # ── Milestone 7: M3 fast path is the DEFAULT ──────────────────────
        # Cheap conversational bypass: greetings never touch retrieval.
        triggers = _router_triggers(query, memory) \
            if self.enable_fast_path else []
        trace["router_triggers"] = list(triggers)

        spec_results = spec_filters = None
        if self.enable_fast_path and not triggers:
            if _is_conversational(query):
                trace["path"] = "fast"
                answer, _done = self._collect_stream(
                    query, _NO_RETRIEVAL_SYSTEM, trace, "answer", on_delta)
                memory.add_turn(query, answer)
                return {"answer": answer, "sources": [], "refused": False,
                        "retrieved": [], "trace": trace}

            # M3 fast path: raw query -> hybrid_search (RRF + TinyBERT
            # reranker + verbatim page expansion) with profile-default
            # filters (own class/subject, scope "same").
            fast_filters = build_filters({}, profile, grade_scope="same")
            trace["filters"].append(fast_filters)
            results = self._search(query, fast_filters)
            best = _best_score(results)
            trace["path"] = "fast"
            trace["reranker_scores"] = [
                round(_result_score(r), 4) for r in results[:10]
            ]
            trace["sufficiency"] = {
                "fast_path_best_score": (round(best, 4)
                                         if best != float("-inf") else None),
                "accept_threshold": self.accept_threshold,
                "reject_threshold": self.reject_threshold,
                "threshold": self.threshold,   # legacy alias
                "refusal_floor": self.reject_threshold,
            }

            # Cheap pooled-score gate (Milestone 8): below REJECT -> refuse
            # with ZERO LLM calls; in the borderline band -> escalate to
            # the router (which runs the Gemini sufficiency check).
            if best < self.reject_threshold:
                memory.add_turn(query, REFUSAL_ANSWER)
                return {"answer": REFUSAL_ANSWER, "sources": results,
                        "refused": True, "retrieved": results,
                        "trace": trace}

            # Confident retrieval -> ONE streamed grounded generation.
            if best >= self.accept_threshold:
                context = results[:self.context_k]
                hist_note = memory.render_history(max_turns=4) \
                    if memory.turns else ""
                prompt = _build_answer_prompt(query, context, hist_note)
                answer, _done = self._collect_stream(
                    prompt, _ANSWER_SYSTEM, trace, "answer", on_delta)
                memory.add_turn(query, answer)
                return {"answer": answer, "sources": context,
                        "refused": False, "retrieved": results,
                        "trace": trace}

            # (d) Low fast-path retrieval confidence -> escalate to the
            # router, REUSING the retrieval we just ran as the speculative
            # result (same raw query + same filters).
            triggers.append("low_confidence")
            trace["router_triggers"] = list(triggers)
            spec_results, spec_filters = results, fast_filters

        # ── Router path (triggered or fast_path disabled) ────────────────
        trace["path"] = "router"
        (route_output, standalone, filters, per_query) = \
            self._route_and_retrieve(
                query, profile, memory, trace,
                spec_results=spec_results, spec_filters=spec_filters,
                speculate=self.enable_fast_path)

        # 2. NO-RETRIEVAL conversational answer ---------------------------
        if per_query is None:
            answer, _done = self._collect_stream(
                query, _NO_RETRIEVAL_SYSTEM, trace, "answer", on_delta)
            memory.add_turn(query, answer)
            return {"answer": answer, "sources": [], "refused": False,
                    "retrieved": [], "trace": trace}

        # 3. RETRIEVE + POOLED SUFFICIENCY GATE (<=1 retry) ---------------
        scope = route_output.get("grade_scope") or "same"

        def _gate(pq):
            ev = _pooled_evidence(pq)
            b = _evidence_band(ev["max"], self.accept_threshold,
                               self.reject_threshold)
            return b, {"pooled": ev, "band": b,
                       "accept_threshold": self.accept_threshold,
                       "reject_threshold": self.reject_threshold}

        band, suff = _gate(per_query)

        # AT MOST ONE retry, and only when pooled evidence is clearly
        # insufficient (below REJECT). Borderline evidence skips the retry
        # and goes straight to the single Gemini sufficiency check.
        if band == "reject" and len(trace["retries"]) < self.max_retries:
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
                band, suff = _gate(per_query)

        # Borderline band -> ONE Gemini sufficiency check on the merged
        # top context. Accept -> partial-answer synthesis; reject -> the
        # canned refusal below.
        sufficient = band == "accept"
        if band == "borderline":
            prelim = _merge_results(per_query, self.context_k * 3)
            sufficient = self._gemini_sufficiency_check(
                query, prelim[:self.context_k], trace)
            suff["llm_sufficient"] = sufficient
            suff["band"] = "borderline->" + ("accept" if sufficient
                                             else "reject")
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
        if k in ("llm", "search_fn", "threshold", "accept_threshold",
                 "reject_threshold", "max_retries",
                 "retrieval_k", "context_k", "enable_fast_path")
    }).ask(query, **{
        k: v for k, v in kwargs.items()
        if k in ("profile", "memory", "on_delta")
    })
