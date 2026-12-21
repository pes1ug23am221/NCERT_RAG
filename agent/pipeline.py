# agent/pipeline.py
"""Milestone 11 agentic RAG pipeline.

Loop implemented by ``AgentPipeline.ask``:

  1. ROUTE      - agent.router.route() (Gemini structured JSON) resolves
                  follow-up pronouns via rolling memory and returns
                  {needs_retrieval, standalone_queries, grade_scope,
                  subjects}. Cheap triggers (follow-up with non-empty
                  SessionMemory + elliptical query, multi-part/comparison,
                  explicit cross-class intent) decide whether the router
                  runs at all; otherwise the M3 fast path answers directly.
  2. CLEANUP    - agent.router.cleanup_search_query() rewrites the raw
                  user message into clean English FAISS+BM25 search terms
                  (strips profile chatter, fixes typos/Hinglish). The
                  ORIGINAL query + student profile still go to the answer
                  generator.
  3. RETRIEVE   - hybrid_search (RRF + TinyBERT reranker + verbatim page
                  expansion), run once per standalone_query. NO TinyBERT
                  ACCEPT/REJECT veto: reranker scores never refuse a query.
                  The only pre-LLM skip fires when BOTH dense cosine
                  similarity and BM25 score are near zero.
  4. ANSWER     - disclose-and-answer grounded generation over a
                  balanced, verbatim page-level context (ANSWER_CONTEXT_K=12
                  slots shared across sub-queries): every supported part is
                  answered with [Book, p. N] citations; textbook formulas
                  are applied to user-supplied numbers with working shown;
                  cross-grade/cross-subject answers add a labeled
                  [Synthesis / Connecting Note]; uncovered questions get an
                  explicit "not covered in the NCERT textbooks" disclosure
                  followed by a labeled [General Knowledge - Not from NCERT
                  Textbooks] fallback.

Soft profile filtering: the student profile (grade/subject/stream) supplies
default filters; router ``subjects`` and ``grade_scope`` override it for
cross-subject / look-ahead queries.

Every call returns a structured ``trace``:
    {path, router_triggers, query_cleanup, router_output, filters,
     reranker_scores, retries, evidence, backend_used, tokens, llm_calls}

All print() output is ASCII-only (Windows cp1252 safety).
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import config

from . import router as router_mod

# Milestone 11: the Milestone-8 TinyBERT ACCEPT/REJECT pooled-evidence veto
# (DEFAULT_ACCEPT_THRESHOLD / DEFAULT_REJECT_THRESHOLD and the canned
# refusal gate) was REMOVED. Reranker logits are unbounded cross-encoder
# scores; using them as a hard veto refused legitimate typos, Hinglish and
# everyday phrasing. The ONLY remaining pre-LLM skip is _near_zero_evidence
# below, which requires BOTH dense cosine AND BM25 scores near zero.
#
# Backward-compat aliases kept for older callers/tests:
REFUSAL_ANSWER = (
    "This topic is not covered in the NCERT textbooks in this collection."
)
# Canonical name for the M11 disclosure line.
DISCLOSURE_ANSWER = REFUSAL_ANSWER

GRADE_MIN, GRADE_MAX = 6, 12

# Explicit class mentions inside a (standalone/cleaned) retrieval query,
# e.g. "photosynthesis Class 10 Science" or "grade 11 bio". When present
# they OVERRIDE the soft grade_scope class filter for that sub-query --
# cross-grade questions name the exact books they want.
_CLASS_MENTION_RE = re.compile(
    r"\b(?:class|grade|std\.?)\s*(\d{1,2})\b", re.IGNORECASE)


def _explicit_classes(query: str) -> list[int]:
    """Sorted unique grades 6-12 explicitly named in ``query``."""
    out: list[int] = []
    for m in _CLASS_MENTION_RE.finditer(query or ""):
        try:
            n = int(m.group(1))
        except ValueError:
            continue
        if GRADE_MIN <= n <= GRADE_MAX and n not in out:
            out.append(n)
    return sorted(out)


def _filters_for_query(base_filters: dict, query: str) -> dict:
    """base_filters plus an explicit-class override when ``query`` names
    one or more NCERT classes."""
    filters = dict(base_filters)
    classes = _explicit_classes(query)
    if classes:
        filters["class"] = classes
    return filters


# NCERT subject/book names that may follow an explicit "Class N" mention in
# a retrieval sub-query ("photosynthesis Class 11 Biology"). These are
# metadata, not content: leaving them in the search string dilutes the
# embedding/BM25 match (verified on eval v2-03 -- "photosynthesis" alone
# surfaces the Calvin-cycle pages that "photosynthesis Class 11 Biology"
# pushed below the context cutoff).
_SCOPE_SUBJECTS = (
    "social science|computer science|physical education|fine arts|"
    "home science|business studies|engineering graphics|"
    "informatics practices|political science|legal studies|"
    "computer applications|mass media|web applications|multimedia|"
    "biotechnology|accountancy|psychology|sociology|geography|history|"
    "civics|economics|biology|physics|chemistry|science|mathematics|"
    "maths|math|english|painting|sculpture|music|dance|theatre|"
    "agriculture|physical science|life science"
)
_SCOPE_STRIP_RE = re.compile(
    rf"\b(?:(?:in|for|of|from)\s+)?(?:class|grade|std\.?)\s*\d{{1,2}}\b"
    rf"(?:\s+(?:of\s+)?(?:{_SCOPE_SUBJECTS})\b)?",
    re.IGNORECASE)
_TRAILING_FILLER_RE = re.compile(
    r"(?:\s+\b(?:and|or|in|of|for|with|on|at|the|a|an|to|vs|versus)\b)"
    r"[\s.,;:]*$", re.IGNORECASE)


def _scope_stripped_query(query: str) -> str:
    """Remove explicit class/grade (+ trailing subject) mentions from a
    retrieval query. The class information is already encoded in the
    filters; keeping the words in the search text only adds noise."""
    text = _SCOPE_STRIP_RE.sub(" ", query or "")
    text = re.sub(r"\s+", " ", text).strip(" ,.;:")
    prev = None
    while prev != text:
        prev = text
        text = _TRAILING_FILLER_RE.sub("", text).strip(" ,.;:")
    return text or str(query or "").strip()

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


# ── Milestone 8 helpers kept for backward compatibility ──────────────────────
#
# _pooled_evidence / _evidence_band were the M8 pooled TinyBERT gating
# primitives. M11 removed the veto that consumed them, but the pure helpers
# are kept so older callers and scripts (tune_m8.py, verify_m8.py) keep
# working. They are NOT used by AgentPipeline.ask anymore.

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


def _result_key(res: dict) -> str:
    return (res.get("chunk_id") or res.get("source_filename")
            or res.get("chunk_text", "")[:64])


def _merge_balanced(per_query_results: list[list[dict]],
                    top_n: int) -> list[dict]:
    """Round-robin merge giving EVERY sub-query balanced slots in the
    answer context.

    Each sub-query's results are already ranked; taking the i-th result of
    every sub-query before the (i+1)-th prevents one strong sub-query from
    starving the others (Milestone 11 generous-context requirement).
    Duplicates across sub-queries keep their first (highest-ranked)
    occurrence.
    """
    seen: set[str] = set()
    queues: list[list[dict]] = []
    for results in per_query_results:
        q: list[dict] = []
        for res in results:
            key = _result_key(res)
            if key in seen:
                continue
            seen.add(key)
            q.append(res)
        queues.append(q)
    out: list[dict] = []
    i = 0
    while len(out) < top_n:
        progressed = False
        for q in queues:
            if i < len(q):
                out.append(q[i])
                progressed = True
                if len(out) >= top_n:
                    break
        if not progressed:
            break
        i += 1
    return out


# ── Milestone 11: near-zero evidence pre-LLM skip ────────────────────────────
#
# The ONLY remaining cheap gate. Fires solely when retrieval produced no
# usable evidence on EITHER channel: the best dense cosine similarity AND
# the best BM25 keyword score are both at/below the configured near-zero
# epsilons. Typos, Hinglish and everyday phrasing still produce moderate
# dense/BM25 scores, so they always reach the answer LLM (which can then
# disclose non-coverage and give a labeled general-knowledge fallback).

def _score_values(results: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in results
            if isinstance(r.get(key), (int, float))
            and not isinstance(r.get(key), bool)]


def _near_zero_evidence(results: list[dict],
                        dense_eps: float | None = None,
                        bm25_eps: float | None = None) -> tuple[bool, dict]:
    """Return ``(skip, info)``: skip=True only when BOTH channels ~0.

    ``results`` empty -> skip (nothing to answer from). When NO result
    carries either score field (e.g. injected test doubles), the evidence
    is undecidable -> do NOT skip; let the answer LLM handle it.
    """
    dense_eps = (config.NEAR_ZERO_DENSE_SCORE if dense_eps is None
                 else float(dense_eps))
    bm25_eps = (config.NEAR_ZERO_BM25_SCORE if bm25_eps is None
                else float(bm25_eps))
    info = {
        "dense_eps": dense_eps, "bm25_eps": bm25_eps,
        "best_dense": None, "best_bm25": None, "n_results": len(results),
    }
    if not results:
        info["reason"] = "no_results"
        return True, info
    dense = _score_values(results, "semantic_score")
    bm25 = _score_values(results, "keyword_score")
    info["best_dense"] = round(max(dense), 4) if dense else None
    info["best_bm25"] = round(max(bm25), 4) if bm25 else None
    if not dense and not bm25:
        info["reason"] = "no_score_fields"
        return False, info
    dense_zero = (not dense) or max(dense) <= dense_eps
    bm25_zero = (not bm25) or max(bm25) <= bm25_eps
    info["reason"] = "both_near_zero" if (dense_zero and bm25_zero) \
        else "evidence_present"
    return bool(dense_zero and bm25_zero), info


# ── Milestone 7: cheap router-trigger detection ──────────────────────────────
#
# The Gemini router costs one extra LLM call, so it runs ONLY when a cheap
# heuristic says the raw query cannot be trusted standalone:
#   (a) follow_up    - SessionMemory non-empty AND the query is short or
#                      elliptical (pronouns / references to prior turns);
#   (b) multi_part   - multiple '?', comparison/difference markers, or an
#                      'and'-joined question;
#   (c) cross_grade  - explicit other-class intent (earlier class,
#                      prerequisite, 'Class N', ...).
# Milestone 11 removed trigger (d) low_confidence: with the TinyBERT veto
# gone there is no score band to escalate on; weak evidence is handled by
# the disclose-and-answer generator instead.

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
    """Cheap pre-retrieval router triggers (follow-up / multi-part /
    cross-grade). Low-confidence escalation was removed in M11."""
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

_ANSWER_SYSTEM = """You are a careful study assistant answering from \
provided NCERT textbook excerpts.

Rules:
- Answer EVERY part of the student's question that is supported by the \
excerpts; if the question has several parts and the excerpts support only \
some of them, answer the supported parts and clearly state which parts \
are not covered.
- Cite every factual claim with a bracketed source of the form \
[Book Title, p. N] using the page label given for each excerpt. If an \
excerpt mentions a figure (e.g. "Fig. 3.2"), refer to it as \
(see Fig. X.Y, [Book Title, p. N]).
- FORMULAS AND NUMBERS: when the excerpts contain a formula, rule or \
worked relation and the student supplies numerical values, APPLY the \
textbook formula to those values. Show the substitution and working \
step by step, then state the result, and cite the formula's source as \
[Book Title, p. N]. If the excerpts give constituent equations (for \
example, a formula in terms of G, M, R alongside g = GM/R^2), derive \
and show the equivalent form asked for and cite both equations.
- PRECISE ATTRIBUTION: attribute each definition, example or fact \
ONLY to the specific item, sector or concept the excerpt attaches it \
to; never move a shared summary statement into a single bullet.
- CROSS-GRADE / CROSS-SUBJECT: when the excerpts come from different \
books, classes or subjects, present the cited facts from each source \
separately first. Then add a short section labelled \
[Synthesis / Connecting Note] explaining how the ideas relate. If the \
excerpts do not explicitly connect the ideas, say so plainly in the note \
instead of inventing a link. When the sources explain the topic at \
different levels of detail, NAME the specific processes, cycles, laws \
or terminology each source actually uses (for example, if one book \
covers the Calvin cycle and another only the overall process, say \
"Calvin cycle" explicitly) instead of only writing "more detail".
- SPECIFIC TERMINOLOGY: when an excerpt names a specific process, cycle, \
law, theorem or technical term, use that exact term in your answer \
rather than a generic paraphrase (e.g. if the text describes the \
Calvin cycle, say "Calvin cycle").
- OUT-OF-CORPUS FALLBACK: if the excerpts do not cover the question (or \
cover only unrelated material), FIRST state exactly: "This topic is not \
covered in the NCERT textbooks in this collection." (do NOT attach \
book citations to that disclosure sentence itself). THEN provide a \
helpful answer under a heading labelled \
[General Knowledge - Not from NCERT Textbooks]. Never present \
non-textbook information as if it came from the books.
- Be concise and student-friendly."""

_NO_RETRIEVAL_SYSTEM = """You are a friendly study assistant. The user's \
message does not need textbook retrieval. Reply briefly and helpfully."""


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


def _profile_line(profile: dict | None) -> str:
    profile = profile or {}
    bits = []
    if profile.get("grade") is not None:
        bits.append(f"class={profile.get('grade')}")
    if profile.get("subject"):
        bits.append(f"subject={profile.get('subject')}")
    if profile.get("stream"):
        bits.append(f"stream={profile.get('stream')}")
    if not bits:
        return ""
    return "Student profile: " + ", ".join(str(b) for b in bits) + "\n\n"


def _build_answer_prompt(query: str, context_results: list[dict],
                         history_note: str = "",
                         profile: dict | None = None) -> str:
    ctx = _format_context(context_results)
    hist = f"Conversation context:\n{history_note}\n\n" if history_note else ""
    prof = _profile_line(profile)
    return (
        f"{prof}{hist}Textbook excerpts:\n{ctx}\n\n"
        f"Student question: {query}\n\n"
        "Answer using ONLY the excerpts above, with [Book, p. N] citations."
    )


# ── Milestone 17: false-disclosure guard ────────────────────────────────────

_DISCLOSURE_GUARD_STOPWORDS = frozenset({
    "what", "when", "where", "which", "whose", "whom", "with", "from",
    "that", "this", "these", "those", "have", "does", "into", "about",
    "explain", "give", "list", "name", "state", "define", "describe",
    "tell", "show", "find", "many", "much", "also", "different", "topic",
    "ncert", "textbook", "textbooks", "class", "grade", "between", "terms",
    "how", "why", "who", "are", "the", "and", "for", "your", "does",
})


def _answer_discloses_not_covered(answer: str) -> bool:
    low = (answer or "").lower()
    return ("not covered in the ncert textbooks" in low
            or "not covered in the provided" in low
            or "not covered in this collection" in low)


def _should_recheck_disclosure(query: str, context: list[dict],
                               answer: str, evidence: dict | None
                               ) -> tuple[bool, dict]:
    """M17: guard against false 'not covered' disclosures when retrieval
    evidence is actually strong and query content terms appear in context."""
    info = {"triggered": False, "matched_terms": [], "reason": None}
    if not _answer_discloses_not_covered(answer):
        info["reason"] = "no_disclosure"
        return False, info
    ev = evidence or {}
    best_dense = ev.get("best_dense")
    best_bm25 = ev.get("best_bm25")
    strong_ev = (
        (isinstance(best_dense, (int, float)) and best_dense >= 0.60)
        or (isinstance(best_bm25, (int, float)) and best_bm25 >= 10.0)
    )
    if not strong_ev:
        info["reason"] = "weak_evidence"
        return False, info
    words = []
    for w in re.findall(r"[a-z0-9]+", (query or "").lower()):
        if len(w) >= 4 and w not in _DISCLOSURE_GUARD_STOPWORDS and w not in words:
            words.append(w)
    if not words:
        info["reason"] = "no_content_terms"
        return False, info
    ctx_text = " ".join(str(c.get("chunk_text", "")) for c in context).lower()
    matched = [w for w in words if w in ctx_text]
    info["matched_terms"] = matched
    needed = 1 if len(words) == 1 else 2
    if len(matched) < needed:
        info["reason"] = "insufficient_term_overlap"
        return False, info
    info["triggered"] = True
    info["reason"] = "strong_evidence_term_overlap"
    return True, info


# ── pipeline ─────────────────────────────────────────────────────────────────

class AgentPipeline:
    """Route -> LLM query cleanup -> retrieve -> disclose-and-answer.

    ``llm`` defaults to ``agent.llm_client``; ``search_fn`` defaults to
    ``rag_pipeline.hybrid_search``. Both are injectable for tests.

    Milestone 11: the ``threshold`` / ``accept_threshold`` /
    ``reject_threshold`` / ``max_retries`` kwargs are still ACCEPTED for
    backward compatibility but are IGNORED -- reranker scores no longer
    gate or refuse anything.
    """

    def __init__(self, llm=None, search_fn=None,
                 threshold: float | None = None,
                 accept_threshold: float | None = None,
                 reject_threshold: float | None = None,
                 max_retries: int | None = None,
                 retrieval_k: int | None = None,
                 context_k: int | None = None,
                 enable_fast_path: bool = True,
                 enable_disclosure_guard: bool = True):
        if llm is None:
            from . import llm_client as llm
        self.llm = llm
        self.search_fn = search_fn
        self.enable_fast_path = bool(enable_fast_path)
        self.enable_disclosure_guard = bool(enable_disclosure_guard)
        # Deprecated M8 kwargs: accepted, ignored (TinyBERT veto removed).
        self.threshold = None
        self.accept_threshold = None
        self.reject_threshold = None
        self.max_retries = 0
        self.retrieval_k = int(retrieval_k or getattr(
            config, "AGENT_RETRIEVAL_K", max(config.TOP_K * 2, 10)))
        self.context_k = int(context_k or getattr(
            config, "ANSWER_CONTEXT_K", config.TOP_K))

    # -- internals ---------------------------------------------------------

    def _search(self, query: str, filters: dict) -> list[dict]:
        if self.search_fn is not None:
            return list(self.search_fn(query, k=self.retrieval_k,
                                       filters=filters) or [])
        import rag_pipeline
        return list(rag_pipeline.hybrid_search(
            query, k=self.retrieval_k, filters=filters) or [])

    def _cleanup_query(self, query: str, trace: dict) -> str:
        """One LLM cleanup pass turning the raw message into clean
        FAISS+BM25 search terms (router_mod.CLEANUP_SYSTEM/SCHEMA).
        Falls back to the raw query on any failure; the original query is
        still used for the answer. The call is recorded in the trace."""
        cleaned = str(query).strip()
        try:
            result = self.llm.generate_structured(
                f"Student message:\n{query}\n\n"
                "Return the retrieval search query JSON object now.",
                system=router_mod.CLEANUP_SYSTEM,
                schema=router_mod.CLEANUP_SCHEMA,
                temperature=0.0, max_output_tokens=128)
            data = result.get("data") or {}
            cand = str(data.get("search_query") or "").strip()
            if cand:
                cleaned = cand
            self._llm_call_meta(trace, result, "cleanup",
                                extra={"search_query": cleaned[:200]})
        except Exception as exc:  # noqa: BLE001 - never break retrieval
            _warn(f"query cleanup failed: {exc}")
            trace["llm_calls"].append({
                "tag": "cleanup", "backend_used": None, "model": None,
                "tokens": {}, "error": str(exc)[:200]})
        trace["query_cleanup"] = {
            "original": query,
            "search_query": cleaned,
            "changed": cleaned != str(query).strip(),
        }
        return cleaned

    def _retrieve(self, standalone_queries: list[str],
                  filters: dict) -> list[list[dict]]:
        # M11: each standalone query may name explicit classes ("Class 10
        # Science"); honour them per sub-query on top of the router filters,
        # and strip those scope words from the search text itself.
        return [self._search(_scope_stripped_query(q),
                             _filters_for_query(filters, q))
                for q in standalone_queries]

    def _route_and_retrieve(self, query: str, profile: dict,
                            memory, trace: dict,
                            spec_results: list[dict] | None = None,
                            spec_filters: dict | None = None,
                            speculate: bool = True,
                            spec_query: str | None = None
                            ) -> tuple[dict, list[str], dict, list[list[dict]] | None]:
        """Run the Gemini router and produce per-query retrieval results.

        Speculative parallel retrieval (Milestone 7): a cleaned-query M3
        search with the fast-path (profile-default) filters is launched in
        a thread CONCURRENTLY with the router call. Its result is reused
        only when the router resolves to exactly ``[raw_query]`` AND the
        router-derived filters match the fast-path filters; otherwise it
        is discarded and retrieval runs normally for the standalone
        queries. ``spec_query`` is the LLM-cleaned retrieval form of the
        raw query (falls back to ``query``).

        ``spec_results``/``spec_filters`` let the caller pass an
        already-computed raw-query retrieval (the fast path ran it before
        deciding to escalate) so no duplicate search is issued.
        ``speculate=False`` disables the parallel raw-query search
        entirely (legacy always-route behaviour).

        Returns ``(route_output, standalone, filters, per_query)`` where
        ``per_query`` is None when ``needs_retrieval`` is False.
        """
        fast_filters = spec_filters if spec_filters is not None else \
            build_filters({}, profile, grade_scope="same")
        spec_query = spec_query or query

        executor = ThreadPoolExecutor(max_workers=2)
        future = None
        if spec_results is None and speculate:
            future = executor.submit(
                self._search, _scope_stripped_query(spec_query),
                _filters_for_query(fast_filters, spec_query))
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
            "model": route_output.get("router_model"),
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
        stream_error: dict | None = None
        stream_t0 = _time.time()
        first_delta_t = None
        # M11: the 12-page verbatim context needs a larger prompt budget
        # than the default 8192 tokens.
        budget = int(getattr(config, "ANSWER_TOKEN_BUDGET", 40000)) \
            if tag == "answer" else None
        stream_kwargs = {"temperature": 0.0, "max_output_tokens": 2048}
        if budget:
            stream_kwargs["token_budget"] = budget
        for event in self.llm.stream(prompt, system=system, **stream_kwargs):
            etype = event.get("type")
            if etype == "delta":
                if first_delta_t is None:
                    first_delta_t = _time.time()
                parts.append(event.get("text", ""))
                if on_delta:
                    on_delta(event.get("text", ""))
            elif etype == "done":
                done = event
            elif etype == "error":
                # M14: never silently drop a stream error (it used to
                # return the partial text as a complete answer).
                stream_error = event
        stream_end = _time.time()
        text = "".join(parts) or (done or {}).get("text", "")
        finish = (done or {}).get("finish_reason")
        problem = None
        if stream_error is not None:
            problem = f"stream error: {stream_error.get('error')}"
        elif not done:
            problem = "stream ended without a done event"
        elif finish and finish != "STOP":
            problem = f"finishReason={finish}"
        extra = {
            "ttft_s": (round(first_delta_t - stream_t0, 3)
                       if first_delta_t is not None else None),
            "stream_s": round(stream_end - stream_t0, 3),
            "finish_reason": finish,
        }
        if problem is not None:
            text, done = self._recover_answer(
                prompt, system, stream_kwargs, problem, finish,
                had_text=bool(parts), on_delta=on_delta)
            extra["stream_problem"] = problem
            extra["retried"] = True
            extra["finish_reason"] = done.get("finish_reason")
        if not done:
            done = {"backend_used": "unknown", "tokens": {}}
        self._llm_call_meta(trace, done, tag, extra=extra)
        return text, done

    def _recover_answer(self, prompt: str, system: str, stream_kwargs: dict,
                        problem: str, finish, *, had_text: bool,
                        on_delta=None) -> tuple[str, dict]:
        """M14: regenerate an interrupted/truncated answer ONCE with a
        buffered (non-streamed) Gemini call. Raises RuntimeError when the
        retry also fails -- a half answer is never returned as complete."""
        gen = getattr(self.llm, "generate", None)
        if gen is None:
            raise RuntimeError(f"answer generation failed ({problem}); "
                               "no buffered retry available")
        kwargs = dict(stream_kwargs)
        if finish == "MAX_TOKENS":
            kwargs["max_output_tokens"] = int(
                kwargs.get("max_output_tokens", 2048)) * 2
        print(f"  [answer] {problem} -> regenerating (buffered)", flush=True)
        try:
            res = gen(prompt, system=system, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"answer generation failed ({problem}); retry failed: "
                f"{exc}") from exc
        text = (res.get("text") or "").strip()
        if not text:
            raise RuntimeError(
                f"answer generation failed ({problem}); empty retry")
        if on_delta:
            if had_text:
                on_delta("\n\n[connection interrupted - full answer below]\n\n")
            on_delta(text)
        done = {
            "type": "done", "text": text,
            "backend_used": res.get("backend_used"),
            "model": res.get("model"),
            "tokens": res.get("tokens", {}),
            "finish_reason": res.get("finish_reason"),
        }
        return text, done

    # -- public API ----------------------------------------------------------

    def _maybe_recheck_disclosure(self, query: str, context: list[dict],
                                  prompt: str, answer: str, trace: dict,
                                  on_delta=None) -> str:
        """M17: re-ask ONCE when strong retrieval evidence contradicts a
        'not covered' disclosure."""
        if not self.enable_disclosure_guard:
            return answer
        fire, info = _should_recheck_disclosure(
            query, context, answer, trace.get("evidence"))
        if fire:
            recheck_prompt = (
                prompt
                + "\n\nIMPORTANT RE-CHECK: You previously stated this topic "
                "is not covered, but strong keyword matches "
                f"({', '.join(info['matched_terms'][:6])}) appear inside the "
                "provided excerpts. Re-read EVERY excerpt carefully "
                "(including tables, summaries, and equations split across "
                "lines). If the excerpts answer the question directly OR "
                "allow deriving an equivalent formula from constituent "
                "relations, answer using [Book Title, p. N] citations "
                "instead. Repeat the 'not covered' disclosure ONLY if the "
                "topic is genuinely absent from all excerpts."
            )
            print(f"  [guard] re-checking disclosure "
                  f"(matched={info['matched_terms'][:5]})", flush=True)
            try:
                re_ans, _re_done = self._collect_stream(
                    recheck_prompt, _ANSWER_SYSTEM, trace,
                    "answer_recheck", on_delta=None)
            except Exception as exc:  # noqa: BLE001
                info["error"] = str(exc)[:160]
                re_ans = ""
            if re_ans.strip():
                confirmed = _answer_discloses_not_covered(re_ans)
                info["confirmed_disclosure"] = confirmed
                answer = re_ans
                if on_delta and not confirmed:
                    on_delta("\n\n[corrected after re-check]\n\n" + answer)
        trace["disclosure_guard"] = info
        return answer

    def ask(self, query: str, *, profile: dict | None = None,
            memory: router_mod.SessionMemory | None = None,
            on_delta=None) -> dict:
        """Run the full agent loop. Returns {answer, sources, refused,
        retrieved, trace}; ``on_delta(text)`` is called for each streamed
        token when provided. ``retrieved`` is the merged reranked result
        list used for hit metrics; ``sources`` is the balanced context
        slice actually fed to the answer model."""
        profile = dict(profile or {})
        memory = memory if memory is not None else router_mod.SessionMemory()

        trace = {
            "path": None,             # "fast" | "router"
            "router_triggers": [],
            "speculative_reused": False,
            "query_cleanup": None,
            "router_output": None,
            "filters": [],
            "reranker_scores": [],
            "retries": [],           # always empty in M11 (no retry loop)
            "evidence": None,
            "backend_used": [],
            "tokens": {"input_tokens": 0, "output_tokens": 0,
                       "total_tokens": 0},
            "llm_calls": [],
        }

        # ── Milestone 7/11: M3 fast path is the DEFAULT ───────────────────
        # Cheap conversational bypass: greetings never touch retrieval.
        triggers = _router_triggers(query, memory) \
            if self.enable_fast_path else []
        trace["router_triggers"] = list(triggers)

        if self.enable_fast_path and not triggers and _is_conversational(query):
            trace["path"] = "fast"
            answer, _done = self._collect_stream(
                query, _NO_RETRIEVAL_SYSTEM, trace, "answer", on_delta)
            memory.add_turn(query, answer)
            return {"answer": answer, "sources": [], "refused": False,
                    "retrieved": [], "trace": trace}

        # ── Milestone 11: LLM query cleanup for FAISS + BM25 retrieval ────
        # One lightweight structured call turns the raw message (profile
        # chatter, typos, Hinglish) into clean search terms. Used for the
        # fast-path search, the speculative router-path search, and as the
        # fallback standalone query. The ORIGINAL query still goes to the
        # answer generator.
        clean_query = self._cleanup_query(query, trace)

        if self.enable_fast_path and not triggers:
            # M3 fast path: cleaned query -> hybrid_search (RRF + TinyBERT
            # reranker + verbatim page expansion) with profile-default
            # filters (own class/subject, scope "same").
            fast_filters = build_filters({}, profile, grade_scope="same")
            # M11: an explicit "Class N" in the cleaned query overrides the
            # profile-default class filter for this retrieval.
            eff_filters = _filters_for_query(fast_filters, clean_query)
            trace["filters"].append(eff_filters)
            results = self._search(_scope_stripped_query(clean_query),
                                   eff_filters)
            trace["path"] = "fast"
            trace["reranker_scores"] = [
                round(_result_score(r), 4) for r in results[:10]
            ]

            # M11 near-zero skip: the ONLY pre-answer-LLM gate. Fires only
            # when BOTH dense cosine and BM25 are ~0 (or nothing retrieved).
            skip, ev = _near_zero_evidence(results)
            trace["evidence"] = ev
            if skip:
                memory.add_turn(query, DISCLOSURE_ANSWER)
                return {"answer": DISCLOSURE_ANSWER, "sources": results,
                        "refused": True, "retrieved": results,
                        "trace": trace}

            # Confident or not -- ALWAYS answer via the disclose-and-answer
            # generator. No TinyBERT veto, no sufficiency check, no retry.
            context = results[:self.context_k]
            hist_note = memory.render_history(max_turns=4) \
                if memory.turns else ""
            prompt = _build_answer_prompt(query, context, hist_note,
                                          profile=profile)
            answer, _done = self._collect_stream(
                prompt, _ANSWER_SYSTEM, trace, "answer", on_delta)
            answer = self._maybe_recheck_disclosure(
                query, context, prompt, answer, trace, on_delta=on_delta)
            memory.add_turn(query, answer)
            return {"answer": answer, "sources": context,
                    "refused": False, "retrieved": results,
                    "trace": trace}

        # ── Router path (triggered or fast_path disabled) ────────────────
        trace["path"] = "router"
        (route_output, standalone, filters, per_query) = \
            self._route_and_retrieve(
                query, profile, memory, trace,
                spec_query=clean_query,
                speculate=self.enable_fast_path)

        # 2. NO-RETRIEVAL conversational answer ---------------------------
        if per_query is None:
            answer, _done = self._collect_stream(
                query, _NO_RETRIEVAL_SYSTEM, trace, "answer", on_delta)
            memory.add_turn(query, answer)
            return {"answer": answer, "sources": [], "refused": False,
                    "retrieved": [], "trace": trace}

        # 3. RETRIEVE (once; no retry, no TinyBERT gate) -------------------
        merged = _merge_results(per_query, self.context_k * 3)
        trace["reranker_scores"] = [
            round(_result_score(r), 4) for r in merged[:10]
        ]

        # M11 near-zero skip across the pooled retrieval.
        skip, ev = _near_zero_evidence(merged)
        trace["evidence"] = ev
        if skip:
            memory.add_turn(query, DISCLOSURE_ANSWER)
            return {"answer": DISCLOSURE_ANSWER, "sources": merged,
                    "refused": True, "retrieved": merged, "trace": trace}

        # Balanced context: every sub-query gets slots (M11 generous
        # context), deduped, up to ANSWER_CONTEXT_K verbatim pages.
        context = _merge_balanced(per_query, self.context_k)

        # 4. STREAMED DISCLOSE-AND-ANSWER GENERATION ------------------------
        hist_note = memory.render_history(max_turns=4) \
            if memory.turns else ""
        prompt = _build_answer_prompt(query, context, hist_note,
                                      profile=profile)
        answer, _done = self._collect_stream(
            prompt, _ANSWER_SYSTEM, trace, "answer", on_delta)
        answer = self._maybe_recheck_disclosure(
            query, context, prompt, answer, trace, on_delta=on_delta)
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
