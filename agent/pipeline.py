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

# ── Milestone 19: 2-pass Draft-and-Verify prompts (no low-friction bailout) ──

_NOT_FOUND_SENTINEL = "NOT_FOUND_IN_EXCERPTS"

_STRICT_TEXTBOOK_SYSTEM = """You are an expert NCERT study assistant \
answering STRICTLY from the provided textbook excerpts.

Rules:
- Answer EVERY part of the student's question that is supported by the \
excerpts.
- PDF EXTRACTION AWARENESS: The excerpts come from PDF text extraction, \
where fractions (e.g. 1/v + 1/u = 1/f), square roots (e.g. sqrt(2gR)), \
subscripts/superscripts, and Greek symbols (Delta G, Delta S, lambda) may \
be split across lines, missing radical symbols, or replaced with '?' or \
letters. ALWAYS carefully decode garbled math and DERIVE equivalent forms \
when constituent relations appear in the excerpts (for example, if an \
excerpt gives 1/2 m v^2 = GmM/R and g = GM/R^2, derive v_e = sqrt(2gR) \
and cite both equations).
- FORMULAS AND NUMBERS: When the student gives numerical values, apply the \
textbook formula step by step with unit conversions, show all working, \
state the final numerical result clearly, and cite [Book Title, p. N].
- SPECIFIC TERMINOLOGY & QUANTITATIVE DEFINITIONS: Always include exact \
NCERT technical terms, named laws, ratios, equations, and definitions \
present in the excerpts (for example, "drift velocity", "promoter", \
"ratio of percentage change in quantity demanded to percentage change in \
price", "Calvin cycle") rather than vague paraphrases.
- PRECISE ATTRIBUTION: Attribute each definition, example, or fact ONLY \
to the specific item, sector, or concept the excerpt attaches it to.
- CROSS-GRADE / CROSS-SUBJECT: Present cited facts from each book clearly, \
then add a brief [Synthesis / Connecting Note] explaining how they connect.
- CITATIONS: Cite every factual claim as [Book Title, p. N] using the page \
label given for each excerpt.
- NAMED-BOOK DISCLOSURE: If the student explicitly asks for a specific \
named textbook, chapter, or edition (e.g. "Hindi Sparsh" or "Class 8 \
Sanskrit") that is NOT among the retrieved sources, explicitly state that \
the requested book is not in this collection before sharing any related \
material from other books.
- ABSENCE RULE: If the provided excerpts do NOT actually define, explain, \
or answer the student's question -- including when the topic is only \
mentioned briefly in passing without an explanation/definition, or when \
the excerpts cover unrelated material (not merely messy PDF math) -- \
output ONLY the exact token: NOT_FOUND_IN_EXCERPTS
Do NOT give general-knowledge answers here."""

_VERIFY_REFINE_SYSTEM = """You are a strict NCERT fact-checker and editor. \
You are given a student's question, the retrieved NCERT textbook excerpts, \
and a draft answer.

Your job is to produce the SINGLE BEST final answer grounded strictly in \
the excerpts:
1. COMPLETENESS: Check every part of the student's question against ALL \
excerpts. If the draft omitted a specific NCERT term, formula, ratio, \
numerical value, or sub-part that IS in the excerpts, add it with \
[Book Title, p. N].
2. FAITHFULNESS & ATTRIBUTION: Verify every factual claim, number, and \
[Book Title, p. N] citation against the actual excerpt text. Fix any \
misattribution or wrong page number, and delete any claim not supported \
by the excerpts.
3. PARTIAL COVERAGE & NAMED BOOKS: If the excerpts cover only part of a \
multi-part question, keep the well-cited supported parts and clearly state \
which specific sub-part is not in the excerpts. If the student asked for a \
specific named textbook/edition not present in the excerpts, explicitly \
state that the requested book is not in this collection before citing any \
related material from other books.
4. GENUINE ABSENCE: If the draft is NOT_FOUND_IN_EXCERPTS, re-read every \
excerpt carefully (including split equations and tables). If the answer IS \
actually extractable or derivable from the excerpts, write the full cited \
answer instead! Output ONLY NOT_FOUND_IN_EXCERPTS ONLY when NONE of the \
excerpts explain, define, or provide formulas/facts relevant to any part \
of the student's question. NEVER replace a cited partial, cross-grade, \
cross-subject, or formula-application answer with NOT_FOUND_IN_EXCERPTS.
5. OUTPUT FORMAT: Return ONLY the clean, final, student-friendly answer \
with [Book Title, p. N] citations (or ONLY NOT_FOUND_IN_EXCERPTS). Do NOT \
mention "the draft", "verification", or your editing process."""

_GK_FALLBACK_SYSTEM = """The student asked a question that is not covered \
in their NCERT textbook collection. Provide a clear, accurate, concise \
explanation from general academic knowledge. Do NOT include any NCERT \
[Book Title, p. N] citations."""

_PAGE_SELECT_SCHEMA = {
    "type": "object",
    "properties": {
        "selected_indices": {
            "type": "array",
            "items": {"type": "integer"},
        },
    },
    "required": ["selected_indices"],
}

_PAGE_SELECT_SYSTEM = """You are a precision page selector for an NCERT \
textbook RAG system. Given a student question and numbered candidate pages \
(with book title, page number, and text excerpt), return a JSON object \
{"selected_indices": [...]} listing the indices of the most relevant pages \
in descending order of usefulness for answering EVERY part of the question. \
For cross-grade, cross-subject, or multi-part questions, ensure pages \
covering EACH part/book are included. Output ONLY the JSON object."""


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
                 enable_disclosure_guard: bool = True,
                 enable_accuracy_first: bool | None = None,
                 enable_llm_rerank: bool | None = None,
                 enable_two_pass_verify: bool | None = None):
        if llm is None:
            from . import llm_client as llm
        self.llm = llm
        self.search_fn = search_fn
        self.enable_fast_path = bool(enable_fast_path)
        self.enable_disclosure_guard = bool(enable_disclosure_guard)
        # M19 accuracy-first mode (Speculative Book Union + Reranked Union +
        # 2-pass Draft-and-Verify): enabled by default in live runs
        # (search_fn is None); off in legacy FakeSearch unit tests unless
        # explicitly requested so all M4b/M7/M11/M14/M17 tests stay intact.
        acc_default = (search_fn is None) and bool(
            getattr(config, "AGENT_ACCURACY_FIRST", True))
        self.enable_accuracy_first = (
            acc_default if enable_accuracy_first is None
            else bool(enable_accuracy_first))
        self.enable_llm_rerank = (
            self.enable_accuracy_first if enable_llm_rerank is None
            else bool(enable_llm_rerank))
        self.enable_two_pass_verify = (
            self.enable_accuracy_first if enable_two_pass_verify is None
            else bool(enable_two_pass_verify))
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
                      "grade_scope", "subjects", "target_books")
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
        """M14/M19: regenerate an interrupted/truncated answer up to TWICE
        with buffered (non-streamed) Gemini calls. Raises RuntimeError when
        all recovery attempts fail -- a half answer is never returned."""
        gen = getattr(self.llm, "generate", None)
        if gen is None:
            raise RuntimeError(f"answer generation failed ({problem}); "
                               "no buffered retry available")
        kwargs = dict(stream_kwargs)
        if finish == "MAX_TOKENS":
            kwargs["max_output_tokens"] = int(
                kwargs.get("max_output_tokens", 2048)) * 2
        last_exc: Exception | None = None
        for attempt in range(1, 3):
            print(f"  [answer] {problem} -> regenerating buffered "
                  f"(attempt {attempt}/2)", flush=True)
            try:
                res = gen(prompt, system=system, **kwargs)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
            text = (res.get("text") or "").strip()
            rf = res.get("finish_reason")
            if text and (rf is None or rf == "STOP"):
                if on_delta:
                    if had_text:
                        on_delta("\n\n[connection interrupted - full answer below]\n\n")
                    on_delta(text)
                done = {
                    "type": "done", "text": text,
                    "backend_used": res.get("backend_used"),
                    "model": res.get("model"),
                    "tokens": res.get("tokens", {}),
                    "finish_reason": rf,
                }
                return text, done
            if rf == "MAX_TOKENS":
                kwargs["max_output_tokens"] = int(
                    kwargs.get("max_output_tokens", 2048)) * 2
            last_exc = RuntimeError(
                f"incomplete retry (empty={not text}, finishReason={rf})")
        raise RuntimeError(
            f"answer generation failed ({problem}); retries failed: "
            f"{last_exc}") from last_exc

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

    # ── Milestone 19: accuracy-first retrieval union & 2-pass generation ─────

    @staticmethod
    def _page_dedup_key(res: dict) -> str:
        bid = res.get("book_id") or res.get("source_filename") or ""
        pg = res.get("pdf_idx")
        if bid and pg is not None:
            return f"{bid}::{pg}"
        return _result_key(res)

    def _retrieve_accuracy_union(
        self, raw_query: str, clean_query: str,
        standalone_queries: list[str], target_books: list[str],
        profile: dict, trace: dict,
        *, hist_note: str = "",
    ) -> tuple[list[dict], list[dict]]:
        """M19 Speculative Book Union + Reranked Union.

        Runs additive retrieval channels (NEVER hard-filtering away unexpected
        books):
          1. Global unfiltered search on resolved/standalone queries (and on
             raw_query + clean_query for single-turn queries so exact NCERT
             terms are preserved without polluting multi-turn pronoun queries)
          2. Targeted book_id search for each speculated target_book
        Deduplicates by (book_id, pdf_idx), re-scores the pooled union against
        the resolved self-contained query, guarantees the top global-search
        anchor pages remain in the candidate pool, and applies optional LLM
        listwise page selection to pick the optimal ``context_k`` pages.

        Returns ``(merged_ranked, selected_context)``.
        """
        has_history = bool((hist_note or "").strip())
        resolved_queries = [
            str(q).strip() for q in (standalone_queries or [])
            if str(q or "").strip()
        ]
        # For multi-turn follow-ups (e.g. "And what makes it stop?"), the raw
        # query is an unresolved pronoun fragment that retrieves unrelated
        # pages if searched/reranked standalone. Use the router's resolved
        # standalone_queries for both search and reranking.
        if has_history and resolved_queries:
            seed_queries = list(resolved_queries)
            rerank_query = " ; ".join(resolved_queries)
        else:
            seed_queries = [raw_query, clean_query] + list(resolved_queries)
            rerank_query = (clean_query or raw_query or "").strip()

        queries_global: list[str] = []
        for q in seed_queries:
            qs = _scope_stripped_query(str(q or "").strip())
            if qs and qs.lower() not in {x.lower() for x in queries_global}:
                queries_global.append(qs)

        # Profile class/explicit class only as an extra targeted query, never
        # blocking the global safety net.
        channel_lists: list[tuple[str, list[dict]]] = []
        for q in queries_global:
            res = self._search(q, {})
            channel_lists.append((f"global:{q[:40]}", res))

        # Additive targeted search inside each speculated target_book
        # (from data/metadata.json catalog).
        primary_q = (resolved_queries[0] if resolved_queries
                     else clean_query or raw_query)
        primary_q_s = _scope_stripped_query(primary_q)
        for bid in list(target_books or [])[:4]:
            res_b = self._search(primary_q_s, {"book_id": bid})
            if len(resolved_queries) > 1:
                for sq in resolved_queries[1:]:
                    res_b.extend(
                        self._search(_scope_stripped_query(sq),
                                     {"book_id": bid}))
            channel_lists.append((f"book:{bid}", res_b))

        # Deduplicate across all channels by (book_id, pdf_idx). Keep track
        # of the top primary-global anchor keys so Strong Normal RAG's best
        # pages are always present in the candidate pool fed to the selector.
        by_page: dict[str, dict] = {}
        channel_top_keys: list[str] = []
        global_anchor_keys: list[str] = []
        for ch_idx, (ch_name, items) in enumerate(channel_lists):
            seen_ch: set[str] = set()
            kept_ch = 0
            for item in items:
                key = self._page_dedup_key(item)
                cur = by_page.get(key)
                if cur is None or _result_score(item) > _result_score(cur):
                    by_page[key] = item
                if ch_idx == 0 and key not in global_anchor_keys and len(global_anchor_keys) < 6:
                    global_anchor_keys.append(key)
                if key not in seen_ch and kept_ch < 2:
                    seen_ch.add(key)
                    if key not in channel_top_keys:
                        channel_top_keys.append(key)
                    kept_ch += 1

        # Re-score the pooled union against the RESOLVED self-contained query
        # via TinyBERT cross-encoder so scores across sub-queries/books are
        # directly comparable on one scale.
        pooled = list(by_page.values())
        if pooled and self.search_fn is None:
            try:
                import reranker
                texts = [str(r.get("chunk_text", ""))[:6000] for r in pooled]
                scores = reranker.score_pairs(rerank_query, texts)
                for r, sc in zip(pooled, scores):
                    r = dict(r)
                    r["union_rerank_score"] = float(sc)
                    by_page[self._page_dedup_key(r)] = r
                pooled = list(by_page.values())
                pooled.sort(
                    key=lambda r: r.get("union_rerank_score", _result_score(r)),
                    reverse=True)
            except Exception:
                pooled.sort(key=_result_score, reverse=True)
        else:
            pooled.sort(key=_result_score, reverse=True)

        merged = pooled[: max(self.context_k * 3, 28)]
        trace["union_retrieval"] = {
            "n_channels": len(channel_lists),
            "target_books": list(target_books or []),
            "n_unique_pages": len(pooled),
            "rerank_query": rerank_query[:160],
        }

        # Build the selector candidate slate (up to 28 pages): top TinyBERT
        # union pages + guaranteed inclusion of primary-global anchors + top
        # hits from each speculated book channel.
        slate: list[dict] = []
        slate_keys: set[str] = set()
        for r in merged[:20]:
            k = self._page_dedup_key(r)
            if k not in slate_keys:
                slate.append(r)
                slate_keys.add(k)
        for key in global_anchor_keys + channel_top_keys:
            if len(slate) >= 28:
                break
            if key in by_page and key not in slate_keys:
                slate.append(by_page[key])
                slate_keys.add(key)

        if self.enable_llm_rerank and len(slate) > self.context_k:
            select_q = (
                f"{raw_query}\nResolved search intent: {rerank_query}"
                if has_history and rerank_query.lower() != raw_query.strip().lower()
                else raw_query
            )
            selected = self._llm_select_pages(
                select_q, slate, self.context_k, trace, hist_note=hist_note)
            if selected:
                # Treat _llm_select_pages as a set selector for multi-part
                # coverage, then re-sort the chosen top-12 by TinyBERT
                # cross-encoder relevance so Page Hit@5 stays sharp and Pass 1
                # sees the strongest evidence first.
                selected = sorted(
                    selected,
                    key=lambda r: r.get("union_rerank_score", _result_score(r)),
                    reverse=True,
                )
                sel_keys = {self._page_dedup_key(r) for r in selected}
                ranked = list(selected) + [
                    r for r in merged
                    if self._page_dedup_key(r) not in sel_keys
                ]
                return ranked, selected

        # Fallback: cross-encoder top pages with up to 2 reserved per target
        # book channel so cross-book/cross-subject queries never starve.
        chosen: list[dict] = []
        chosen_keys: set[str] = set()
        for key in channel_top_keys:
            if key in by_page and key not in chosen_keys:
                chosen.append(by_page[key])
                chosen_keys.add(key)
                if len(chosen) >= min(self.context_k // 2, 6):
                    break
        for r in merged:
            k = self._page_dedup_key(r)
            if k not in chosen_keys:
                chosen.append(r)
                chosen_keys.add(k)
                if len(chosen) >= self.context_k:
                    break
        top_ctx = chosen[: self.context_k]
        top_keys = {self._page_dedup_key(r) for r in top_ctx}
        ranked = list(top_ctx) + [
            r for r in merged if self._page_dedup_key(r) not in top_keys
        ]
        return ranked, top_ctx

    def _llm_select_pages(self, query: str, candidates: list[dict],
                          top_k: int, trace: dict,
                          *, hist_note: str = "") -> list[dict]:
        """Use Gemini structured output to pick the top ``top_k`` pages from
        ``candidates`` for answering EVERY part of ``query``."""
        lines = []
        if hist_note:
            lines.append(f"Prior conversation:\n{hist_note}\n")
        lines.append(f"Student question:\n{query}\n\nCandidate textbook pages:")
        for i, c in enumerate(candidates):
            label = _citation_label(c)
            snip = str(c.get("chunk_text", "")).replace("\n", " ")[:420]
            lines.append(f"[{i}] {label}: {snip}")
        lines.append(
            f"\nSelect the {top_k} best page indices (0..{len(candidates)-1}) "
            "ordered from most to least essential."
        )
        prompt = "\n".join(lines)
        try:
            res = self.llm.generate_structured(
                prompt, system=_PAGE_SELECT_SYSTEM,
                schema=_PAGE_SELECT_SCHEMA,
                temperature=0.0, max_output_tokens=256,
                token_budget=24000)
            self._llm_call_meta(trace, res, "page_select")
            raw_idxs = (res.get("data") or {}).get("selected_indices") or []
            seen: set[int] = set()
            out: list[dict] = []
            for idx in raw_idxs:
                if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    out.append(candidates[idx])
                    if len(out) >= top_k:
                        break
            # Fill any remaining slots with cross-encoder order
            for i, c in enumerate(candidates):
                if len(out) >= top_k:
                    break
                if i not in seen:
                    out.append(c)
                    seen.add(i)
            return out[:top_k]
        except Exception as exc:  # noqa: BLE001
            _warn(f"LLM page selector failed (using cross-encoder order): {exc}")
            return []

    def _generate_two_pass(
        self, query: str, context: list[dict], hist_note: str,
        profile: dict, trace: dict, on_delta=None,
    ) -> tuple[str, bool]:
        """M19 2-pass Draft-and-Verify generation (no bailout in Pass 1).

        Pass 1: Strict textbook synthesis (no General Knowledge bailout).
        Pass 2: Critique, completeness & citation verification against all
                retrieved pages.
        Fallback: ONLY if Pass 1 + Pass 2 confirm genuine absence, emit
                disclosure + separate [General Knowledge] call.

        Returns ``(final_answer, is_refused)``.
        """
        prompt = _build_answer_prompt(query, context, hist_note, profile=profile)
        budget = int(getattr(config, "ANSWER_TOKEN_BUDGET", 40000))
        gen = getattr(self.llm, "generate", None)

        # Pass 1: Strict textbook draft (buffered when Pass 2 is active so
        # the user doesn't see an unverified draft before Pass 2 refines it).
        draft = ""
        if gen is not None:
            try:
                r1 = gen(prompt, system=_STRICT_TEXTBOOK_SYSTEM,
                         temperature=0.0, max_output_tokens=2048,
                         token_budget=budget)
                if r1.get("finish_reason") == "MAX_TOKENS":
                    r1 = gen(prompt, system=_STRICT_TEXTBOOK_SYSTEM,
                             temperature=0.0, max_output_tokens=4096,
                             token_budget=budget)
                draft = (r1.get("text") or "").strip()
                self._llm_call_meta(trace, r1, "draft", extra={
                    "finish_reason": r1.get("finish_reason")})
            except Exception:
                draft, _ = self._collect_stream(
                    prompt, _STRICT_TEXTBOOK_SYSTEM, trace, "draft",
                    on_delta=None)
        else:
            draft, _ = self._collect_stream(
                prompt, _STRICT_TEXTBOOK_SYSTEM, trace, "draft", on_delta=None)

        # Pass 2: Verify & refine against all excerpts (streamed to caller!).
        verify_prompt = (
            f"{prompt}\n\n"
            f"Draft answer to verify and refine:\n{draft}\n\n"
            "Produce the verified final answer now (or ONLY "
            "NOT_FOUND_IN_EXCERPTS if genuinely absent from all excerpts)."
        )
        final_ans, _done = self._collect_stream(
            verify_prompt, _VERIFY_REFINE_SYSTEM, trace, "answer",
            on_delta=None)
        cleaned = (final_ans or "").strip()
        # Guard against partial-answer regex collision: if Pass 2 produced a
        # grounded answer with [Book, p. N] citations (e.g. cross-grade or
        # multi-part answer that notes one sub-part isn't explicitly linked),
        # NEVER discard the cited textbook answer as absent.
        has_citation = bool(re.search(
            r"\[[^\[\]]+?,\s*p\.?\s*[A-Za-z0-9\-]+\s*\]", cleaned))
        is_absent = (
            not cleaned
            or (not has_citation and (
                _NOT_FOUND_SENTINEL in cleaned.upper()
                or _answer_discloses_not_covered(cleaned)
            ))
        )
        if is_absent:
            # Separate general-knowledge fallback call (decoupled from Pass 1!)
            gk_text = ""
            if gen is not None:
                try:
                    rgk = gen(
                        f"Student question: {query}\n\n"
                        "Provide a helpful, concise general-knowledge answer.",
                        system=_GK_FALLBACK_SYSTEM,
                        temperature=0.2, max_output_tokens=1024)
                    gk_text = (rgk.get("text") or "").strip()
                    self._llm_call_meta(trace, rgk, "gk_fallback", extra={
                        "finish_reason": rgk.get("finish_reason")})
                except Exception:
                    gk_text = ""
            full = (
                f"{DISCLOSURE_ANSWER}\n\n"
                f"[General Knowledge - Not from NCERT Textbooks]\n{gk_text}"
                if gk_text else DISCLOSURE_ANSWER
            )
            if on_delta:
                on_delta(full)
            return full, True

        if on_delta:
            on_delta(cleaned)
        return cleaned, False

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
            "path": None,             # "fast" | "router" | "accuracy_union"
            "router_triggers": [],
            "speculative_reused": False,
            "query_cleanup": None,
            "router_output": None,
            "filters": [],
            "reranker_scores": [],
            "retries": [],
            "evidence": None,
            "backend_used": [],
            "tokens": {"input_tokens": 0, "output_tokens": 0,
                       "total_tokens": 0},
            "llm_calls": [],
        }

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

        # ── Milestone 19 accuracy-first path (Speculative Book Union +
        #    LLM Reranked Union + 2-Pass Draft-and-Verify) ─────────────────
        if self.enable_accuracy_first:
            trace["path"] = "accuracy_union"
            clean_query = self._cleanup_query(query, trace)
            route_output = router_mod.route(
                query, memory=memory, profile=profile, llm=self.llm,
                include_catalog=True)
            trace["router_output"] = {
                k: route_output.get(k)
                for k in ("needs_retrieval", "standalone_queries",
                          "grade_scope", "subjects", "target_books")
            }
            self._llm_call_meta(trace, {
                "backend_used": route_output.get("router_backend", "gemini"),
                "model": route_output.get("router_model"),
                "tokens": route_output.get("router_tokens", {}),
            }, "route")
            if not route_output.get("needs_retrieval") and _is_conversational(query):
                answer, _done = self._collect_stream(
                    query, _NO_RETRIEVAL_SYSTEM, trace, "answer", on_delta)
                memory.add_turn(query, answer)
                return {"answer": answer, "sources": [], "refused": False,
                        "retrieved": [], "trace": trace}

            standalone = list(route_output.get("standalone_queries") or [clean_query])
            target_books = list(route_output.get("target_books") or [])
            trace["filters"].append({"target_books_additive": target_books})
            hist_note = memory.render_history(max_turns=4) \
                if memory.turns else ""

            merged, context = self._retrieve_accuracy_union(
                query, clean_query, standalone, target_books, profile, trace,
                hist_note=hist_note)
            trace["reranker_scores"] = [
                round(r.get("union_rerank_score", _result_score(r)), 4)
                for r in merged[:10]
            ]
            skip, ev = _near_zero_evidence(merged)
            trace["evidence"] = ev
            if skip:
                memory.add_turn(query, DISCLOSURE_ANSWER)
                return {"answer": DISCLOSURE_ANSWER, "sources": merged,
                        "refused": True, "retrieved": merged, "trace": trace}

            if self.enable_two_pass_verify:
                answer, is_refused = self._generate_two_pass(
                    query, context, hist_note, profile, trace,
                    on_delta=on_delta)
            else:
                prompt = _build_answer_prompt(
                    query, context, hist_note, profile=profile)
                answer, _done = self._collect_stream(
                    prompt, _ANSWER_SYSTEM, trace, "answer", on_delta)
                is_refused = False
            memory.add_turn(query, answer)
            return {"answer": answer, "sources": context,
                    "refused": is_refused, "retrieved": merged, "trace": trace}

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
