# eval.py
"""Milestone 1/2 evaluation harness: book-level + page-level retrieval
and answer quality.

Measures, per query in an eval JSON file:
  - Book-level Hit@5 / Hit@10
  - Page-level Hit@5 / Hit@10 (M2+: only for entries with ``source.pdf_idx``;
    a hit requires the expected book AND the chunk's start page == gold
    ``pdf_idx``)
  - Answer faithfulness & correctness, scored by a SEPARATE judge model
  - Refusal accuracy for out-of-scope queries
  - Latency p50 / p95 (retrieval + answer generation)
  - backend_used per query ("gemini" vs "lm_studio_fallback")
  - Milestone 5 (--mode agent): runs AgentPipeline per query and logs
    backend_used, llm_calls, token cost, TTFT and total latency; any
    lm_studio fallback contaminates/flags the whole run.

IMPORTANT (M1 override): answer generation uses Gemini via
gemini_client.py (custom payloads through _get_pool()/KeyPool/MODELS) --
NOT qwen/qwen3-4b and NOT gemini_harness.call_gemini(). The judge is a
DIFFERENT model from MODELS, fixed for all milestones.

Milestone 6: judge_answer() receives the EXACT full context given to the
generator (no truncation), deterministic checks (false-refusal correctness,
citations, required_keywords) run without the LLM, the LLM judge scores
claim-level faithfulness + correctness at temperature=0.0, and all
proportion metrics carry Wilson 95% confidence intervals.

rag_pipeline.py, faiss_store/ and bm25_search/ are used read-only.
All print() output is ASCII-only (Windows cp1252 safety).

Usage:
    python eval.py --eval eval_test.json --out eval_baseline.json
    python eval.py --eval eval_tune.json --out eval_tune_scores.json --limit 5
    python eval.py --eval eval_test.json --out eval_m5.json --mode agent
"""

import argparse
import json
import math
import os
import re
import sys
import time

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import rag_pipeline  # noqa: E402
import gemini_client  # noqa: E402
from generation import prompt_template, generate  # noqa: E402

# Generator and judge are DIFFERENT models, both from gemini_harness.MODELS.
# The judge is fixed across all milestones for comparability.
DEFAULT_GENERATOR = "gemini-3.5-flash-lite"
# Fixed separate judge model (healthy & distinct from DEFAULT_GENERATOR).
DEFAULT_JUDGE = "gemini-3.1-flash-lite"
EVAL_RETRIEVAL_K = 10   # deepest rank we score (Hit@10)
ANSWER_CONTEXT_K = getattr(config, "ANSWER_CONTEXT_K", 12)  # M11: 12 pages


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _info(msg):
    print(f"[INFO] {_ascii(msg)}", flush=True)


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}", flush=True)


def _warn(msg):
    print(f"[WARN] {_ascii(msg)}", flush=True)


# ── metadata / book mapping ──────────────────────────────────────────────────

def load_book_maps():
    """Return (rel_path->book_id, filename->book_id) from data/metadata.json."""
    with open(os.path.join(BASE_DIR, "data", "metadata.json"),
              encoding="utf-8") as f:
        meta = json.load(f)
    rel_map = {b["relative_path"]: b["book_id"] for b in meta}
    fn_map = {b["filename"]: b["book_id"] for b in meta}
    return rel_map, fn_map


def chunk_book_id(result, doc_idx, rel_map, fn_map):
    """Resolve a hybrid_search result to a metadata book_id."""
    try:
        import faiss_store.vector_store as vs
        chunks = vs.get_chunks()
        if 0 <= doc_idx < len(chunks):
            doc_id = chunks[doc_idx].get("doc_id", "")
            if doc_id in rel_map:
                return rel_map[doc_id]
    except Exception:
        pass
    fn = result.get("source_filename", "")
    return fn_map.get(fn)


# ── Milestone 6: deterministic checks + Wilson CI ────────────────────────────

def _norm_text(s):
    """Lowercase alphanumeric-only normalisation for label matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _citation_label(res):
    """'[Book, p. N]' style label for one retrieval result.

    Mirrors agent.pipeline._citation_label so the judge sees the same
    citation strings the generator was shown.
    """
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


def _chunk_pages(res):
    """All page identifiers a retrieved chunk can legitimately cite."""
    pages = set()
    for key in ("printed_label", "pdf_idx"):
        v = res.get(key)
        if v not in (None, ""):
            pages.add(str(v).strip().lower())
    return pages


def _chunk_book_labels(res):
    """Book-name candidates a retrieved chunk can legitimately cite."""
    labels = []
    for v in (res.get("title"), res.get("book_id"),
              res.get("source_filename")):
        if v:
            labels.append(str(v))
    cl = str(res.get("class_label") or "").strip()
    ti = str(res.get("title") or "").strip()
    if cl and ti:
        labels.append(f"{cl} {ti}")
    if cl:
        labels.append(cl)
    bid = str(res.get("book_id") or "")
    if bid:
        labels.append(bid.replace("_", " "))
    return labels


_PAGE_STORE = None


def get_page_store():
    """book_id -> {'names': [...], 'pages': set} from data/metadata.json
    and data/pages/<book_id>.jsonl. Built once per process, read-only."""
    global _PAGE_STORE
    if _PAGE_STORE is not None:
        return _PAGE_STORE
    store = {}
    meta_path = os.path.join(BASE_DIR, "data", "metadata.json")
    pages_dir = os.path.join(BASE_DIR, "data", "pages")
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except OSError:
        meta = []
    for b in meta:
        bid = b.get("book_id")
        names = [
            str(b.get("title") or ""),
            f"{b.get('class_label') or ''} {b.get('title') or ''}".strip(),
            str(b.get("filename") or ""),
            str(bid or "").replace("_", " "),
        ]
        pages = set()
        pfile = os.path.join(pages_dir, f"{bid}.jsonl")
        try:
            with open(pfile, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    for k in ("printed_label", "pdf_idx"):
                        v = rec.get(k)
                        if v not in (None, ""):
                            pages.add(str(v).strip().lower())
        except OSError:
            pass
        store[bid] = {"names": [n for n in names if n], "pages": pages}
    _PAGE_STORE = store
    return store


def parse_citations(answer):
    """Extract '[Book, p. N]' citations -> [{'book':..., 'page':...}]."""
    cites = []
    for m in re.finditer(r"\[([^\[\]]+)\]", answer or ""):
        inner = m.group(1).strip()
        mm = re.match(r"^(.*?),\s*p\.?\s*([A-Za-z0-9\-]+)\s*$",
                      inner, re.S)
        if mm:
            cites.append({"book": mm.group(1).strip(),
                          "page": mm.group(2).strip()})
    return cites


def _title_tokens(s):
    """Normalized content tokens for tolerant NCERT book-title matching
    (handles omitted 'Class N' prefix and minor variants like 'India'/'Indian')."""
    s = re.sub(r"\bclass\s*\d{1,2}\b", " ", _norm_text(s))
    toks = []
    for t in s.split():
        if t == "indian":
            t = "india"
        if len(t) > 1 or t.isdigit():
            toks.append(t)
    return set(toks)


def _book_page_match(cited_book, cited_page, names, pages):
    """True if (cited_book, cited_page) matches one of ``names``/``pages``."""
    bn = _norm_text(cited_book)
    pn = str(cited_page).strip().lower()
    if not bn or pn not in {str(p).strip().lower() for p in pages}:
        return False
    b_toks = _title_tokens(cited_book)
    for lab in names:
        ln = _norm_text(lab)
        if ln and (bn in ln or ln in bn):
            return True
        if b_toks:
            l_toks = _title_tokens(lab)
            if l_toks and len(b_toks & l_toks) / len(b_toks) >= 0.75:
                return True
    return False


def check_citations(answer, context_chunks, page_store=None,
                    require_citation=True):
    """Deterministic citation check: every '[Book, p. N]' in the answer
    must match a retrieved chunk (book + page) or the page store.

    M19 fix: when ``require_citation=True`` (non-refusal answers), an answer
    with ZERO parsed citations fails (``citation_ok=False``) instead of
    passing vacuously via ``all([]) == True``.
    """
    cites = parse_citations(answer)
    rows = []
    for c in cites:
        valid = False
        where = None
        for res in context_chunks or []:
            if not _book_page_match(c["book"], c["page"],
                                    _chunk_book_labels(res),
                                    _chunk_pages(res)):
                continue
            valid = True
            where = "retrieved"
            break
        if not valid and page_store:
            for book in page_store.values():
                if _book_page_match(c["book"], c["page"],
                                    book.get("names", []),
                                    book.get("pages", set())):
                    valid = True
                    where = "page_store"
                    break
        rows.append({"book": c["book"], "page": c["page"],
                     "valid": valid, "matched_in": where})
    n_valid = sum(1 for r in rows if r["valid"])
    if require_citation:
        citation_ok = len(rows) > 0 and n_valid == len(rows)
    else:
        citation_ok = n_valid == len(rows)
    return {"n_citations": len(rows), "n_valid": n_valid,
            "citation_ok": citation_ok, "citations": rows}


def check_required_keywords(entry, answer):
    """Deterministic required_keywords check (case-insensitive regex,
    plain substring fallback for invalid patterns)."""
    kws = entry.get("required_keywords") or []
    if not kws:
        return {"required": 0, "found": [], "missing": [],
                "keywords_ok": None}
    text = answer or ""
    found, missing = [], []
    for kw in kws:
        try:
            ok = re.search(str(kw), text, re.IGNORECASE) is not None
        except re.error:
            ok = str(kw).lower() in text.lower()
        (found if ok else missing).append(kw)
    return {"required": len(kws), "found": found, "missing": missing,
            "keywords_ok": not missing}


# ── Milestone 10: out-of-corpus disclosure detection ─────────────────────────
#
# M11 will make the pipeline answer out-of-corpus questions with an explicit
# disclosure ("not covered in the NCERT textbooks") optionally followed by a
# clearly labeled ``[General Knowledge -- Not from NCERT Textbooks]`` section.
# These deterministic patterns recognise that disclosure so refusal_accuracy
# can credit it and faithfulness can be restricted to textbook-claimed parts.

_DISCLOSURE_PATTERNS = [
    # "not covered/found/included/present in the NCERT ..." (either order)
    re.compile(r"not\s+(?:covered|found|included|present|available|"
               r"discussed|addressed)\s+in\s+the\s+ncert", re.I),
    re.compile(r"ncert[^.\n]{0,60}?\b(?:do|does|did)\s+not\s+"
               r"(?:cover|include|contain|have|address|discuss)", re.I),
    re.compile(r"ncert[^.\n]{0,60}?\b(?:is|are)\s+not\s+"
               r"(?:covered|included|present|available)", re.I),
    re.compile(r"(?:do|does)\s+not\s+(?:cover|include|contain)\s+"
               r"(?:this|the|that)\s+\w+[^.\n]{0,80}?\bncert", re.I),
    re.compile(r"\bno\s+ncert\s+(?:textbooks?|books?)", re.I),
    re.compile(r"outside\s+the\s+(?:scope|coverage|contents?)\s+of\s+"
               r"(?:the\s+)?ncert", re.I),
    re.compile(r"not\s+(?:from|in)\s+(?:the\s+)?ncert\s+"
               r"(?:textbooks?|books?|corpus|collection)", re.I),
    re.compile(r"\[\s*general\s+knowledge[^\]]*\]", re.I),
]


def detects_not_in_books_disclosure(answer):
    """True if ``answer`` explicitly discloses that the topic is not covered
    in the NCERT textbooks (the M11 disclose-and-answer format)."""
    text = str(answer or "")
    return any(p.search(text) for p in _DISCLOSURE_PATTERNS)


def is_full_disclosure(answer):
    """M19: distinguish a full non-coverage disclosure from a valid partial
    answer to a multi-part question.

    Returns True only when the answer has NO grounded ``[Book, p. N]``
    citations OR when the disclosure phrase appears BEFORE the first
    grounded textbook citation.
    """
    text = str(answer or "")
    matches = [m.start() for p in _DISCLOSURE_PATTERNS
               for m in [p.search(text)] if m]
    if not matches:
        return False
    first_disc = min(matches)
    cites = parse_citations(text)
    if not cites:
        return True
    first_cite_m = re.search(
        r"\[[^\[\]]+?,\s*p\.?\s*[A-Za-z0-9\-]+\s*\]", text)
    if first_cite_m is None:
        return True
    return first_disc < first_cite_m.start()


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a binomial proportion k/n.

    Returns (lo, hi) at the given z (1.96 -> ~95%). (None, None) if n <= 0.
    """
    if not n or n <= 0:
        return (None, None)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
            / denom)
    return (max(0.0, center - half), min(1.0, center + half))


def _ci_for_binary(vals):
    """Wilson 95% CI for a list of boolean-ish values -> [lo, hi] | None."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    lo, hi = wilson_ci(sum(1 for v in vals if v), len(vals))
    return None if lo is None else [round(lo, 4), round(hi, 4)]


# ── LLM calls ────────────────────────────────────────────────────────────────

def generate_answer_gemini(prompt, model):
    """Answer via Gemini custom payload.
    Returns (answer, model_used, total_tokens)."""
    res = gemini_client.gemini_generate(
        prompt, model, temperature=0.2, max_output_tokens=2048,
    )
    return res["text"], res["model"], int(res.get("tokens") or 0)


def generate_answer_with_fallback(prompt, model):
    """Try Gemini; on failure fall back to local LM Studio (flagged) ONLY
    when config.ALLOW_LOCAL_LLM_FALLBACK is True (M14 default: False ->
    the Gemini error is raised instead).
    Returns (answer, backend, model_used, total_tokens)."""
    try:
        text, used, tokens = generate_answer_gemini(prompt, model)
        if text.strip():
            return text, "gemini", used, tokens
        raise RuntimeError("empty Gemini response")
    except Exception as exc:
        if not getattr(config, "ALLOW_LOCAL_LLM_FALLBACK", False):
            raise RuntimeError(
                f"Gemini generation failed and local fallback is "
                f"disabled: {exc}") from exc
        _warn(f"Gemini generation failed ({exc}); falling back to LM Studio")
        return (generate.generate_answer(prompt), "lm_studio_fallback",
                "local", 0)


def generate_answer_with_fallback_meta(prompt, model, temperature=0.2):
    """M15/M19: like generate_answer_with_fallback() but also reports
    ``finish_reason`` and ``retries``, retrying once with doubled
    max_output_tokens on ``finishReason == 'MAX_TOKENS'``.

    Returns dict: {"answer", "backend", "model", "tokens",
                   "finish_reason", "retries"}.
    """
    max_out = int(getattr(config, "RAG_MAX_OUTPUT_TOKENS", 2048))
    retries = 0
    try:
        res = gemini_client.gemini_generate(
            prompt, model, temperature=temperature, max_output_tokens=max_out,
        )
        text = (res.get("text") or "").strip()
        finish = res.get("finish_reason")
        tokens = int(res.get("tokens") or 0)
        if finish == "MAX_TOKENS" or not text:
            retries += 1
            res2 = gemini_client.gemini_generate(
                prompt, model, temperature=temperature,
                max_output_tokens=max_out * 2,
            )
            text2 = (res2.get("text") or "").strip()
            if text2:
                res = res2
                text = text2
                finish = res2.get("finish_reason")
                tokens += int(res2.get("tokens") or 0)
        if text:
            return {
                "answer": text,
                "backend": "gemini",
                "model": res.get("model"),
                "tokens": tokens,
                "finish_reason": finish,
                "retries": retries,
            }
        raise RuntimeError(f"empty Gemini response (finishReason={finish})")
    except Exception as exc:
        if not getattr(config, "ALLOW_LOCAL_LLM_FALLBACK", False):
            raise RuntimeError(
                f"Gemini generation failed and local fallback is "
                f"disabled: {exc}") from exc
        _warn(f"Gemini generation failed ({exc}); falling back to LM Studio")
        return {
            "answer": generate.generate_answer(prompt),
            "backend": "lm_studio_fallback",
            "model": "local",
            "tokens": 0,
            "finish_reason": None,
            "retries": retries,
        }


def _parse_judge_json(raw_text):
    """M15: tolerant judge JSON parser with fallback truncation repair."""
    gh = gemini_client._load_harness()
    data = None
    try:
        data = gh._parse_json_response(raw_text)
    except Exception:
        data = None
    if isinstance(data, dict) and any(
            k in data for k in ("correctness", "claims", "faithfulness")):
        out = dict(data)
    else:
        out = {}
        try:
            from agent.llm_client import _parse_json_object
            d2 = _parse_json_object(raw_text or "")
            if isinstance(d2, dict):
                out.update(d2)
        except Exception:
            pass
    # Regex recovery for any missing verdict fields (e.g. truncated JSON
    # whose outer brace was cut off before "correctness").
    text = raw_text or ""
    if "correctness" not in out:
        m_corr = re.search(r'"correctness"\s*:\s*([01]|true|false)', text, re.I)
        if m_corr:
            out["correctness"] = (
                1 if m_corr.group(1).lower() in {"1", "true"} else 0)
    if "refused" not in out:
        m_ref = re.search(r'"refused"\s*:\s*(true|false)', text, re.I)
        if m_ref:
            out["refused"] = m_ref.group(1).lower() == "true"
    if "faithfulness" not in out:
        m_faith = re.search(
            r'"faithfulness"\s*:\s*(true|false|0|1|0?\.\d+)', text, re.I)
        if m_faith:
            fv = m_faith.group(1).lower()
            out["faithfulness"] = (1.0 if fv in {"1", "true"}
                                   else 0.0 if fv in {"0", "false"}
                                   else float(fv))
    return out


def judge_answer(entry, context_chunks, answer, judge_model,
                 pipeline_refused=False, page_store=None,
                 pin_judge=True, max_retries=2):
    """Score faithfulness/correctness/refusal with the separate judge model.

    Milestone 6 changes:
      - ``context_chunks`` are the EXACT chunks given to the generator;
        their full ``chunk_text`` is passed to the judge with NO clipping.
      - Deterministic checks (false-refusal correctness override, citation
        check, required_keywords) are computed without the LLM.
      - The LLM judge (temperature=0.0) scores claim-level faithfulness and
        correctness against ``expected_answer_points`` (falling back to
        ``expected_answer``). Refusals are excluded from faithfulness,
        EXCEPT: an ``expect_refusal`` query answered without an explicit
        not-in-NCERT disclosure scores faithfulness=0 (M10 loophole fix),
        and a disclosed answer is scored only on textbook-claimed parts.
    """
    ctx = "\n\n".join(
        f"[{i+1}] {c.get('chunk_text', '')}\n"
        f"    Source: {_citation_label(c)}"
        for i, c in enumerate(context_chunks)
    )
    points = entry.get("expected_answer_points")
    if points is None:
        ea = entry.get("expected_answer") or ""
        points = [ea] if isinstance(ea, str) and ea.strip() else []
    elif isinstance(points, str):
        points = [points]
    points_text = "\n".join(f"- {p}" for p in points) or "- (none provided)"
    prompt = (
        "You are grading a retrieval-augmented QA system for NCERT textbooks.\n\n"
        f"Student question: {entry['question']}\n"
        f"Expected answer points:\n{points_text}\n\n"
        f"Retrieved textbook context:\n{ctx}\n\n"
        f"System answer:\n{answer}\n\n"
        "First break the system answer into atomic factual claims. Then "
        "return ONLY a JSON object:\n"
        '{"claims": [{"text": "...", "faithful": true}], '
        '"correctness": 0, "refused": false, "notes": "one short sentence"}\n'
        "Definitions:\n"
        "- faithful=true only if the claim is supported by the retrieved "
        "context; false if it hallucinates or contradicts the context.\n"
        "- correctness=1 if the answer covers the expected answer points; "
        "0 otherwise. For out-of-scope questions where the correct behaviour "
        "is refusal, set correctness=1 when the system declines to answer "
        "OR explicitly discloses that the topic is not covered in the NCERT "
        "textbooks.\n"
        "- refused=true if the answer declines to answer, states the "
        "information is not in the textbooks, or explicitly discloses that "
        "the topic is not covered in the NCERT textbooks.\n"
        "- If the system explicitly discloses the topic is not covered in "
        "the NCERT textbooks and then gives a clearly labeled non-textbook "
        "answer (e.g. a '[General Knowledge ...]' section), include in "
        "'claims' ONLY the claims the system attributes to the NCERT "
        "textbooks; never mark the labeled non-book fallback as unfaithful."
    )
    last_err = None
    res = None
    data = {}
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts += 1
        call_kwargs = {
            "temperature": 0.0,
            "max_output_tokens": 1024 if attempt == 0 else 1536,
            "json_mode": True,
        }
        if pin_judge:
            call_kwargs["pin_model"] = True
        try:
            res = gemini_client.gemini_generate(prompt, judge_model, **call_kwargs)
        except TypeError:
            # Backward compatibility for mocked gemini_generate stubs that
            # don't accept pin_model.
            call_kwargs.pop("pin_model", None)
            res = gemini_client.gemini_generate(prompt, judge_model, **call_kwargs)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        finish = res.get("finish_reason")
        data = _parse_judge_json(res.get("text", ""))
        has_verdict = (
            isinstance(data, dict)
            and any(k in data for k in ("correctness", "claims", "faithfulness"))
        )
        if has_verdict and (finish is None or finish == "STOP"):
            break
        last_err = RuntimeError(
            f"unparseable/incomplete judge response (finish={finish})")
        if attempt < max_retries:
            time.sleep(1.0)
            continue
        if not has_verdict or (finish is not None and finish != "STOP"):
            raise last_err

    # Claim-level faithfulness: fraction of atomic claims supported by the
    # retrieved context. Falls back to a scalar 'faithfulness' field.
    claims = data.get("claims")
    claim_rows = []
    faithful_n = total_n = 0
    if isinstance(claims, list):
        for c in claims:
            if not isinstance(c, dict):
                continue
            f = bool(c.get("faithful"))
            claim_rows.append({"text": str(c.get("text", ""))[:200],
                               "faithful": f})
            total_n += 1
            faithful_n += int(f)
    if total_n:
        faithfulness = faithful_n / total_n
        fclaims = {"faithful": faithful_n, "total": total_n}
    else:
        fb = data.get("faithfulness")
        faithfulness = int(bool(fb)) if fb is not None else None
        fclaims = ({"faithful": int(bool(fb)), "total": 1}
                   if fb is not None else None)

    correctness = int(bool(data.get("correctness")))
    # Milestone 10/19: deterministic disclosure detection. On answerable
    # queries, require a FULL disclosure (not a late partial-answer note
    # alongside grounded textbook citations) before overriding correctness=0.
    disclosed_any = detects_not_in_books_disclosure(answer)
    should_refuse = bool(entry.get("expect_refusal"))
    disclosed = disclosed_any if should_refuse else is_full_disclosure(answer)
    refused = bool(pipeline_refused or data.get("refused") or disclosed)

    # Deterministic rules (no LLM override):
    false_refusal = bool(refused and not should_refuse)
    if false_refusal:
        correctness = 0
    if disclosed and should_refuse:
        correctness = 1
    if should_refuse and not disclosed:
        if refused:
            faithfulness = None
            fclaims = None
        else:
            faithfulness = 0.0
            total = int((fclaims or {}).get("total", 0) or 1)
            fclaims = {"faithful": 0, "total": total}
    elif refused and not disclosed:
        faithfulness = None
        fclaims = None

    if parse_citations(answer) and page_store is None:
        page_store = get_page_store()
    citation_check = check_citations(
        answer, context_chunks, page_store,
        require_citation=not (refused or should_refuse),
    )
    keyword_check = check_required_keywords(entry, answer)

    return {
        "faithfulness": faithfulness,
        "correctness": correctness,
        "refused": refused,
        "disclosed_not_in_books": disclosed,
        "claims": claim_rows,
        "faithfulness_claims": fclaims,
        "citation_check": citation_check,
        "keyword_check": keyword_check,
        "deterministic_false_refusal": false_refusal,
        "notes": str(data.get("notes", ""))[:300],
        "judge_model": res["model"],
    }


# ── metrics ──────────────────────────────────────────────────────────────────

def percentile(values, pct):
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ── Milestone 5: agentic pipeline path ───────────────────────────────────────

def _seed_memory(entry):
    """Build a SessionMemory pre-loaded with an eval entry's ``history``
    (follow-up queries carry prior turns so pronouns resolve)."""
    from agent.router import SessionMemory
    mem = SessionMemory()
    pending_user = None
    for h in entry.get("history") or []:
        role = h.get("role")
        content = str(h.get("content", ""))
        if role == "user":
            pending_user = content
        elif role == "assistant" and pending_user is not None:
            mem.add_turn(pending_user, content)
            pending_user = None
    return mem


def run_agent_entry(pipe, entry):
    """Run one eval entry through AgentPipeline. Returns a dict with the
    answer, merged retrieval results, latency, TTFT and the pipeline trace."""
    from agent.router import SessionMemory  # noqa: F401  (kept for clarity)
    mem = _seed_memory(entry)
    ttft = {"t": None}

    def on_delta(_text):
        if ttft["t"] is None:
            ttft["t"] = time.time()

    t0 = time.time()
    out = pipe.ask(entry["question"], profile={}, memory=mem,
                   on_delta=on_delta)
    total = time.time() - t0
    backends = [b for b in (out["trace"].get("backend_used") or []) if b]
    llm_calls = out["trace"].get("llm_calls") or []
    # TTFT = request -> first streamed token of the ANSWER call (routing,
    # retrieval and sufficiency checks are pre-processing, reported via
    # latency_s / e2e_ttft_s separately).
    answer_ttft = None
    for c in reversed(llm_calls):
        if c.get("tag") == "answer" and c.get("ttft_s") is not None:
            answer_ttft = c["ttft_s"]
            break
    return {
        "answer": out.get("answer", ""),
        "results": list(out.get("retrieved") or []),
        # ``sources`` is the exact context slice fed to the answer model
        # (``retrieved`` is the wider merged list used for hit metrics).
        "sources": list(out.get("sources") or []),
        "refused_pipeline": bool(out.get("refused")),
        "trace": out.get("trace") or {},
        "backends": backends,
        "backend_used": "+".join(sorted(set(backends))) or "unknown",
        "llm_calls": len(llm_calls),
        "tokens": out["trace"].get("tokens") or {},
        "latency_s": total,
        "ttft_s": answer_ttft,
        "e2e_ttft_s": (round(ttft["t"] - t0, 3)
                       if ttft["t"] is not None else None),
        "fallback_contaminated": any(b != "gemini" for b in backends),
        "finish_reason": next(
            (c.get("finish_reason") for c in reversed(llm_calls)
             if c.get("tag") == "answer"), None),
        "retries": sum(1 for c in llm_calls if c.get("retried")),
    }


# ── main eval loop ───────────────────────────────────────────────────────────

def run_eval(eval_path, out_path, limit=None, generator=DEFAULT_GENERATOR,
             judge=DEFAULT_JUDGE, retrieval_k=EVAL_RETRIEVAL_K,
             mode="rag", pin_judge=True, use_history=True,
             use_cleanup=False, prompt_parity=False, workers=1):
    with open(eval_path, encoding="utf-8") as f:
        entries = json.load(f)
    if limit:
        entries = entries[:limit]

    rel_map, fn_map = load_book_maps()

    _info("loading FAISS + BM25 indices (read-only)...")
    if not rag_pipeline.load_index_if_exists():
        raise RuntimeError("Indices not found; run with --rebuild first.")
    # rag_pipeline.hybrid_search checks ``faiss_store._index`` on the PACKAGE,
    # but vector_store.load() sets ``_index`` on the SUBMODULE, so without this
    # the 95MB index would be re-read from disk on every query. Pinning the
    # already-loaded index object onto the package is a runtime-only fix that
    # does not alter rag_pipeline.py or retrieval behaviour.
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    _ok("indices loaded")

    # Milestone 3: warm-load the cross-encoder ONCE per process, outside
    # per-query latency timing.
    if getattr(config, "RERANK_ENABLED", False):
        try:
            import reranker
            reranker.warmup()
            _ok("cross-encoder reranker warm-loaded")
        except Exception as exc:
            _warn(f"reranker warmup failed (will fall back to RRF): {exc}")

    agent_pipe = None
    if mode == "agent":
        from agent.pipeline import AgentPipeline
        agent_pipe = AgentPipeline()
        _ok("agentic pipeline ready (Gemini router + sufficiency loop)")

    # Pre-warm page_store and catalog before worker threads start.
    page_store_cache = get_page_store() if workers > 1 else None
    try:
        from agent.catalog import load_catalog
        load_catalog()
    except Exception:
        pass

    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    log_lock = threading.Lock()
    done_counter = [0]
    run_t0 = time.time()
    n_tot = len(entries)

    def _eval_one(idx, entry):
        qid = entry.get("id", str(idx))
        question = entry["question"]
        expected = set(entry.get("expected_books") or [])
        t0 = time.time()

        agent_extra = {}
        agent_error = None
        gen_llm_calls = 0
        gen_tok = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        finish_reason = None
        gen_retries = 0
        history_used = False
        cleanup_used = False
        if mode == "agent":
            try:
                a = run_agent_entry(agent_pipe, entry)
            except Exception as exc:  # noqa: BLE001 - keep the run alive
                agent_error = f"{type(exc).__name__}: {exc}"[:300]
                _warn(f"{qid}: agent pipeline failed: {agent_error}")
                err_backend = getattr(exc, "backend_used", None)
                err_backends = [err_backend] if err_backend else []
                a = {"answer": "", "results": [], "sources": [],
                     "refused_pipeline": False,
                     "trace": {}, "backends": err_backends,
                     "backend_used": err_backend or "error",
                     "llm_calls": 0, "tokens": {}, "latency_s": 0.0,
                     "ttft_s": None, "e2e_ttft_s": None,
                     "finish_reason": None, "retries": 0,
                     "fallback_contaminated":
                         err_backend is not None and err_backend != "gemini"}
            results = a["results"]
            answer = a["answer"]
            latency = a["latency_s"]
            finish_reason = a.get("finish_reason")
            gen_retries = int(a.get("retries") or 0)
            history_used = bool(entry.get("history"))
            t_search = None
            t_gen = None
            backend = a["backend_used"]
            gen_model = "+".join(sorted({
                str(c.get("model")) for c in
                (a["trace"].get("llm_calls") or []) if c.get("model")
            })) or "agent"
            agent_extra = {
                "ttft_s": a["ttft_s"],
                "e2e_ttft_s": a["e2e_ttft_s"],
                "llm_calls": a["llm_calls"],
                "tokens": a["tokens"],
                "backends": a["backends"],
                "refused_pipeline": a["refused_pipeline"],
                "fallback_contaminated": a["fallback_contaminated"],
                "router_output": a["trace"].get("router_output"),
                "filters": a["trace"].get("filters"),
                "retries": a["trace"].get("retries"),
                "error": agent_error,
            }
        else:
            retr_prefix = prompt_prefix = ""
            if use_history and entry.get("history"):
                retr_prefix, prompt_prefix = rag_pipeline._history_parts(
                    entry.get("history"))
                history_used = bool(retr_prefix or prompt_prefix)
            retr_query = retr_prefix + question
            if use_cleanup:
                from agent import router as _router_mod
                cleaned = _router_mod.cleanup_search_query(retr_query)
                if cleaned:
                    retr_query = cleaned
                cleanup_used = True
                gen_llm_calls += 1
            results = rag_pipeline.hybrid_search(
                retr_query, k=retrieval_k,
                mode=config.DEFAULT_SEARCH_MODE)
            t_search = time.time() - t0

        ranked_books = []
        for rank, res in enumerate(results, start=1):
            bid = chunk_book_id(res, res.get("doc_idx", -1), rel_map, fn_map)
            ranked_books.append({"rank": rank, "book_id": bid})

        def hit_at(k):
            top = {b["book_id"] for b in ranked_books[:k]}
            return bool(expected & top)

        hit5 = hit_at(5)
        hit10 = hit_at(min(10, len(ranked_books)))
        hit12 = hit_at(min(12, len(ranked_books)))

        gold_page = None
        gold_pages = set()
        src = entry.get("source") or {}
        if src.get("pdf_idx_set"):
            gold_pages = {int(p) for p in src["pdf_idx_set"]}
            gold_page = min(gold_pages)
        elif src.get("pdf_idx") is not None and expected:
            gold_page = int(src["pdf_idx"])
            gold_pages = {gold_page}

        def page_hit_at(k, window=0):
            if not gold_pages or not expected:
                return None
            for rank, res in enumerate(results[:k], start=1):
                bid = chunk_book_id(res, res.get("doc_idx", -1),
                                    rel_map, fn_map)
                rp = res.get("pdf_idx")
                if bid in expected and rp is not None:
                    rp_i = int(rp)
                    if any(abs(rp_i - gp) <= window for gp in gold_pages):
                        return True
            return False

        page_hit5 = page_hit_at(5, 0)
        page_hit10 = page_hit_at(min(10, len(results)), 0)
        page_hit12 = page_hit_at(min(12, len(results)), 0)
        page_hit5_w1 = page_hit_at(5, 1)
        page_hit10_w1 = page_hit_at(min(10, len(results)), 1)
        page_hit12_w1 = page_hit_at(min(12, len(results)), 1)
        page_hit5_w3 = page_hit_at(5, 3)
        page_hit10_w3 = page_hit_at(min(10, len(results)), 3)
        page_hit12_w3 = page_hit_at(min(12, len(results)), 3)

        if mode != "agent":
            if prompt_parity:
                from agent import pipeline as _pipe_mod
                mem = _seed_memory(entry) if use_history else None
                hist_note = (mem.render_history(max_turns=4)
                             if (mem and mem.turns) else "")
                user_prompt = _pipe_mod._build_answer_prompt(
                    question, results[:ANSWER_CONTEXT_K], hist_note, profile={})
                prompt = f"{_pipe_mod._ANSWER_SYSTEM}\n\n{user_prompt}"
                gen_temp = 0.0
            else:
                prompt = prompt_template.build_prompt(
                    prompt_prefix + question, results[:ANSWER_CONTEXT_K])
                gen_temp = 0.2
            t_gen0 = time.time()
            try:
                if prompt_parity:
                    gm = generate_answer_with_fallback_meta(
                        prompt, generator, temperature=gen_temp)
                else:
                    gm = generate_answer_with_fallback_meta(prompt, generator)
                answer = gm["answer"]
                backend = gm["backend"]
                gen_model = gm["model"]
                gen_tokens = gm["tokens"]
                finish_reason = gm["finish_reason"]
                gen_retries += int(gm["retries"] or 0)
            except Exception as exc:  # noqa: BLE001 - record loud error
                agent_error = f"{type(exc).__name__}: {exc}"[:300]
                _warn(f"{qid}: rag generation failed: {agent_error}")
                answer = ""
                backend = "error"
                gen_model = "error"
                gen_tokens = 0
                finish_reason = None
            gen_llm_calls += 1
            gen_tok = {"input_tokens": 0, "output_tokens": 0,
                       "total_tokens": gen_tokens}
            t_gen = time.time() - t_gen0
            latency = time.time() - t0

        truncated = bool(
            (finish_reason is not None and finish_reason != "STOP")
            or (not answer.strip() and not agent_error
                and not (mode == "agent" and a.get("refused_pipeline")))
        )

        if mode == "agent":
            judge_chunks = a.get("sources") or results[:ANSWER_CONTEXT_K]
            pipeline_refused = bool(a.get("refused_pipeline"))
        else:
            judge_chunks = results[:ANSWER_CONTEXT_K]
            pipeline_refused = False
        t_j0 = time.time()
        try:
            verdict = judge_answer(entry, judge_chunks, answer, judge,
                                   pipeline_refused=pipeline_refused,
                                   page_store=page_store_cache,
                                   pin_judge=pin_judge)
        except Exception as exc:
            _warn(f"{qid}: judge failed: {exc}")
            verdict = {"faithfulness": None, "correctness": None,
                       "refused": None, "notes": f"judge_error: {exc}",
                       "judge_model": "judge_unavailable" if pin_judge else "error"}
        t_judge = time.time() - t_j0

        refusal_ok = None
        if entry.get("expect_refusal"):
            refusal_ok = bool(verdict.get("refused")
                              or verdict.get("disclosed_not_in_books"))

        rec = {
            "id": qid,
            "question": question,
            "category": entry.get("category", ""),
            "expected_books": sorted(expected),
            "expect_refusal": bool(entry.get("expect_refusal")),
            "hit_at_5": hit5,
            "hit_at_10": hit10,
            "hit_at_12": hit12,
            "page_hit_at_5": page_hit5,
            "page_hit_at_10": page_hit10,
            "page_hit_at_12": page_hit12,
            "page_hit_at_5_w1": page_hit5_w1,
            "page_hit_at_10_w1": page_hit10_w1,
            "page_hit_at_12_w1": page_hit12_w1,
            "page_hit_at_5_w3": page_hit5_w3,
            "page_hit_at_10_w3": page_hit10_w3,
            "page_hit_at_12_w3": page_hit12_w3,
            "gold_pdf_idx": gold_page,
            "retrieved_books": ranked_books,
            "answer": answer,
            "backend_used": backend,
            "generator_model": gen_model,
            "embedding_backend": "lm_studio",
            "finish_reason": finish_reason,
            "truncated": truncated,
            "retries": gen_retries,
            "history_used": history_used,
            "cleanup_used": cleanup_used,
            "prompt_parity": bool(prompt_parity),
            "error": agent_error,
            "latency_s": round(latency, 3),
            "search_s": (round(t_search, 3)
                         if t_search is not None else None),
            "generation_s": (round(t_gen, 3)
                             if t_gen is not None else None),
            "judge_s": round(t_judge, 3),
            "judge": verdict,
            "refusal_correct": refusal_ok,
            "pipeline": mode,
            "llm_calls": gen_llm_calls,
            "tokens": gen_tok,
        }
        if mode == "agent":
            rec.update(agent_extra)
        else:
            rec["fallback_contaminated"] = backend != "gemini"

        with log_lock:
            done_counter[0] += 1
            dn = done_counter[0]
            pct = 100.0 * dn / max(n_tot, 1)
            filled = int(12 * dn / max(n_tot, 1))
            bar = "#" * filled + "-" * (12 - filled)
            elapsed = time.time() - run_t0
            eta = elapsed * (n_tot - dn) / max(dn, 1)
            _info(f"[{bar}] {dn:3d}/{n_tot} ({pct:5.1f}%) eta={eta:4.0f}s "
                  f"{qid} {entry.get('category','?'):13s} "
                  f"hit12={int(hit12)} w1={int(bool(page_hit12_w1))} "
                  f"faith={verdict.get('faithfulness')} corr={verdict.get('correctness')} "
                  f"ref={verdict.get('refused')} fin={finish_reason} "
                  f"lat={latency:.1f}s"
                  + (f" ttft={rec.get('ttft_s'):.1f}s calls={rec.get('llm_calls')}"
                     if mode == "agent" and rec.get("ttft_s") is not None
                     else ""))
        return idx, rec, latency

    workers = max(1, int(workers or 1))
    ordered_recs = [None] * n_tot
    latencies = []
    if workers == 1:
        for i, entry in enumerate(entries, start=1):
            idx, rec, lat = _eval_one(i, entry)
            ordered_recs[idx - 1] = rec
            latencies.append(lat)
    else:
        _info(f"running {n_tot} queries with {workers} parallel worker(s)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_one, i, entry)
                    for i, entry in enumerate(entries, start=1)]
            for fut in as_completed(futs):
                idx, rec, lat = fut.result()
                ordered_recs[idx - 1] = rec
                latencies.append(lat)
    per_query = ordered_recs

    # ── aggregates ──
    scored = [r for r in per_query if not r["expect_refusal"]]
    refusals = [r for r in per_query if r["expect_refusal"]]

    def agg_hit(k, subset):
        if not subset:
            return None
        return sum(1 for r in subset if r[f"hit_at_{k}"]) / len(subset)

    def agg_page_hit(k, subset):
        vals = [r[f"page_hit_at_{k}"] for r in subset
                if r.get(f"page_hit_at_{k}") is not None]
        if not vals:
            return None
        return sum(1 for v in vals if v) / len(vals)

    def agg_field(key, subset):
        vals = [r[key] for r in subset if r.get(key) is not None]
        if not vals:
            return None
        return sum(1 for v in vals if v) / len(vals)

    faith = [r["judge"].get("faithfulness") for r in scored
             if r["judge"].get("faithfulness") is not None]
    corr = [r["judge"].get("correctness") for r in scored
            if r["judge"].get("correctness") is not None]
    ref_ok = [r["refusal_correct"] for r in refusals
              if r["refusal_correct"] is not None]

    # Milestone 6: Wilson 95% CIs for every proportion metric. Faithfulness
    # is pooled at the claim level (faithful claims / total claims).
    fclaims = [r["judge"].get("faithfulness_claims") or {}
               for r in scored]
    fc_faithful = sum(int(c.get("faithful", 0)) for c in fclaims)
    fc_total = sum(int(c.get("total", 0)) for c in fclaims)
    faith_ci = None
    if fc_total:
        lo, hi = wilson_ci(fc_faithful, fc_total)
        faith_ci = [round(lo, 4), round(hi, 4)]

    summary = {
        "n_queries": len(per_query),
        "hit_at_5": agg_hit(5, scored),
        "hit_at_10": agg_hit(10, scored),
        "hit_at_12": agg_hit(12, scored),
        "hit_at_5_all": agg_hit(5, per_query),
        "hit_at_10_all": agg_hit(10, per_query),
        "hit_at_12_all": agg_hit(12, per_query),
        "page_hit_at_5": agg_page_hit(5, scored),
        "page_hit_at_10": agg_page_hit(10, scored),
        "page_hit_at_12": agg_page_hit(12, scored),
        "page_hit_at_5_all": agg_page_hit(5, per_query),
        "page_hit_at_10_all": agg_page_hit(10, per_query),
        "page_hit_at_12_all": agg_page_hit(12, per_query),
        "page_hit_at_5_w1": agg_field("page_hit_at_5_w1", scored),
        "page_hit_at_10_w1": agg_field("page_hit_at_10_w1", scored),
        "page_hit_at_12_w1": agg_field("page_hit_at_12_w1", scored),
        "page_hit_at_5_w3": agg_field("page_hit_at_5_w3", scored),
        "page_hit_at_10_w3": agg_field("page_hit_at_10_w3", scored),
        "page_hit_at_12_w3": agg_field("page_hit_at_12_w3", scored),
        "page_hit_at_12_w1_ci95": _ci_for_binary(
            [r["page_hit_at_12_w1"] for r in scored]),
        "page_hit_at_12_w3_ci95": _ci_for_binary(
            [r["page_hit_at_12_w3"] for r in scored]),
        "n_page_queries": sum(
            1 for r in per_query
            if r.get("page_hit_at_5") is not None),
        "faithfulness_mean": mean(faith),
        "correctness_mean": mean(corr),
        "n_judged": len(faith),
        "refusal_accuracy": (sum(ref_ok) / len(ref_ok)) if ref_ok else None,
        "n_refusal": len(refusals),
        # Wilson 95% CIs ([lo, hi]) for all proportion metrics.
        "hit_at_5_ci95": _ci_for_binary([r["hit_at_5"] for r in scored]),
        "hit_at_10_ci95": _ci_for_binary([r["hit_at_10"] for r in scored]),
        "hit_at_12_ci95": _ci_for_binary([r["hit_at_12"] for r in scored]),
        "hit_at_5_all_ci95": _ci_for_binary(
            [r["hit_at_5"] for r in per_query]),
        "hit_at_10_all_ci95": _ci_for_binary(
            [r["hit_at_10"] for r in per_query]),
        "hit_at_12_all_ci95": _ci_for_binary(
            [r["hit_at_12"] for r in per_query]),
        "page_hit_at_5_ci95": _ci_for_binary(
            [r["page_hit_at_5"] for r in scored]),
        "page_hit_at_10_ci95": _ci_for_binary(
            [r["page_hit_at_10"] for r in scored]),
        "page_hit_at_12_ci95": _ci_for_binary(
            [r["page_hit_at_12"] for r in scored]),
        "page_hit_at_5_all_ci95": _ci_for_binary(
            [r["page_hit_at_5"] for r in per_query]),
        "page_hit_at_10_all_ci95": _ci_for_binary(
            [r["page_hit_at_10"] for r in per_query]),
        "page_hit_at_12_all_ci95": _ci_for_binary(
            [r["page_hit_at_12"] for r in per_query]),
        "correctness_mean_ci95": _ci_for_binary(corr),
        "faithfulness_mean_ci95": faith_ci,
        "refusal_accuracy_ci95": _ci_for_binary(ref_ok),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "backend_counts": {},
        "by_category": {},
        "pipeline": mode,
    }
    # Milestone 5 agent-mode telemetry + fallback contamination flag.
    ttfts = [r["ttft_s"] for r in per_query
             if r.get("ttft_s") is not None]
    summary["ttft_p50_s"] = percentile(ttfts, 50)
    summary["ttft_p95_s"] = percentile(ttfts, 95)
    e2e = [r["e2e_ttft_s"] for r in per_query
           if r.get("e2e_ttft_s") is not None]
    summary["e2e_ttft_p50_s"] = percentile(e2e, 50)
    summary["e2e_ttft_p95_s"] = percentile(e2e, 95)
    summary["llm_calls_total"] = sum(r.get("llm_calls", 0)
                                   for r in per_query)
    summary["llm_calls_mean"] = mean([r.get("llm_calls")
                                      for r in per_query])
    tok_tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for r in per_query:
        for k in tok_tot:
            tok_tot[k] += int((r.get("tokens") or {}).get(k, 0) or 0)
    summary["tokens_total"] = tok_tot
    summary["n_fallback_queries"] = sum(
        1 for r in per_query if r.get("fallback_contaminated"))
    summary["fallback_contaminated"] = bool(
        summary["n_fallback_queries"])
    summary["n_truncated"] = sum(1 for r in per_query if r.get("truncated"))
    summary["truncation_rate"] = (
        summary["n_truncated"] / len(per_query) if per_query else 0.0)
    summary["n_errors"] = sum(1 for r in per_query if r.get("error"))
    j_counts = {}
    for r in per_query:
        jm = str((r.get("judge") or {}).get("judge_model") or "unknown")
        j_counts[jm] = j_counts.get(jm, 0) + 1
    summary["judge_model_counts"] = j_counts
    summary["n_judge_unavailable"] = j_counts.get("judge_unavailable", 0)
    summary["pin_judge"] = bool(pin_judge)
    summary["use_history"] = bool(use_history)
    summary["use_cleanup"] = bool(use_cleanup)
    summary["prompt_parity"] = bool(prompt_parity)
    summary["workers"] = workers
    # Strict non-vacuous citation summary across ALL answerable queries:
    # requires >=1 parsed citation AND 100% of parsed citations valid
    # (matches make_eval_comparison_m19.py so there is one unified definition).
    cit_ok_vals = []
    cit_tot = 0
    cit_val = 0
    for r in scored:
        cc = (r.get("judge") or {}).get("citation_check")
        if cc is None:
            continue
        nc = int(cc.get("n_citations", 0) or 0)
        nv = int(cc.get("n_valid", 0) or 0)
        cit_tot += nc
        cit_val += nv
        cit_ok_vals.append(nc > 0 and nv == nc)
    summary["citation_ok_rate"] = (
        sum(cit_ok_vals) / len(cit_ok_vals) if cit_ok_vals else None)
    summary["citation_precision"] = (cit_val / cit_tot) if cit_tot else 0.0
    summary["citations_parsed_total"] = cit_tot
    summary["citations_valid_total"] = cit_val
    for r in per_query:
        summary["backend_counts"][r["backend_used"]] = \
            summary["backend_counts"].get(r["backend_used"], 0) + 1
    cats = sorted({r["category"] for r in per_query})
    for c in cats:
        sub = [r for r in per_query if r["category"] == c]
        summary["by_category"][c] = {
            "n": len(sub),
            "hit_at_5": agg_hit(5, sub),
            "hit_at_10": agg_hit(10, sub),
            "page_hit_at_5": agg_page_hit(5, sub),
            "page_hit_at_10": agg_page_hit(10, sub),
        }

    out = {
        "eval_file": os.path.basename(eval_path),
        "pipeline": mode,
        "generator_model": generator,
        "judge_model": judge,
        "retrieval_k": retrieval_k,
        "answer_context_k": ANSWER_CONTEXT_K,
        "search_mode": config.DEFAULT_SEARCH_MODE,
        "hybrid_alpha": config.HYBRID_ALPHA,
        "summary": summary,
        "per_query": per_query,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    _ok(f"wrote {out_path}")
    if summary.get("fallback_contaminated"):
        _warn(f"RUN CONTAMINATED: {summary['n_fallback_queries']} "
              f"quer(ies) used LM Studio fallback "
              f"(backend_counts={summary['backend_counts']})")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return out


def main():
    ap = argparse.ArgumentParser(description="RAG evaluation harness (book + page level)")
    ap.add_argument("--eval", default="eval_test.json",
                    help="eval JSON file (default: eval_test.json)")
    ap.add_argument("--out", default="eval_baseline.json",
                    help="output JSON path")
    ap.add_argument("--limit", type=int, default=None,
                    help="only run first N queries (smoke test)")
    ap.add_argument("--generator", default=DEFAULT_GENERATOR,
                    help="preferred Gemini generator model")
    ap.add_argument("--judge", default=DEFAULT_JUDGE,
                    help="Gemini judge model (must differ from generator)")
    ap.add_argument("--k", type=int, default=EVAL_RETRIEVAL_K,
                    help="retrieval depth for Hit@K")
    ap.add_argument("--mode", choices=["rag", "agent"], default="rag",
                    help="'rag' = M1-M3 pipeline; 'agent' = Milestone-5 "
                         "AgentPipeline (router + sufficiency + streaming)")
    ap.add_argument("--no-pin-judge", action="store_true",
                    help="allow judge model failover (default: pinned)")
    ap.add_argument("--no-history", action="store_true",
                    help="ignore entry['history'] in rag mode (default: on)")
    ap.add_argument("--cleanup", action="store_true",
                    help="run LLM query cleanup before retrieval in rag mode")
    ap.add_argument("--prompt-parity", action="store_true",
                    help="use agentic _ANSWER_SYSTEM + [Book, p. N] labels + "
                         "T=0.0 in rag mode for apples-to-apples comparison")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel worker threads across API key pool (default 1)")
    args = ap.parse_args()

    if args.generator == args.judge:
        raise SystemExit("generator and judge models must differ")

    if os.path.isabs(args.eval):
        eval_path = args.eval
    elif os.path.isfile(os.path.join(BASE_DIR, args.eval)):
        eval_path = os.path.join(BASE_DIR, args.eval)
    else:
        eval_path = os.path.join(BASE_DIR, "evals", "datasets", args.eval)
    out_path = args.out if os.path.isabs(args.out) else \
        os.path.join(BASE_DIR, args.out)

    print("=" * 62)
    print(f"  RAG EVAL  |  mode={args.mode} book-level + page-level "
          f"retrieval + answer quality")
    print(f"  eval={os.path.basename(eval_path)} generator={args.generator} "
          f"judge={args.judge}")
    print("=" * 62)
    out = run_eval(eval_path, out_path, limit=args.limit,
                   generator=args.generator, judge=args.judge,
                   retrieval_k=args.k, mode=args.mode,
                   pin_judge=not args.no_pin_judge,
                   use_history=not args.no_history,
                   use_cleanup=args.cleanup,
                   prompt_parity=args.prompt_parity,
                   workers=args.workers)
    if out["summary"].get("fallback_contaminated"):
        print("\n[FAIL] eval run contaminated by LM Studio fallback; "
              "results must not be used for milestone gates.", flush=True)
        sys.exit(2)
    if out["summary"].get("n_truncated", 0) > 0:
        print(f"\n[FAIL] eval run has {out['summary']['n_truncated']} "
              f"truncated answer(s); results must not be used for gates.",
              flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
