# prepare_eval_v3.py
"""Milestone 12 - eval_test_v3.json verification / enrichment script.

Performs four checks on eval_test_v3.json:

  (a) Zero normalized-question overlap with eval_tune_v2.json and
      eval_test_v2.json.
  (b) Zero Maths / Literature / Sanskrit / Hindi ANSWERABLE queries
      (out-of-corpus queries on those subjects must be refusals).
  (c) Every expected_books entry exists in data/metadata.json.
  (d) For every answerable entry whose source.pdf_idx is null, locate
      the matching page(s) in data/pages/{book_id}.jsonl by scoring
      pages against required_keywords / expected_answer_points, then
      populate source.pdf_idx, source.printed_label and
      source.relative_path. Entries that fail corpus verification are
      reported.

The 150 queries themselves are NEVER modified - only the source.*
provenance fields are enriched.

All print() output is ASCII-only. Exits 0 on success, 1 on failure.
"""

import json
import os
import re
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

EVAL_PATH = os.path.join(BASE_DIR, "eval_test_v3.json")
TUNE_PATH = os.path.join(BASE_DIR, "eval_tune_v2.json")
TEST_V2_PATH = os.path.join(BASE_DIR, "eval_test_v2.json")
META_PATH = os.path.join(BASE_DIR, "data", "metadata.json")
PAGES_DIR = os.path.join(BASE_DIR, "data", "pages")

# Subjects that must never appear as answerable (in-corpus) queries.
FORBIDDEN_SUBJECT_RE = re.compile(
    r"\bmaths?\b|\bmathematics\b|\bsanskrit\b|\bhindi\b|"
    r"\bliterature\b|\balgebra\b|\bgeometry\b|\bcalculus\b",
    re.IGNORECASE,
)

FAILURES = []


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}")


def _fail(msg):
    print(f"[FAIL] {_ascii(msg)}")
    FAILURES.append(str(msg))


def _info(msg):
    print(f"[INFO] {_ascii(msg)}")


def normalize_question(q):
    """Lowercase, strip punctuation, collapse whitespace."""
    q = q.lower()
    q = re.sub(r"[^a-z0-9]+", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def _norm_text(text):
    """Normalize unicode/math-symbol variants so keywords match OCR'd
    page text (e.g. U+2206 INCREMENT vs U+0394 GREEK DELTA, unicode
    minus/dashes)."""
    t = (text or "").lower()
    for a, b in (("∆", "Δ"), ("−", "-"), ("–", "-"), ("—", "-"),
                 ("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
        t = t.replace(a, b)
    return t


STOPWORDS = {
    "what", "which", "where", "when", "does", "do", "is", "are", "the",
    "a", "an", "of", "in", "on", "to", "and", "or", "for", "with",
    "how", "why", "explain", "state", "give", "describe", "about",
    "between", "from", "that", "this", "it", "its", "as", "by", "at",
    "be", "been", "was", "were", "will", "would", "can", "could",
    "their", "they", "them", "there", "than", "then", "into", "over",
    "under", "each", "any", "all", "some", "such", "not", "no", "if",
    "class", "ncert", "textbook", "book", "chapter", "according",
}


def _kw_match(pattern, text):
    """required_keywords entries are regex-ish; fall back to substring.
    Both pattern and text are unicode-normalized first."""
    text_n = _norm_text(text)
    try:
        return re.search(pattern, text_n, re.IGNORECASE) is not None
    except re.error:
        return _norm_text(pattern) in text_n


def _phrase_match(phrase, text):
    """expected_answer_points are prose phrases; try substring, then a
    content-word overlap fallback for long phrases."""
    norm = re.sub(r"\s+", " ", _norm_text(phrase)).strip()
    if norm and norm in text:
        return True
    words = [w for w in re.findall(r"[a-z0-9]+", norm) if len(w) >= 4]
    if not words:
        return False
    hits = sum(1 for w in words if w in text)
    return hits >= max(1, int(0.6 * len(words)))


def _question_terms(entry):
    """Content words from the question itself - fallback signal for
    arithmetic entries whose required_keywords describe the numeric
    ANSWER (which never appears verbatim in the book)."""
    words = re.findall(r"[a-z][a-z\-']{4,}",
                       _norm_text(entry.get("question", "")))
    return [w for w in words if w not in STOPWORDS]


def score_page(page, entry):
    text = page.get("text", "") or ""
    low = _norm_text(text)
    kw_hits = [k for k in entry.get("required_keywords") or []
               if _kw_match(k, text)]
    ap_hits = [p for p in entry.get("expected_answer_points") or []
               if _phrase_match(p, low)]
    q_terms = _question_terms(entry)
    q_hits = [w for w in q_terms if w in low]
    # keyword hits weigh most, answer-point phrases next, loose question
    # terms least (they are generic and only used as a weak signal).
    return (len(kw_hits) * 3 + len(ap_hits) * 2 + min(len(q_hits), 4),
            kw_hits, ap_hits, q_hits)


def load_pages(book_id):
    path = os.path.join(PAGES_DIR, book_id + ".jsonl")
    pages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pages.append(json.loads(line))
    return pages


def check_overlap(entries, meta_by_id):
    print("\n=== (a) NORMALIZED-QUESTION OVERLAP vs v2 SETS ===")
    seen = {}
    for e in entries:
        n = normalize_question(e.get("question", ""))
        seen.setdefault(n, []).append(e["id"])
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    if dups:
        _fail(f"duplicate normalized questions inside v3: {dups}")
    else:
        _ok(f"150 v3 questions internally unique "
            f"({len(seen)} distinct normalized forms)")

    overlap_total = 0
    for path, label in ((TUNE_PATH, "eval_tune_v2.json"),
                        (TEST_V2_PATH, "eval_test_v2.json")):
        old = json.load(open(path, encoding="utf-8"))
        old_norm = {normalize_question(e.get("question", ""))
                    for e in old if isinstance(e, dict)}
        hits = [(qid, n) for n, ids in seen.items() if n in old_norm
                for qid in ids]
        # also flag near-dupes via shared 8-word shingles? keep exact norm.
        if hits:
            overlap_total += len(hits)
            _fail(f"{label}: {len(hits)} overlapping normalized "
                  f"question(s): {hits[:5]}")
        else:
            _ok(f"0 normalized-question overlap with {label} "
                f"({len(old)} entries checked)")
    return overlap_total == 0


def check_forbidden_subjects(entries):
    print("\n=== (b) FORBIDDEN-SUBJECT ANSWERABLE QUERIES ===")
    bad = []
    for e in entries:
        if e.get("expect_refusal"):
            continue
        text = " ".join([e.get("question", ""),
                         " ".join(e.get("expected_books") or [])])
        if FORBIDDEN_SUBJECT_RE.search(text):
            bad.append((e["id"], e["question"][:90]))
    if bad:
        for b in bad:
            _fail(f"answerable forbidden-subject query {b[0]}: {b[1]}")
    else:
        _ok("0 answerable Maths/Literature/Sanskrit/Hindi queries")
    # sanity: refusal entries may legitimately mention them
    ref = [e["id"] for e in entries
           if e.get("expect_refusal")
           and FORBIDDEN_SUBJECT_RE.search(e.get("question", ""))]
    _info(f"{len(ref)} refusal entries mention forbidden subjects "
          f"(expected): {ref}")
    return not bad


def check_expected_books(entries, meta_by_id):
    print("\n=== (c) EXPECTED_BOOKS EXIST IN data/metadata.json ===")
    bad = []
    n_books = 0
    for e in entries:
        for b in e.get("expected_books") or []:
            n_books += 1
            if b not in meta_by_id:
                bad.append((e["id"], b))
    if bad:
        for b in bad:
            _fail(f"{b[0]}: expected_book {b[1]!r} not in metadata.json")
    else:
        _ok(f"all {n_books} expected_books entries across 150 queries "
            "exist in data/metadata.json")
    return not bad


def enrich_sources(entries, meta_by_id):
    print("\n=== (d) PDF_IDX ENRICHMENT vs data/pages/*.jsonl ===")
    cache = {}
    n_populated = n_already = n_refusal = 0
    failures = []
    weak = []
    for e in entries:
        src = e.get("source")
        if not src:
            n_refusal += 1
            continue
        book_id = src.get("book_id")
        if src.get("pdf_idx") is not None:
            n_already += 1
            continue
        if book_id not in cache:
            cache[book_id] = load_pages(book_id)
        pages = cache[book_id]
        best, best_score, best_kw, best_ap, best_q, best_page = \
            -1, -1, [], [], [], None
        for p in pages:
            sc, kws, aps, qhs = score_page(p, e)
            if sc > best_score or (sc == best_score and sc > 0
                                   and p["pdf_idx"] < best):
                best, best_score, best_kw, best_ap, best_q, best_page = \
                    p["pdf_idx"], sc, kws, aps, qhs, p
        # A page is corpus-verified if it carries at least one real
        # signal: a required keyword, an answer-point phrase, or >=3
        # question content terms (covers arithmetic entries whose
        # required_keywords describe the computed answer, not the book).
        verified = bool(best_kw) or bool(best_ap) or len(best_q) >= 3
        if best_page is None or best_score <= 0 or not verified:
            failures.append((e["id"], book_id, best_score, best_kw,
                             best_ap, best_q))
            continue
        meta = meta_by_id[book_id]
        src["pdf_idx"] = best_page["pdf_idx"]
        src["printed_label"] = best_page.get("printed_label")
        src["relative_path"] = meta["relative_path"]
        n_populated += 1
        if not best_kw:
            weak.append((e["id"], best_page["pdf_idx"], best_score,
                         best_kw, best_ap, best_q))
    _info(f"populated pdf_idx for {n_populated} entries; "
          f"{n_already} already had pdf_idx; {n_refusal} refusal entries "
          "have source=null")
    if weak:
        _info(f"{len(weak)} entries verified without a required-keyword "
              "hit (answer-point/question-term evidence only):")
        for w in weak:
            _info(f"  {w[0]} pdf_idx={w[1]} score={w[2]} "
                  f"kw={w[3]} ap={w[4]} q_terms={w[5]}")
    if failures:
        for f_ in failures:
            _fail(f"corpus verification failed for {f_[0]} "
                  f"({f_[1]}): best score={f_[2]} kw={f_[3]} "
                  f"ap={f_[4]} q_terms={f_[5]}")
    else:
        _ok(f"all {n_populated} enriched entries matched a page in "
           "data/pages/*.jsonl")
    return not failures


def main():
    print("=" * 62)
    print("  MILESTONE 12 - eval_test_v3.json PREPARE / VERIFY")
    print(f"  repo: {BASE_DIR}")
    print("=" * 62)

    entries = json.load(open(EVAL_PATH, encoding="utf-8"))
    if len(entries) != 150:
        _fail(f"expected 150 queries, found {len(entries)}")
    else:
        _ok("eval_test_v3.json contains exactly 150 queries")

    meta = json.load(open(META_PATH, encoding="utf-8"))
    meta_by_id = {m["book_id"]: m for m in meta}

    ok_overlap = check_overlap(entries, meta_by_id)
    ok_subjects = check_forbidden_subjects(entries)
    ok_books = check_expected_books(entries, meta_by_id)
    ok_enrich = enrich_sources(entries, meta_by_id)

    if ok_enrich:
        with open(EVAL_PATH, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=1, ensure_ascii=False)
            f.write("\n")
        _info(f"wrote enriched eval_test_v3.json -> {EVAL_PATH}")

    print("\n" + "=" * 62)
    if FAILURES:
        print(f"  RESULT: {len(FAILURES)} CHECK(S) FAILED")
        for f_ in FAILURES:
            print(f"    - {_ascii(f_)}")
        print("=" * 62)
        sys.exit(1)
    print("  RESULT: ALL CHECKS PASSED")
    print("=" * 62)
    sys.exit(0)


if __name__ == "__main__":
    main()
