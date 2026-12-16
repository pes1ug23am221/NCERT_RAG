# verify_m2.py
"""Milestone 2 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline (chunk_store.json is allowed to
     change -- it was backfilled, not rebuilt).
  2. faiss_store/chunk_store.json.bak_m2 backup exists and every chunk now
     carries pdf_idx (int within [0, total_pages)) and printed_label.
  3. data/pages/{book_id}.jsonl exists for all 76 books; every line has
     pdf_idx / printed_label / text; page counts match _stats.json.
  4. extraction_check.md exists and reports per-book empty/near-empty rows.
  5. eval_baseline_v2.json exists with page-level Hit@5/Hit@10 summary fields
     and n_page_queries > 0.
  6. Unit tests pass: python -m unittest tests.test_filters (proves filtered
     search returns k results when k matches exist and rag_query() is
     unchanged).
  7. Live filtered-search check on the real index: hybrid_search with a
     book_id filter returns k results when >= k chunks match (uses LM Studio
     embeddings; skipped with a warning only if LM Studio is unreachable --
     counted as a failure since the environment requires it).

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import subprocess
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

FAILURES = []

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}")


def _fail(msg):
    print(f"[FAIL] {_ascii(msg)}")
    FAILURES.append(str(msg))


def _info(msg):
    print(f"[INFO] {_ascii(msg)}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hashes():
    print("\n=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===")
    for rel, expected in M0_HASHES.items():
        path = os.path.join(BASE_DIR, rel)
        if not os.path.isfile(path):
            _fail(f"missing file: {rel}")
            continue
        actual = _sha256(path)
        if actual == expected:
            _ok(f"{rel} sha256={actual} (unchanged vs M0)")
        else:
            _fail(f"{rel} sha256={actual} != M0 {expected}")


def check_chunk_store():
    print("\n=== 2. CHUNK STORE BACKFILL ===")
    backup = os.path.join(BASE_DIR, "faiss_store", "chunk_store.json.bak_m2")
    store = os.path.join(BASE_DIR, "faiss_store", "chunk_store.json")
    if not os.path.isfile(backup):
        _fail("missing backup faiss_store/chunk_store.json.bak_m2")
    else:
        _ok("backup chunk_store.json.bak_m2 exists "
           f"(sha256={_sha256(backup)[:16]}...)")
    if not os.path.isfile(store):
        _fail("missing faiss_store/chunk_store.json")
        return
    with open(store, encoding="utf-8") as f:
        chunks = json.load(f)
    with open(os.path.join(BASE_DIR, "data", "metadata.json"),
              encoding="utf-8") as f:
        meta = {b["book_id"]: b for b in json.load(f)}
    rel2book = {b["relative_path"]: b for b in meta.values()}

    bad = []
    n_pages_fields = 0
    for c in chunks:
        book = rel2book.get(c.get("doc_id"))
        total = (book or {}).get("total_pages")
        pi = c.get("pdf_idx")
        pl = c.get("printed_label")
        if not isinstance(pi, int) or pi < 0 or \
                (total is not None and pi >= total):
            bad.append((c.get("chunk_id"), pi))
        if pl in (None, ""):
            bad.append((c.get("chunk_id"), "printed_label"))
        if "book_id" in c:
            n_pages_fields += 1
    if bad:
        _fail(f"{len(bad)} chunks missing/invalid pdf_idx or printed_label "
              f"(first: {bad[:3]})")
    else:
        _ok(f"all {len(chunks)} chunks have valid pdf_idx + printed_label "
           f"(+book_id on {n_pages_fields})")


def check_page_store():
    print("\n=== 3. RAW PAGE STORE data/pages/ ===")
    pages_dir = os.path.join(BASE_DIR, "data", "pages")
    with open(os.path.join(BASE_DIR, "data", "metadata.json"),
              encoding="utf-8") as f:
        books = json.load(f)
    stats_path = os.path.join(pages_dir, "_stats.json")
    stats = {}
    if os.path.isfile(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            stats = {b["book_id"]: b for b in json.load(f)["books"]}
    missing, bad_lines, total_lines = [], 0, 0
    for b in books:
        bid = b["book_id"]
        path = os.path.join(pages_dir, f"{bid}.jsonl")
        if not os.path.isfile(path):
            missing.append(bid)
            continue
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue
                if not all(k in rec for k in
                           ("pdf_idx", "printed_label", "text")):
                    bad_lines += 1
        total_lines += n
        st = stats.get(bid, {})
        if st.get("pages") not in (None, n):
            _fail(f"{bid}: jsonl pages {n} != _stats {st.get('pages')}")
    if missing:
        _fail(f"missing page-store files: {missing[:5]} ({len(missing)} total)")
    elif bad_lines:
        _fail(f"{bad_lines} malformed page-store lines")
    else:
        _ok(f"all {len(books)} books have data/pages/{{book_id}}.jsonl; "
           f"{total_lines} page records, all with pdf_idx/printed_label/text")


def check_extraction_report():
    print("\n=== 4. EXTRACTION CHECK REPORT ===")
    path = os.path.join(BASE_DIR, "extraction_check.md")
    if not os.path.isfile(path):
        _fail("missing extraction_check.md")
        return
    with open(path, encoding="utf-8") as f:
        text = f.read()
    n_books = text.count("ncert_class")
    if "empty" in text and "near" in text and n_books >= 76:
        _ok(f"extraction_check.md present, covers {n_books} book rows")
    else:
        _fail("extraction_check.md missing empty/near-empty per-book table")


def check_baseline_v2():
    print("\n=== 5. EVAL BASELINE V2 (page-level) ===")
    path = os.path.join(BASE_DIR, "eval_baseline_v2.json")
    if not os.path.isfile(path):
        _fail("missing eval_baseline_v2.json")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary") or {}
    per_query = data.get("per_query") or []
    required = ["page_hit_at_5", "page_hit_at_10", "hit_at_5", "hit_at_10",
                "n_page_queries"]
    missing = [k for k in required if k not in summary]
    if missing:
        _fail(f"summary missing page-level fields: {missing}")
    else:
        _ok("summary contains book-level + page-level Hit@5/Hit@10")
    if summary.get("n_page_queries", 0) > 0:
        _ok(f"n_page_queries={summary['n_page_queries']} "
           f"page_hit@5={summary.get('page_hit_at_5')} "
           f"page_hit@10={summary.get('page_hit_at_10')}")
    else:
        _fail("n_page_queries is 0 -- page-level metrics not computed")
    if len(per_query) != 30:
        _fail(f"per_query has {len(per_query)} records (expected 30)")
    else:
        _ok("30 per-query records present")


def check_unit_tests():
    print("\n=== 6. UNIT TESTS ===")
    try:
        out = subprocess.run(
            [sys.executable, "-m", "unittest", "tests.test_filters", "-v"],
            capture_output=True, text=True, cwd=BASE_DIR, timeout=300,
        )
        tail = "\n".join((out.stdout + out.stderr).splitlines()[-8:])
        print("  " + tail.replace("\n", "\n  "))
        if out.returncode == 0 and "OK" in out.stderr + out.stdout:
            _ok("tests.test_filters: all tests passed")
        else:
            _fail(f"tests.test_filters exited {out.returncode}")
    except Exception as exc:
        _fail(f"could not run unit tests: {exc}")


def check_live_filtered_search():
    print("\n=== 7. LIVE FILTERED SEARCH (real index, k-guarantee) ===")
    code = r"""
import sys, json
sys.path.insert(0, r"D:\a")
import rag_pipeline, faiss_store
import faiss_store.vector_store as vs
if not rag_pipeline.load_index_if_exists():
    raise SystemExit("no index")
faiss_store._index = vs._index
chunks = vs.get_chunks()
# pick the book_id with the most chunks -> guaranteed >= k matches
from collections import Counter
import metadata_filters
cnt = Counter(metadata_filters.book_id_for_doc(c.get("doc_id","")) for c in chunks)
bid, n = cnt.most_common(1)[0]
k = 5
if n < k:
    raise SystemExit(f"largest book has only {n} chunks")
res = rag_pipeline.hybrid_search("What is photosynthesis?", k=k,
                                 filters={"book_id": bid})
assert len(res) == k, f"expected {k} got {len(res)}"
assert all(r.get("book_id") == bid for r in res), "filter leaked"
for f in ("class_label","subject","title","stream","pdf_idx","printed_label"):
    assert f in res[0], f"missing field {f}"
print(f"OK book_id={bid} chunks={n} returned={len(res)}")
"""
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=BASE_DIR, timeout=300,
        )
        lines = [ln for ln in (out.stdout + out.stderr).splitlines()
                 if ln.strip()]
        for ln in lines[-6:]:
            print("  " + _ascii(ln))
        if out.returncode == 0 and any("OK book_id=" in ln for ln in lines):
            _ok("hybrid_search book_id filter returned k=5 matching results")
        else:
            _fail(f"live filtered search failed (exit {out.returncode})")
    except Exception as exc:
        _fail(f"live filtered search error: {exc}")


def main():
    print("=" * 62)
    print("  MILESTONE 2 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_chunk_store()
    check_page_store()
    check_extraction_report()
    check_baseline_v2()
    check_unit_tests()
    check_live_filtered_search()

    print("\n" + "=" * 62)
    if FAILURES:
        print(f"  RESULT: {len(FAILURES)} CHECK(S) FAILED")
        for f_ in FAILURES:
            print(f"    - {f_}")
        print("=" * 62)
        sys.exit(1)
    print("  RESULT: ALL CHECKS PASSED")
    print("=" * 62)
    sys.exit(0)


if __name__ == "__main__":
    main()
