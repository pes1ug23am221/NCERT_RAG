# verify_m12.py
"""Milestone 12 verification gate - sealed eval_test_v3.json.

Checks:
  1. eval_test_v3.json contains exactly 150 well-formed queries.
  2. Zero normalized-question overlap with eval_tune_v2.json and
     eval_test_v2.json.
  3. Zero answerable Maths/Literature/Sanskrit/Hindi queries.
  4. Every expected_books entry exists in data/metadata.json.
  5. Every answerable entry has source.pdf_idx populated and VERIFIED
     against data/pages/{book_id}.jsonl: the page exists, printed_label
     and relative_path match metadata, and the page is the argmax
     keyword/answer-point/question-term match for that entry.
  6. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json
     UNCHANGED vs the Milestone-0 baseline.
  7. git status contains only the expected Milestone-12 files plus the
     pre-existing untracked docs.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

import prepare_eval_v3 as prep  # noqa: E402

FAILURES = []

EVAL_PATH = os.path.join(BASE_DIR, "eval_test_v3.json")
META_PATH = os.path.join(BASE_DIR, "data", "metadata.json")
PAGES_DIR = os.path.join(BASE_DIR, "data", "pages")

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

EXPECTED_PATHS = {
    "eval_test_v3.json",
    "scripts/prepare_eval_v3.py",
    "scripts/verify_m12.py",
    "GATE_REPORT.md",
}
PREEXISTING_UNTRACKED = {
    "EVAL_REPORT_FOR_CLAUDE.md",
    "M9_RESULTS_FOR_CLAUDE.md",
    "QUERY_GEN_SPEC_FOR_CLAUDE.md",
    "delegation_v2.md",
    "delegation_v3.md",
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


# ── 1. shape / schema ────────────────────────────────────────────────────────

def check_shape(entries):
    print("\n=== 1. eval_test_v3.json SHAPE (150 queries) ===")
    if len(entries) != 150:
        _fail(f"expected 150 queries, found {len(entries)}")
        return False
    _ok("150 queries present")
    ids = [e.get("id") for e in entries]
    if len(set(ids)) != 150 or any(not i for i in ids):
        _fail("query ids missing or duplicated")
    else:
        _ok("150 unique ids (v3-001..v3-150)")
    bad = [e.get("id") for e in entries
           if not isinstance(e.get("question"), str)
           or not e["question"].strip()
           or not isinstance(e.get("expected_books"), list)
           or not isinstance(e.get("expect_refusal"), bool)]
    if bad:
        _fail(f"malformed entries: {bad}")
    else:
        _ok("all entries have nonempty question, expected_books list, "
            "expect_refusal bool")
    n_answer = sum(1 for e in entries if not e["expect_refusal"])
    n_refuse = sum(1 for e in entries if e["expect_refusal"])
    _info(f"answerable={n_answer} refusal={n_refuse}")
    no_src = [e["id"] for e in entries
              if not e["expect_refusal"] and not e.get("source")]
    if no_src:
        _fail(f"answerable entries missing source: {no_src}")
    else:
        _ok("every answerable entry has a source block")
    return True


# ── 2/3/4. overlap, subjects, expected_books ─────────────────────────────────

def check_overlap_and_subjects(entries):
    print("\n=== 2. NORMALIZED-QUESTION OVERLAP vs v2 SETS ===")
    ok = True
    v3_norm = {prep.normalize_question(e.get("question", "")): e["id"]
               for e in entries}
    if len(v3_norm) != len(entries):
        _fail("duplicate normalized questions inside eval_test_v3.json")
        ok = False
    for path, label in ((prep.TUNE_PATH, "eval_tune_v2.json"),
                        (prep.TEST_V2_PATH, "eval_test_v2.json")):
        old = json.load(open(path, encoding="utf-8"))
        old_norm = {prep.normalize_question(e.get("question", ""))
                    for e in old if isinstance(e, dict)}
        hits = [qid for n, qid in v3_norm.items() if n in old_norm]
        if hits:
            _fail(f"{label}: overlapping normalized questions {hits}")
            ok = False
        else:
            _ok(f"0 overlap with {label} ({len(old)} entries)")

    print("\n=== 3. FORBIDDEN-SUBJECT ANSWERABLE QUERIES ===")
    bad = [e["id"] for e in entries
           if not e["expect_refusal"]
           and prep.FORBIDDEN_SUBJECT_RE.search(
               e.get("question", "")
               + " " + " ".join(e.get("expected_books") or []))]
    if bad:
        _fail(f"answerable Maths/Literature/Sanskrit/Hindi queries: {bad}")
        ok = False
    else:
        _ok("0 answerable Maths/Literature/Sanskrit/Hindi queries")
    return ok


def check_expected_books(entries, meta_by_id):
    print("\n=== 4. EXPECTED_BOOKS IN data/metadata.json ===")
    bad = [(e["id"], b) for e in entries
           for b in (e.get("expected_books") or []) if b not in meta_by_id]
    n = sum(len(e.get("expected_books") or []) for e in entries)
    if bad:
        _fail(f"unknown expected_books: {bad}")
    else:
        _ok(f"all {n} expected_books entries exist in metadata.json")
    return not bad


# ── 5. source.pdf_idx populated + verified vs pages ──────────────────────────

def check_sources(entries, meta_by_id):
    print("\n=== 5. SOURCE.PDF_IDX POPULATED + VERIFIED vs data/pages ===")
    cache = {}
    n_checked = n_populated = 0
    failures = []
    for e in entries:
        if e["expect_refusal"]:
            continue
        n_checked += 1
        src = e.get("source") or {}
        book_id = src.get("book_id")
        idx = src.get("pdf_idx")
        if idx is None:
            failures.append((e["id"], "pdf_idx is null"))
            continue
        n_populated += 1
        meta = meta_by_id.get(book_id)
        if meta is None:
            failures.append((e["id"], f"unknown book_id {book_id}"))
            continue
        if src.get("relative_path") != meta["relative_path"]:
            failures.append((e["id"], "relative_path mismatch"))
            continue
        if book_id not in cache:
            cache[book_id] = {p["pdf_idx"]: p
                              for p in prep.load_pages(book_id)}
        pmap = cache[book_id]
        page = pmap.get(idx)
        if page is None:
            failures.append((e["id"], f"pdf_idx {idx} not in pages file"))
            continue
        if src.get("printed_label") != page.get("printed_label"):
            failures.append((e["id"], "printed_label mismatch "
                             f"({src.get('printed_label')!r} vs "
                             f"{page.get('printed_label')!r})"))
            continue
        # argmax re-check: the populated page must be the best-scoring
        # page for this entry under the same deterministic rule used
        # by prepare_eval_v3.py.
        best_idx, best_score = -1, -1
        for p in pmap.values():
            sc, _k, _a, _q = prep.score_page(p, e)
            if sc > best_score or (sc == best_score and sc > 0
                                   and p["pdf_idx"] < best_idx):
                best_idx, best_score = p["pdf_idx"], sc
        if idx != best_idx or best_score <= 0:
            failures.append((e["id"],
                             f"pdf_idx {idx} is not verified argmax "
                             f"(argmax={best_idx} score={best_score})"))
    _info(f"{n_populated}/{n_checked} answerable entries have pdf_idx")
    if failures:
        for f_ in failures[:20]:
            _fail(f"source verification failed {f_[0]}: {f_[1]}")
        if len(failures) > 20:
            _fail(f"... and {len(failures) - 20} more")
    else:
        _ok(f"all {n_checked} answerable sources verified against "
           "data/pages/*.jsonl (argmax page match, labels consistent)")
    return not failures


# ── 6. index hashes vs M0 ────────────────────────────────────────────────────

def check_hashes():
    print("\n=== 6. INDEX SHA-256 vs MILESTONE-0 BASELINE ===")
    ok = True
    for rel, expected in M0_HASHES.items():
        path = os.path.join(BASE_DIR, rel)
        if not os.path.isfile(path):
            _fail(f"missing file: {rel}")
            ok = False
            continue
        actual = _sha256(path)
        if actual == expected:
            _ok(f"{rel} sha256={actual} (unchanged vs M0)")
        else:
            _fail(f"{rel} sha256={actual} != M0 {expected}")
            ok = False
    emb = os.path.join(BASE_DIR, "data", "embeddings.npy")
    if os.path.isfile(emb):
        _info(f"data/embeddings.npy sha256={_sha256(emb)} (informational)")
    return ok


# ── 7. git status ────────────────────────────────────────────────────────────

def check_git_status():
    print("\n=== 7. GIT STATUS (expected M12 files only) ===")
    out = subprocess.run(["git", "status", "--porcelain"],
                         capture_output=True, text=True,
                         cwd=BASE_DIR, timeout=60)
    paths = []
    for line in out.stdout.splitlines():
        p = line[3:].strip().strip('"')
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        paths.append(p.replace("\\", "/"))
    unexpected = [p for p in paths
                  if p not in EXPECTED_PATHS
                  and p not in PREEXISTING_UNTRACKED]
    if unexpected:
        _fail(f"unexpected files in git status: {unexpected}")
    else:
        _ok(f"git status clean: {len(paths)} path(s), all expected M12 "
           "deliverables or pre-existing untracked files")
        for p in sorted(paths):
            tag = " (pre-existing untracked)" \
                if p in PREEXISTING_UNTRACKED else ""
            print(f"    - {p}{tag}")
    # confirm forbidden-subject docs remain untracked
    still = [p for p in paths if p in PREEXISTING_UNTRACKED]
    if len(still) == len(PREEXISTING_UNTRACKED):
        _ok("all 5 coordinator docs remain untracked")
    else:
        _info(f"untracked coordinator docs present: {still}")


def main():
    print("=" * 62)
    print("  MILESTONE 12 VERIFICATION GATE - eval_test_v3.json")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    entries = json.load(open(EVAL_PATH, encoding="utf-8"))
    meta = json.load(open(META_PATH, encoding="utf-8"))
    meta_by_id = {m["book_id"]: m for m in meta}

    ok_shape = check_shape(entries)
    if ok_shape:
        check_overlap_and_subjects(entries)
        check_expected_books(entries, meta_by_id)
        check_sources(entries, meta_by_id)
    check_hashes()
    check_git_status()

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
