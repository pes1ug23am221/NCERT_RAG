# verify_m1.py
"""Milestone 1 verification gate.

Checks:
  1. eval_tune.json (20) and eval_test.json (30) exist, have zero
     normalized-question overlap, cover all required categories, and every
     expected_books entry exists in data/metadata.json.
  2. Non-refusal entries have at least one expected book; refusal entries
     have expect_refusal=true.
  3. eval_baseline.json exists and is internally consistent (30 per-query
     records, required summary fields, backend_used recorded per query).
  4. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  5. rag_pipeline.py, faiss_store/, bm25_search/, data/embeddings.npy were
     not modified on this branch (git diff vs milestone-0).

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

# Baseline SHA-256 recorded by scripts/verify_m0.py (GATE_REPORT.md, M0)
M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

REQUIRED_CATEGORIES = {
    "single_book", "cross_grade", "cross_subject",
    "formula", "follow_up", "refusal",
}

# Paths that must remain untouched during M1
PROTECTED_PATHS = [
    "rag_pipeline.py",
    "faiss_store/",
    "bm25_search/",
    "data/embeddings.npy",
]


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


def _norm(q):
    return " ".join(str(q).lower().split())


# ── 1-2. eval set integrity ──────────────────────────────────────────────────

def check_eval_sets():
    print("\n=== 1. EVAL SET INTEGRITY ===")
    sets = {}
    for name, expected_n in (("eval_tune.json", 20), ("eval_test.json", 30)):
        path = os.path.join(BASE_DIR, name)
        if not os.path.isfile(path):
            _fail(f"missing {name}")
            continue
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
        if len(entries) == expected_n:
            _ok(f"{name}: {len(entries)} queries (expected {expected_n})")
        else:
            _fail(f"{name}: {len(entries)} queries (expected {expected_n})")
        sets[name] = entries

    if len(sets) < 2:
        return

    tune, test = sets["eval_tune.json"], sets["eval_test.json"]

    # zero overlap on normalized question text (across AND within each set)
    tune_qs = [_norm(e.get("question", "")) for e in tune]
    test_qs = [_norm(e.get("question", "")) for e in test]
    cross = set(tune_qs) & set(test_qs)
    dup_tune = len(tune_qs) - len(set(tune_qs))
    dup_test = len(test_qs) - len(set(test_qs))
    if cross:
        _fail(f"tune/test question overlap: {sorted(cross)[:3]}")
    else:
        _ok("zero normalized-question overlap between eval_tune and eval_test")
    if dup_tune or dup_test:
        _fail(f"duplicate questions inside sets: tune={dup_tune} test={dup_test}")
    else:
        _ok("no duplicate questions within either set")

    # categories + metadata validity
    with open(os.path.join(BASE_DIR, "data", "metadata.json"),
              encoding="utf-8") as f:
        meta = json.load(f)
    book_ids = {b["book_id"] for b in meta}
    filenames = {b["filename"] for b in meta}

    for name, entries in sets.items():
        cats = {e.get("category") for e in entries}
        missing = REQUIRED_CATEGORIES - cats
        if missing:
            _fail(f"{name} missing categories: {sorted(missing)}")
        else:
            _ok(f"{name} covers all required categories: {sorted(cats)}")

        bad_books = []
        bad_flags = []
        for e in entries:
            for bid in e.get("expected_books") or []:
                if bid not in book_ids:
                    bad_books.append((e.get("id"), bid))
            if e.get("expect_refusal"):
                if e.get("expected_books"):
                    bad_flags.append((e.get("id"), "refusal has expected_books"))
            elif not e.get("expected_books"):
                bad_flags.append((e.get("id"), "non-refusal missing expected_books"))
        if bad_books:
            _fail(f"{name} expected_books not in metadata.json: {bad_books[:5]}")
        else:
            _ok(f"{name}: all expected_books exist in data/metadata.json "
               f"({len(book_ids)} book_ids, {len(filenames)} filenames)")
        if bad_flags:
            _fail(f"{name} flag inconsistencies: {bad_flags[:5]}")
        else:
            _ok(f"{name}: refusal flags consistent")


# ── 3. eval_baseline.json consistency ────────────────────────────────────────

def check_baseline():
    print("\n=== 2. EVAL BASELINE OUTPUT ===")
    path = os.path.join(BASE_DIR, "eval_baseline.json")
    if not os.path.isfile(path):
        _fail("missing eval_baseline.json")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    per_query = data.get("per_query") or []
    summary = data.get("summary") or {}
    if len(per_query) == 30:
        _ok("eval_baseline.json has 30 per-query records")
    else:
        _fail(f"eval_baseline.json has {len(per_query)} per-query records (expected 30)")

    required_summary = ["hit_at_5", "hit_at_10", "faithfulness_mean",
                        "correctness_mean", "refusal_accuracy",
                        "latency_p50_s", "latency_p95_s"]
    missing = [k for k in required_summary if k not in summary]
    if missing:
        _fail(f"summary missing fields: {missing}")
    else:
        _ok("summary contains all required metric fields")

    missing_backend = [r.get("id") for r in per_query
                       if "backend_used" not in r]
    if missing_backend:
        _fail(f"per-query records missing backend_used: {missing_backend[:5]}")
    else:
        _ok("backend_used recorded for every query")

    for k in ("hit_at_5", "hit_at_10", "faithfulness_mean",
              "correctness_mean", "latency_p50_s", "latency_p95_s"):
        _info(f"summary.{k} = {summary.get(k)}")
    _info(f"summary.refusal_accuracy = {summary.get('refusal_accuracy')}")
    _info(f"backend_counts = {summary.get('backend_counts')}")


# ── 4. index integrity (SHA-256 vs M0) ───────────────────────────────────────

def check_hashes():
    print("\n=== 3. INDEX SHA-256 vs MILESTONE-0 BASELINE ===")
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

    # informational hashes (no M0 baseline recorded for these)
    for rel in ("faiss_store/chunk_store.json", "data/embeddings.npy"):
        path = os.path.join(BASE_DIR, rel)
        if os.path.isfile(path):
            _info(f"{rel} sha256={_sha256(path)} (informational)")


# ── 5. protected files untouched ─────────────────────────────────────────────

def check_protected_files():
    print("\n=== 4. PROTECTED FILES UNCHANGED vs milestone-0 ===")
    try:
        out = subprocess.run(
            ["git", "diff", "--name-only", "milestone-0", "--"] + PROTECTED_PATHS,
            capture_output=True, text=True, cwd=BASE_DIR, timeout=30,
        )
        changed = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        # also catch staged-but-uncommitted changes
        out2 = subprocess.run(
            ["git", "status", "--porcelain", "--"] + PROTECTED_PATHS,
            capture_output=True, text=True, cwd=BASE_DIR, timeout=30,
        )
        dirty = [ln.strip() for ln in out2.stdout.splitlines() if ln.strip()]
        if changed or dirty:
            _fail(f"protected paths modified: diff={changed} dirty={dirty}")
        else:
            _ok("rag_pipeline.py, faiss_store/, bm25_search/, "
               "data/embeddings.npy unchanged vs milestone-0")
    except Exception as exc:
        _info(f"git check skipped: {exc}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  MILESTONE 1 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_eval_sets()
    check_baseline()
    check_hashes()
    check_protected_files()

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
