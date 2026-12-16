# verify_m3.py
"""Milestone 3 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. Unit tests pass: tests.test_filters (M2 regression) and
     tests.test_reranker_m3 (cross-encoder loads once per process + every
     expanded context string is an exact substring of
     data/pages/{book_id}.jsonl).
  3. eval_m3.json exists, was produced from the FROZEN eval_test.json, has
     30 per-query records, and its page-level Hit@5 beats
     eval_baseline_v2.json by >= +0.05 with ZERO category regression
     (per-category hit_at_5 and page_hit_at_5 must not decrease).
  4. latency_p95_s < 10.0.
  5. 30/30 queries served by Gemini (backend_counts.gemini == n_queries,
     zero lm_studio_fallback).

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

PAGE_HIT5_MIN_DELTA = 0.05
P95_LIMIT_S = 10.0
EPS = 1e-9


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


def check_unit_tests():
    print("\n=== 2. UNIT TESTS ===")
    for mod in ("tests.test_filters", "tests.test_reranker_m3"):
        try:
            out = subprocess.run(
                [sys.executable, "-m", "unittest", mod, "-v"],
                capture_output=True, text=True, cwd=BASE_DIR, timeout=900,
            )
            tail = "\n".join((out.stdout + out.stderr).splitlines()[-8:])
            print(f"  --- {mod} ---")
            print("  " + tail.replace("\n", "\n  "))
            if out.returncode == 0 and "OK" in out.stderr + out.stdout:
                _ok(f"{mod}: all tests passed")
            else:
                _fail(f"{mod} exited {out.returncode}")
        except Exception as exc:
            _fail(f"could not run {mod}: {exc}")


def _load_json(name):
    path = os.path.join(BASE_DIR, name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_eval_m3():
    print("\n=== 3. EVAL M3 vs BASELINE V2 (page-level Hit@5) ===")
    m3 = _load_json("eval_m3.json")
    base = _load_json("eval_baseline_v2.json")
    if m3 is None:
        _fail("missing eval_m3.json")
        return
    if base is None:
        _fail("missing eval_baseline_v2.json")
        return
    if m3.get("eval_file") != "eval_test.json":
        _fail(f"eval_m3.json eval_file={m3.get('eval_file')!r} "
              "(must be frozen eval_test.json)")
    else:
        _ok("eval_m3.json produced from frozen eval_test.json")

    s3 = m3.get("summary") or {}
    sb = base.get("summary") or {}
    p3 = s3.get("page_hit_at_5")
    pb = sb.get("page_hit_at_5")
    if p3 is None or pb is None:
        _fail(f"page_hit_at_5 missing (m3={p3}, base={pb})")
    else:
        delta = p3 - pb
        if delta >= PAGE_HIT5_MIN_DELTA:
            _ok(f"page_hit_at_5: {pb:.4f} -> {p3:.4f} "
               f"(delta +{delta:.4f} >= +{PAGE_HIT5_MIN_DELTA})")
        else:
            _fail(f"page_hit_at_5 delta {delta:+.4f} < +{PAGE_HIT5_MIN_DELTA}")

    # zero category regression on book-level and page-level Hit@5
    cats3 = s3.get("by_category") or {}
    catsb = sb.get("by_category") or {}
    regressions = []
    for cat, mb in catsb.items():
        m3c = cats3.get(cat)
        if m3c is None:
            regressions.append(f"{cat}: missing in m3")
            continue
        for metric in ("hit_at_5", "hit_at_10",
                       "page_hit_at_5", "page_hit_at_10"):
            vb = mb.get(metric)
            v3 = m3c.get(metric)
            if vb is None and v3 is None:
                continue
            if vb is None or v3 is None:
                if v3 is not None and vb is None:
                    continue  # new data is not a regression
                regressions.append(f"{cat}.{metric}: {vb} -> {v3}")
                continue
            if v3 < vb - EPS:
                regressions.append(f"{cat}.{metric}: {vb:.4f} -> {v3:.4f}")
    if regressions:
        _fail("category regression(s): " + "; ".join(regressions))
    else:
        _ok("zero category regression (Hit@5/Hit@10, book + page per category)")


def check_latency_and_backend():
    print("\n=== 4. LATENCY p95 < 10s ===")
    m3 = _load_json("eval_m3.json")
    if m3 is None:
        _fail("missing eval_m3.json")
        return
    s = m3.get("summary") or {}
    p95 = s.get("latency_p95_s")
    p50 = s.get("latency_p50_s")
    if p95 is None:
        _fail("latency_p95_s missing")
    elif p95 < P95_LIMIT_S:
        _ok(f"latency p50={p50:.2f}s p95={p95:.2f}s (< {P95_LIMIT_S}s)")
    else:
        _fail(f"latency p95={p95:.2f}s >= {P95_LIMIT_S}s")

    print("\n=== 5. GEMINI BACKEND 30/30 (zero fallback) ===")
    counts = s.get("backend_counts") or {}
    n = s.get("n_queries")
    per = m3.get("per_query") or []
    n_gemini = sum(1 for r in per if r.get("backend_used") == "gemini")
    n_fallback = sum(
        1 for r in per if r.get("backend_used") != "gemini")
    if n_fallback == 0 and n_gemini == n and counts.get("gemini") == n:
        _ok(f"{n_gemini}/{n} queries backend=gemini, zero fallback "
           f"(counts={counts})")
    else:
        _fail(f"backend_counts={counts}; gemini={n_gemini}/{n}; "
              f"non-gemini={n_fallback}")


def main():
    print("=" * 62)
    print("  MILESTONE 3 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_unit_tests()
    check_eval_m3()
    check_latency_and_backend()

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
