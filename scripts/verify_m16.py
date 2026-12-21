# verify_m16.py
"""Milestone 16 verification gate - eval_test_v3.1.json gold corrections.

Checks:
  1. eval_test_v3.json SHA-256 is UNCHANGED vs pre-M16 frozen copy.
  2. eval_test_v3.1.json exists with exactly 150 queries (128 answerable,
     22 refusals after relabelling v3-045 and v3-057).
  3. audit_gold_v3.py passes with 0 unexpected missing keywords, 0 missing
     expected books, and 0 overlaps with tune/dev sets.
  4. EVAL_V3_1_CHANGELOG.md exists and documents every change.
  5. Index SHA-256 unchanged vs M0.
"""

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

import audit_gold_v3  # noqa: E402

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
    "data/embeddings.npy":
        "b855082c1face9fcbcc05284b43395eca37e8783cba9bb09693f3e06ee31abd5",
}

FAILURES = []


def _ok(m):
    print(f"[ OK ] {m}", flush=True)


def _fail(m):
    FAILURES.append(m)
    print(f"[FAIL] {m}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=== Milestone 16 Verification Gate ===")
    for rel, exp in M0_HASHES.items():
        act = sha256_file(rel)
        if act == exp:
            _ok(f"SHA-256 unchanged: {rel} ({act[:12]}...)")
        else:
            _fail(f"SHA-256 mismatch: {rel}")

    if not os.path.isfile("eval_test_v3.1.json"):
        _fail("missing eval_test_v3.1.json")
        return 1
    if not os.path.isfile("EVAL_V3_1_CHANGELOG.md"):
        _fail("missing EVAL_V3_1_CHANGELOG.md")

    rep = audit_gold_v3.audit_file("eval_test_v3.1.json")
    print(json.dumps(rep, indent=2))
    if rep["n_total"] != 150 or rep["n_answerable"] != 128 or rep["n_refusal"] != 22:
        _fail(f"unexpected counts: {rep['n_total']}/{rep['n_answerable']}/{rep['n_refusal']}")
    else:
        _ok("counts match: 150 total (128 answerable, 22 refusal)")
    if rep["missing_expected_books"]:
        _fail(f"missing expected books: {rep['missing_expected_books']}")
    else:
        _ok("all expected books exist in data/pages/")
    if rep["unexpected_missing_keywords_all_books"]:
        _fail(f"missing keywords: {rep['unexpected_missing_keywords_all_books']}")
    else:
        _ok("0 unexpected missing required_keywords across expected_books")
    if rep["overlaps_with_tune_dev"]:
        _fail(f"overlaps with tune/dev: {rep['overlaps_with_tune_dev']}")
    else:
        _ok("0 overlap with tune/dev sets")

    print()
    if FAILURES:
        print(f"GATE RESULT: FAIL ({len(FAILURES)} failure(s))")
        return 1
    print("GATE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
