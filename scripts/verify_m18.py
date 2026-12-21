# verify_m18.py
"""Milestone 18 verification gate - clean 4-way benchmark on eval_test_v3.1.json.

Checks:
  1. All 4 run files exist, each has 150 queries on eval_test_v3.1.json.
  2. ZERO LM Studio fallback contamination in all 4 runs.
  3. ZERO truncated answers (n_truncated == 0) in all 4 runs.
  4. Pinned judge gemini-3.1-flash-lite used (>=95% of judge calls).
  5. eval_comparison_v3_1.md exists and is non-trivial.
  6. eval_test_v3.json SHA-256 unchanged vs frozen baseline.
  7. Index SHA-256 unchanged vs M0.
"""

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
    "data/embeddings.npy":
        "b855082c1face9fcbcc05284b43395eca37e8783cba9bb09693f3e06ee31abd5",
}
FROZEN_V3_HASH = "21619b86fd0f7728797af1f283d0eccf85b51c0494534f5fc2e29dae5edce66a"

RUNS = [
    "eval_v3_1_baseline.json",
    "eval_v3_1_reranked.json",
    "eval_v3_1_reranked_cleanup.json",
    "eval_v3_1_agentic.json",
]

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
    print("=== Milestone 18 Verification Gate ===")
    for rel, exp in M0_HASHES.items():
        act = sha256_file(rel)
        if act == exp:
            _ok(f"SHA-256 unchanged: {rel} ({act[:12]}...)")
        else:
            _fail(f"SHA-256 mismatch: {rel}")

    v3h = sha256_file("eval_test_v3.json")
    if v3h == FROZEN_V3_HASH:
        _ok("eval_test_v3.json frozen SHA-256 unchanged")
    else:
        _fail(f"eval_test_v3.json modified! {v3h}")

    for fn in RUNS:
        if not os.path.isfile(fn):
            _fail(f"missing {fn}")
            continue
        d = json.load(open(fn, encoding="utf-8"))
        s = d.get("summary") or {}
        jm = s.get("judge_model_counts") or {}
        pinned_n = jm.get("gemini-3.1-flash-lite", 0)
        tot_j = sum(jm.values()) or 1
        if d.get("eval_file") != "eval_test_v3.1.json":
            _fail(f"{fn}: wrong eval_file {d.get('eval_file')}")
        elif s.get("n_queries") != 150:
            _fail(f"{fn}: n_queries={s.get('n_queries')} (expected 150)")
        elif s.get("fallback_contaminated"):
            _fail(f"{fn}: fallback_contaminated=True")
        elif s.get("n_truncated", 0) != 0:
            _fail(f"{fn}: n_truncated={s.get('n_truncated')}")
        elif pinned_n / tot_j < 0.95:
            _fail(f"{fn}: pinned judge only {pinned_n}/{tot_j}: {jm}")
        else:
            _ok(f"{fn}: n=150, 0 fb, 0 trunc, judge={pinned_n}/{tot_j}, "
                f"corr={s.get('correctness_mean'):.3f}, "
                f"w1={s.get('page_hit_at_12_w1'):.3f}, "
                f"w3={s.get('page_hit_at_12_w3'):.3f}")

    if os.path.isfile("eval_comparison_v3_1.md") and os.path.getsize("eval_comparison_v3_1.md") > 300:
        _ok("eval_comparison_v3_1.md present and non-trivial")
    else:
        _fail("eval_comparison_v3_1.md missing or too short")

    print()
    if FAILURES:
        print(f"GATE RESULT: FAIL ({len(FAILURES)} failure(s))")
        return 1
    print("GATE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
