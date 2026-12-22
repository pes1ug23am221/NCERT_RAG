# verify_m19.py
"""Milestone 19 verification gate -- apples-to-apples benchmark + accuracy-first agent + clean repo.

Checks:
  1. Index SHA-256 unchanged vs M0 (faiss, bm25, embeddings.npy).
  2. Frozen eval_test_v3.json SHA-256 unchanged.
  3. All 12 mocked unit test modules (incl. tests.test_m19_accuracy_first) pass.
  4. Repo hygiene: .env.example present, clean root directory (<= 16 tracked
     root files), evals/datasets + evals/results + docs/ populated.
  5. M19 benchmark JSONs (eval_m19_normal_parity.json, eval_m19_agentic.json)
     each have 150 queries, 0 LM Studio fallbacks, 0 truncations, pinned
     judge >= 95%, non-vacuous citation_ok_rate reported.
  6. docs/eval_comparison_m19.md and evals/results/m19_human_audit.md exist.
"""

import hashlib
import json
import os
import subprocess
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

UNIT_MODULES = [
    "tests.test_m19_accuracy_first",
    "tests.test_m17_guard",
    "tests.test_harness_m15",
    "tests.test_transport_m14",
    "tests.test_agent_m4a",
    "tests.test_agent_m4b",
    "tests.test_eval_v2",
    "tests.test_fast_path_m7",
    "tests.test_filters",
    "tests.test_gating_m8",
    "tests.test_reranker_m3",
    "tests.test_v3_pipeline_m11",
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
    print("=== Milestone 19 Verification Gate ===")
    for rel, exp in M0_HASHES.items():
        act = sha256_file(rel)
        if act == exp:
            _ok(f"SHA-256 unchanged: {rel} ({act[:12]}...)")
        else:
            _fail(f"SHA-256 mismatch: {rel}")

    v3_path = os.path.join("evals", "datasets", "eval_test_v3.json")
    if os.path.isfile(v3_path) and sha256_file(v3_path) == FROZEN_V3_HASH:
        _ok("evals/datasets/eval_test_v3.json frozen SHA-256 unchanged")
    else:
        _fail("evals/datasets/eval_test_v3.json missing or modified")

    proc = subprocess.run([sys.executable, "-m", "unittest"] + UNIT_MODULES,
                          capture_output=True, text=True)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
    if proc.returncode == 0:
        _ok(f"unit tests passed: {tail[-1] if tail else ''}")
    else:
        _fail(f"unit tests failed: {' | '.join(tail)}")

    if os.path.isfile(".env.example"):
        _ok(".env.example present")
    else:
        _fail(".env.example missing")

    ls_proc = subprocess.run(["git", "ls-files"], capture_output=True, text=True)
    root_files = [f for f in ls_proc.stdout.splitlines() if "/" not in f and f.strip()]
    if len(root_files) <= 16:
        _ok(f"clean repo root: {len(root_files)} tracked top-level files")
    else:
        _fail(f"repo root cluttered: {len(root_files)} files")

    for fn in (
        os.path.join("evals", "results", "eval_m19_normal_parity.json"),
        os.path.join("evals", "results", "eval_m19_agentic.json"),
    ):
        if not os.path.isfile(fn):
            _fail(f"missing {fn}")
            continue
        d = json.load(open(fn, encoding="utf-8"))
        s = d.get("summary") or {}
        jm = s.get("judge_model_counts") or {}
        pinned = jm.get("gemini-3.1-flash-lite", 0)
        tot_j = sum(jm.values()) or 1
        if s.get("n_queries") != 150:
            _fail(f"{fn}: n_queries={s.get('n_queries')}")
        elif s.get("fallback_contaminated"):
            _fail(f"{fn}: fallback_contaminated=True")
        elif s.get("n_truncated", 0) != 0:
            _fail(f"{fn}: n_truncated={s.get('n_truncated')}")
        elif pinned / tot_j < 0.95:
            _fail(f"{fn}: pinned judge {pinned}/{tot_j}")
        else:
            _ok(f"{fn}: n=150, 0 fb, 0 trunc, judge={pinned}/{tot_j}, "
                f"corr={s.get('correctness_mean'):.3f}, "
                f"w1={s.get('page_hit_at_12_w1'):.3f}, "
                f"w3={s.get('page_hit_at_12_w3'):.3f}, "
                f"cit_ok={s.get('citation_ok_rate'):.3f}")

    for docp in (
        os.path.join("docs", "eval_comparison_m19.md"),
        os.path.join("evals", "results", "m19_human_audit.md"),
    ):
        if os.path.isfile(docp) and os.path.getsize(docp) > 300:
            _ok(f"{docp} present")
        else:
            _fail(f"{docp} missing or empty")

    print()
    if FAILURES:
        print(f"GATE RESULT: FAIL ({len(FAILURES)} failure(s))")
        return 1
    print("GATE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
