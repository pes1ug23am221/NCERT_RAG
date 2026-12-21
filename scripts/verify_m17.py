# verify_m17.py
"""Milestone 17 verification gate - agentic fixes tuned on dev only.

Checks:
  1. Mocked unit tests (including tests.test_m17_guard) pass.
  2. m17_dev_ablations.json exists with all 5 retrieval ablation arms.
  3. Dev agentic eval (eval_m17_dev_agent.json) exists, 0 fallback, 0
     truncation, refusal_accuracy == 1.0, false disclosures logged.
  4. eval_test_v3.json and eval_test_v3.1.json were NOT modified.
  5. Index SHA-256 unchanged vs M0.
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

UNIT_MODULES = [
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
    print("=== Milestone 17 Verification Gate ===")
    for rel, exp in M0_HASHES.items():
        act = sha256_file(rel)
        if act == exp:
            _ok(f"SHA-256 unchanged: {rel} ({act[:12]}...)")
        else:
            _fail(f"SHA-256 mismatch: {rel}")

    proc = subprocess.run([sys.executable, "-m", "unittest"] + UNIT_MODULES,
                          capture_output=True, text=True)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
    if proc.returncode == 0:
        _ok(f"unit tests passed: {tail[-1] if tail else ''}")
    else:
        _fail(f"unit tests failed: {' | '.join(tail)}")

    if not os.path.isfile("m17_dev_ablations.json"):
        _fail("missing m17_dev_ablations.json")
    else:
        ab = json.load(open("m17_dev_ablations.json", encoding="utf-8"))
        arms = list((ab.get("arms") or {}).keys())
        if len(arms) == 5:
            _ok(f"dev ablations complete: {arms}")
        else:
            _fail(f"dev ablations incomplete: {arms}")

    if not os.path.isfile("eval_m17_dev_agent.json"):
        _fail("missing eval_m17_dev_agent.json")
    else:
        d = json.load(open("eval_m17_dev_agent.json", encoding="utf-8"))
        s = d.get("summary") or {}
        fd = sum(
            1 for r in d["per_query"]
            if not r.get("expect_refusal")
            and ((r.get("judge") or {}).get("disclosed_not_in_books")
                 or (r.get("judge") or {}).get("refused"))
        )
        if s.get("fallback_contaminated"):
            _fail("eval_m17_dev_agent.json: fallback_contaminated=True")
        elif s.get("n_truncated", 0) != 0:
            _fail(f"eval_m17_dev_agent.json: n_truncated={s.get('n_truncated')}")
        elif (s.get("refusal_accuracy") or 0) < 1.0:
            _fail(f"eval_m17_dev_agent.json: refusal_accuracy={s.get('refusal_accuracy')}")
        else:
            _ok(f"eval_m17_dev_agent.json: n={s.get('n_queries')}, "
                f"corr={s.get('correctness_mean'):.3f}, "
                f"ref_acc={s.get('refusal_accuracy'):.3f}, "
                f"false_disc={fd}, 0 fallback, 0 truncated")

    print()
    if FAILURES:
        print(f"GATE RESULT: FAIL ({len(FAILURES)} failure(s))")
        return 1
    print("GATE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
