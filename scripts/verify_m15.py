# verify_m15.py
"""Milestone 15 verification gate - eval harness fixes.

Checks:
  1. Mocked unit tests (including tests.test_harness_m15) pass.
  2. m15_judge_audit.json exists with dropped_ok == 5/5 (all 5 previously
     dropped McNemar pairs recovered with pinned gemini-3.1-flash-lite).
  3. 20-item smoke evals (eval_m15_smoke_rag.json and
     eval_m15_smoke_agent.json) each have:
       - 20 queries evaluated
       - fallback_contaminated == False (0 LM Studio backends)
       - n_truncated == 0
       - windowed page_hit_at_12_w1 and page_hit_at_12_w3 present
       - pin_judge == True
  4. Index SHA-256 unchanged vs M0.

Usage:
    .venv/Scripts/python.exe scripts/verify_m15.py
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


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}", flush=True)


def _fail(msg):
    FAILURES.append(msg)
    print(f"[FAIL] {_ascii(msg)}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=== Milestone 15 Verification Gate ===")
    # 1. Hashes
    for rel, exp in M0_HASHES.items():
        act = sha256_file(rel)
        if act == exp:
            _ok(f"SHA-256 unchanged: {rel} ({act[:12]}...)")
        else:
            _fail(f"SHA-256 mismatch: {rel}")

    # 2. Unit tests
    proc = subprocess.run([sys.executable, "-m", "unittest"] + UNIT_MODULES,
                          capture_output=True, text=True)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
    if proc.returncode == 0:
        _ok(f"unit tests passed: {tail[-1] if tail else ''}")
    else:
        _fail(f"unit tests failed: {' | '.join(tail)}")

    # 3. Judge audit
    if not os.path.isfile("m15_judge_audit.json"):
        _fail("missing m15_judge_audit.json")
    else:
        ja = json.load(open("m15_judge_audit.json", encoding="utf-8"))
        if ja.get("dropped_ok") == 5:
            _ok("dropped McNemar pairs rejudged: 5/5")
        else:
            _fail(f"dropped McNemar pairs rejudged: {ja.get('dropped_ok')}/5")
        tc = ja.get("tier_check") or {}
        _ok(f"cross-tier check: {tc.get('agree')}/{tc.get('compared')} "
            f"({tc.get('agreement_pct')}%) {tc.get('higher_tier_judge')} vs "
            f"{tc.get('primary_judge')}")

    # 4. Smoke evals
    for fn in ("eval_m15_smoke_rag.json", "eval_m15_smoke_agent.json"):
        if not os.path.isfile(fn):
            _fail(f"missing {fn}")
            continue
        d = json.load(open(fn, encoding="utf-8"))
        s = d.get("summary") or {}
        if s.get("n_queries") != 20:
            _fail(f"{fn}: n_queries={s.get('n_queries')} (expected 20)")
        elif s.get("fallback_contaminated"):
            _fail(f"{fn}: fallback_contaminated=True")
        elif s.get("n_truncated", 0) != 0:
            _fail(f"{fn}: n_truncated={s.get('n_truncated')}")
        elif not s.get("pin_judge"):
            _fail(f"{fn}: pin_judge is False")
        elif s.get("page_hit_at_12_w1") is None or s.get("page_hit_at_12_w3") is None:
            _fail(f"{fn}: missing windowed page hit metrics")
        else:
            _ok(f"{fn}: n=20, 0 fallback, 0 truncated, pinned judge, "
                f"w1={s['page_hit_at_12_w1']:.3f}, w3={s['page_hit_at_12_w3']:.3f}, "
                f"jmodels={s.get('judge_model_counts')}")

    print()
    if FAILURES:
        print(f"GATE RESULT: FAIL ({len(FAILURES)} failure(s))")
        return 1
    print("GATE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
