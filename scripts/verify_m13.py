# verify_m13.py
"""Milestone 13 verification gate - final 3-way sealed benchmark.

Checks:
  1. eval_v3_baseline.json / eval_v3_reranked.json /
     eval_v3_agentic.json all exist and each evaluated exactly 150
     queries on eval_test_v3.json.
  2. ZERO LM Studio fallback contamination in all 3 runs (every
     backend_used == "gemini"; agent backends all gemini).
  3. Judge model: >= 90% of judge calls across all runs used the
     requested judge gemini-3.1-flash-lite (strong-judge gate).
  4. eval_comparison_v3.md exists and is non-trivial.
  5. SHA-256 of faiss_store/index.faiss and
     bm25_search/bm25_index.json UNCHANGED vs the Milestone-0 baseline.
  6. git status contains only expected Milestone-13 files, *.log files
     (kept untracked) and the pre-existing untracked coordinator docs.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

FAILURES = []

RUN_FILES = {
    "baseline": "eval_v3_baseline.json",
    "reranked": "eval_v3_reranked.json",
    "agentic": "eval_v3_agentic.json",
}
COMPARISON_MD = "eval_comparison_v3.md"
EVAL_SET = "eval_test_v3.json"
REQUESTED_JUDGE = "gemini-3.1-flash-lite"

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

EXPECTED_PATHS = {
    "eval.py",
    "README.md",
    "GATE_REPORT.md",
    "eval_v3_baseline.json",
    "eval_v3_reranked.json",
    "eval_v3_agentic.json",
    "eval_comparison_v3.md",
    "scripts/run_eval_v3.py",
    "scripts/make_eval_comparison_v3.py",
    "scripts/verify_m13.py",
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


# ── 1/2/3. run outputs: 150 queries, 0 fallback, judge model ────────────────

def check_runs():
    print("\n=== 1-3. EVAL RUN OUTPUTS (150 queries, 0 fallback, judge) ===")
    eval_ids = {e.get("id") for e in
                json.load(open(EVAL_SET, encoding="utf-8"))}
    judge_models = Counter()
    n_judge = 0
    ok = True
    for tag, fn in RUN_FILES.items():
        path = os.path.join(BASE_DIR, fn)
        if not os.path.isfile(path):
            _fail(f"{tag}: missing {fn}")
            ok = False
            continue
        data = json.load(open(path, encoding="utf-8"))
        per = data.get("per_query", [])
        if len(per) != 150 or data.get("summary", {}).get("n_queries") != 150:
            _fail(f"{tag}: expected 150 per_query rows, got {len(per)}")
            ok = False
        else:
            _ok(f"{tag}: 150 per_query rows")
        ids = {r.get("id") for r in per}
        if ids != eval_ids:
            _fail(f"{tag}: query ids do not match eval_test_v3.json "
                  f"(missing={sorted(eval_ids - ids)[:5]} "
                  f"extra={sorted(ids - eval_ids)[:5]})")
            ok = False
        else:
            _ok(f"{tag}: all 150 eval_test_v3 ids evaluated")

        # fallback contamination: rag backend_used + agent backends list
        contaminated = []
        for r in per:
            bu = r.get("backend_used")
            backs = r.get("backends") or ([bu] if bu else [])
            bad = [b for b in backs if b and b != "gemini"]
            if bad or r.get("fallback_contaminated"):
                contaminated.append((r.get("id"), bu, backs))
        if contaminated:
            _fail(f"{tag}: {len(contaminated)} LM Studio fallback "
                  f"query(ies): {contaminated[:5]}")
            ok = False
        else:
            _ok(f"{tag}: 0 LM Studio fallback contamination "
               f"(all backends gemini)")

        for r in per:
            jm = (r.get("judge") or {}).get("judge_model")
            if jm:
                judge_models[jm] += 1
                n_judge += 1

    if n_judge:
        req = judge_models.get(REQUESTED_JUDGE, 0)
        frac = req / n_judge
        _info(f"judge model distribution over {n_judge} calls: "
              f"{dict(judge_models)}")
        if frac >= 0.9:
            _ok(f"requested judge {REQUESTED_JUDGE} used on "
               f"{req}/{n_judge} ({frac * 100:.1f}%) judge calls")
        else:
            _fail(f"requested judge {REQUESTED_JUDGE} used on only "
                  f"{req}/{n_judge} ({frac * 100:.1f}%) judge calls")
            ok = False
    return ok


# ── 4. comparison report ────────────────────────────────────────────────────

def check_comparison():
    print("\n=== 4. eval_comparison_v3.md PRESENT ===")
    path = os.path.join(BASE_DIR, COMPARISON_MD)
    if not os.path.isfile(path):
        _fail(f"missing {COMPARISON_MD}")
        return False
    text = open(path, encoding="utf-8").read()
    need = ["McNemar", "Wilson", "refusal_far", "refusal_near",
            "baseline", "reranked", "v3_agentic", "TTFT"]
    missing = [s for s in need if s not in text]
    if missing:
        _fail(f"{COMPARISON_MD} missing sections/terms: {missing}")
        return False
    _ok(f"{COMPARISON_MD} present ({len(text)} chars) with all "
       "required sections")
    return True


# ── 5. index hashes vs M0 ───────────────────────────────────────────────────

def check_hashes():
    print("\n=== 5. INDEX SHA-256 vs MILESTONE-0 BASELINE ===")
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
    return ok


# ── 6. git status ───────────────────────────────────────────────────────────

def check_git_status():
    print("\n=== 6. GIT STATUS (expected M13 files + untracked logs/docs) ===")
    out = subprocess.run(["git", "status", "--porcelain"],
                         capture_output=True, text=True,
                         cwd=BASE_DIR, timeout=60)
    paths = []
    for line in out.stdout.splitlines():
        p = line[3:].strip().strip('"')
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        paths.append(p.replace("\\", "/"))

    def allowed(p):
        if p in EXPECTED_PATHS or p in PREEXISTING_UNTRACKED:
            return True
        # *.log files stay untracked per the M13 brief
        if p.endswith(".log"):
            return True
        return False

    unexpected = [p for p in paths if not allowed(p)]
    if unexpected:
        _fail(f"unexpected files in git status: {unexpected}")
    else:
        _ok(f"git status clean: {len(paths)} path(s), all expected M13 "
           "deliverables, untracked *.log, or pre-existing docs")
        for p in sorted(paths):
            tag = ""
            if p in PREEXISTING_UNTRACKED:
                tag = " (pre-existing untracked)"
            elif p.endswith(".log"):
                tag = " (untracked log)"
            print(f"    - {p}{tag}")
    still = [p for p in paths if p in PREEXISTING_UNTRACKED]
    if len(still) == len(PREEXISTING_UNTRACKED):
        _ok("all 5 coordinator docs remain untracked")
    else:
        _info(f"untracked coordinator docs present: {still}")


def main():
    print("=" * 62)
    print("  MILESTONE 13 VERIFICATION GATE - sealed v3 benchmark")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_runs()
    check_comparison()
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
