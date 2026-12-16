# verify_m6.py
"""Milestone 6 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. Static judge checks on eval.py:
       - zero "[:1200]" clipping anywhere in eval.py
       - DEFAULT_JUDGE is a stronger non-lite flash model
         (gemini-3.5-flash or gemini-3.8-flash), never flash-lite
       - deterministic helpers exist (check_citations,
         check_required_keywords, wilson_ci) and judge_answer accepts
         pipeline_refused
       - summary emits *_ci95 keys for the proportion metrics
  3. Unit tests pass: tests.test_eval_v2 (M6) plus the full tests suite.
  4. scripts/make_eval_comparison.py runs and emits the Wilson CI section.
  5. git status contains ONLY the expected Milestone-6 files (clean tree);
     the two pre-existing untracked docs are tolerated and reported.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import os
import subprocess
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

FAILURES = []

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

ALLOWED_JUDGES = {"gemini-3.5-flash", "gemini-3.8-flash"}

# Files allowed to appear in `git status --porcelain` for this milestone.
EXPECTED_PATHS = {
    "eval.py",
    "eval_comparison.md",
    "scripts/make_eval_comparison.py",
    "scripts/verify_m6.py",
    "tests/test_eval_v2.py",
    "GATE_REPORT.md",
}
# Pre-existing untracked files that predate Milestone 6; tolerated but
# reported so the tree state is fully visible.
PREEXISTING_UNTRACKED = {
    "delegation_v2.md",
    "EVAL_REPORT_FOR_CLAUDE.md",
}

CI_METRICS = [
    "hit_at_5", "hit_at_10", "hit_at_5_all", "hit_at_10_all",
    "page_hit_at_5", "page_hit_at_10", "page_hit_at_5_all",
    "page_hit_at_10_all", "correctness_mean", "faithfulness_mean",
    "refusal_accuracy",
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


def _run(cmd, timeout=900, echo=True):
    """Run a command, echo combined output, return (rc, output)."""
    _info("$ " + " ".join(cmd))
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             cwd=BASE_DIR, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        _fail(f"subprocess failed: {exc}")
        return 1, str(exc)
    text = (out.stdout or "") + ("\n" + out.stderr if out.stderr else "")
    if echo:
        for line in _ascii(text).splitlines():
            print("    " + line)
    return out.returncode, text


# ── 1. Index hashes vs M0 ────────────────────────────────────────────────────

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


# ── 2. Static judge checks on eval.py ────────────────────────────────────────

def check_eval_source():
    print("\n=== 2. eval.py JUDGE STATIC CHECKS ===")
    path = os.path.join(BASE_DIR, "eval.py")
    src = open(path, encoding="utf-8").read()

    if "[:1200]" in src:
        _fail("eval.py still contains a [:1200] clip")
    else:
        _ok("zero [:1200] clipping in eval.py")

    import eval as eval_mod
    judge = getattr(eval_mod, "DEFAULT_JUDGE", "")
    if judge in ALLOWED_JUDGES:
        _ok(f"DEFAULT_JUDGE={judge} (stronger non-lite flash model)")
    else:
        _fail(f"DEFAULT_JUDGE={judge!r} not in {sorted(ALLOWED_JUDGES)}")
    if "lite" in judge:
        _fail(f"DEFAULT_JUDGE {judge!r} must not be a flash-lite model")

    for fn in ("check_citations", "check_required_keywords",
               "parse_citations", "wilson_ci", "get_page_store"):
        if hasattr(eval_mod, fn):
            _ok(f"eval.{fn} present")
        else:
            _fail(f"eval.{fn} missing")

    import inspect
    sig = inspect.signature(eval_mod.judge_answer)
    if "pipeline_refused" in sig.parameters:
        _ok("judge_answer accepts pipeline_refused")
    else:
        _fail("judge_answer missing pipeline_refused parameter")

    # summary must emit *_ci95 keys for every proportion metric
    missing_ci = [m for m in CI_METRICS
                  if f'"{m}_ci95"' not in src]
    if missing_ci:
        _fail(f"summary missing ci95 keys: {missing_ci}")
    else:
        _ok(f"summary emits *_ci95 keys for {len(CI_METRICS)} "
           "proportion metrics")


# ── 3. Unit tests ────────────────────────────────────────────────────────────

def check_unit_tests():
    print("\n=== 3a. UNIT TESTS: tests.test_eval_v2 ===")
    rc, _ = _run([sys.executable, "-m", "unittest",
                  "tests.test_eval_v2", "-v"], timeout=300)
    if rc != 0:
        _fail(f"tests.test_eval_v2 exited {rc}")
    else:
        _ok("tests.test_eval_v2 passed")

    print("\n=== 3b. UNIT TESTS: full suite (unittest discover) ===")
    rc, text = _run([sys.executable, "-m", "unittest", "discover", "tests"],
                    timeout=900, echo=False)
    # echo=False kept output short; re-print only the tail for the report.
    for line in _ascii(text).splitlines()[-15:]:
        print("    " + line)
    if rc != 0:
        _fail(f"unittest discover exited {rc}")
    else:
        _ok("full unit test suite passed")


# ── 4. make_eval_comparison.py Wilson CI section ─────────────────────────────

def check_comparison_script():
    print("\n=== 4. scripts/make_eval_comparison.py ===")
    path = os.path.join(BASE_DIR, "eval_comparison.md")
    rc, _ = _run([sys.executable, "scripts/make_eval_comparison.py"],
                 timeout=120)
    if rc != 0:
        _fail("make_eval_comparison.py failed")
        return
    text = open(path, encoding="utf-8").read()
    if "Wilson 95% CI" not in text:
        _fail("eval_comparison.md missing Wilson 95% CI section")
    else:
        _ok("eval_comparison.md contains Wilson 95% CI section")


# ── 5. git status clean (expected M6 files only) ─────────────────────────────

def check_git_status():
    print("\n=== 5. GIT STATUS (expected M6 files only) ===")
    try:
        out = subprocess.run(["git", "status", "--porcelain"],
                             capture_output=True, text=True,
                             cwd=BASE_DIR, timeout=60)
    except Exception as exc:  # noqa: BLE001
        _fail(f"git status failed: {exc}")
        return
    paths = []
    for line in out.stdout.splitlines():
        p = line[3:].strip().strip('"')
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        paths.append(p.replace("\\", "/"))
    unexpected = [p for p in paths
                  if p not in EXPECTED_PATHS
                  and p not in PREEXISTING_UNTRACKED]
    pre = [p for p in paths if p in PREEXISTING_UNTRACKED]
    if unexpected:
        _fail(f"unexpected files in git status: {unexpected}")
    else:
        _ok(f"git status clean: {len(paths)} path(s), all expected M6 "
           "deliverables or pre-existing untracked docs")
        for p in sorted(paths):
            tag = " (pre-existing untracked)" if p in pre else ""
            print(f"    - {p}{tag}")


def main():
    print("=" * 62)
    print("  MILESTONE 6 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_eval_source()
    check_unit_tests()
    check_comparison_script()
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
