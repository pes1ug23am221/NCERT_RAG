# verify_m8.py
"""Milestone 8 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. Unit tests pass: tests.test_gating_m8 (M8) plus the full tests suite
     (includes M2-M7 regression coverage; M4b/M7 tests were updated for
     the pooled-gating semantics).
  3. Calibration artifacts: tuning_roc_m8.md exists and records
     ACCEPT_THRESHOLD / REJECT_THRESHOLD; eval_tune_m8_scores.json exists;
     eval_tune_v2.json has 35 entries with ZERO Maths expected_books;
     eval_test.json is byte-identical to milestone-7 (untouched).
  4. Pipeline wiring: AgentPipeline defaults resolve to the calibrated
     config thresholds and the borderline Gemini check is wired.
  5. git status contains ONLY the expected Milestone-8 files (clean tree);
     the two pre-existing untracked docs are tolerated and reported.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True  # never write .pyc into d:/abc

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

# Files allowed to appear in `git status --porcelain` for this milestone.
EXPECTED_PATHS = {
    "agent/pipeline.py",
    "config.py",
    "eval_tune_v2.json",
    "eval_tune_m8_scores.json",
    "tests/test_agent_m4b.py",
    "tests/test_fast_path_m7.py",
    "tests/test_gating_m8.py",
    "scripts/tune_m8.py",
    "scripts/verify_m8.py",
    "tuning_roc_m8.md",
    "GATE_REPORT.md",
}
# Pre-existing untracked files that predate Milestone 8; tolerated but
# reported so the tree state is fully visible.
PREEXISTING_UNTRACKED = {
    "delegation_v2.md",
    "EVAL_REPORT_FOR_CLAUDE.md",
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


# ── 2. Unit tests ────────────────────────────────────────────────────────────

def check_unit_tests():
    print("\n=== 2a. UNIT TESTS: tests.test_gating_m8 ===")
    rc, _ = _run([sys.executable, "-m", "unittest",
                  "tests.test_gating_m8", "-v"], timeout=300)
    if rc != 0:
        _fail(f"tests.test_gating_m8 exited {rc}")
    else:
        _ok("tests.test_gating_m8 passed")

    print("\n=== 2b. UNIT TESTS: full suite (unittest discover) ===")
    rc, text = _run([sys.executable, "-m", "unittest", "discover", "tests"],
                    timeout=900, echo=False)
    for line in _ascii(text).splitlines()[-15:]:
        print("    " + line)
    if rc != 0:
        _fail(f"unittest discover exited {rc}")
    else:
        _ok("full unit test suite passed (incl. M2-M7 regression)")


# ── 3. Calibration artifacts + eval-set integrity ────────────────────────────

def check_calibration_artifacts():
    print("\n=== 3. CALIBRATION ARTIFACTS + EVAL-SET INTEGRITY ===")

    roc_path = os.path.join(BASE_DIR, "tuning_roc_m8.md")
    if not os.path.isfile(roc_path):
        _fail("tuning_roc_m8.md missing")
    else:
        body = open(roc_path, encoding="utf-8").read()
        for token in ("ACCEPT_THRESHOLD", "REJECT_THRESHOLD",
                      "ROC", "eval_tune_v2"):
            if token not in body:
                _fail(f"tuning_roc_m8.md missing '{token}'")
                break
        else:
            _ok("tuning_roc_m8.md present with thresholds + ROC table")

    scores_path = os.path.join(BASE_DIR, "eval_tune_m8_scores.json")
    if not os.path.isfile(scores_path):
        _fail("eval_tune_m8_scores.json missing")
    else:
        rows = json.load(open(scores_path, encoding="utf-8"))
        if len(rows) == 35:
            _ok("eval_tune_m8_scores.json has 35 scored queries")
        else:
            _fail(f"eval_tune_m8_scores.json has {len(rows)} rows != 35")

    tune_path = os.path.join(BASE_DIR, "eval_tune_v2.json")
    if not os.path.isfile(tune_path):
        _fail("eval_tune_v2.json missing")
    else:
        entries = json.load(open(tune_path, encoding="utf-8"))
        n_refuse = sum(1 for e in entries if e.get("expect_refusal"))
        maths = [e["id"] for e in entries
                 if any("mathematics" in b for b in
                        (e.get("expected_books") or []))]
        ids = [e.get("id") for e in entries]
        if len(entries) == 35 and len(set(ids)) == 35:
            _ok(f"eval_tune_v2.json: 35 unique entries "
               f"({n_refuse} expect_refusal)")
        else:
            _fail(f"eval_tune_v2.json: {len(entries)} entries, "
                  f"{len(set(ids))} unique ids")
        if maths:
            _fail(f"eval_tune_v2.json contains Maths books: {maths}")
        else:
            _ok("eval_tune_v2.json: zero Maths expected_books")

    # eval_test.json must be byte-identical to milestone-7.
    rc, old = _run(["git", "show", "milestone-7:eval_test.json"],
                   echo=False)
    cur_path = os.path.join(BASE_DIR, "eval_test.json")
    if rc != 0:
        _fail("could not read milestone-7:eval_test.json")
    elif not os.path.isfile(cur_path):
        _fail("eval_test.json missing")
    else:
        cur = open(cur_path, "rb").read()
        old_b = old.encode("utf-8") if isinstance(old, str) else old
        # git show output went through text mode; compare hashes of the
        # working file vs the blob via a second git call in binary-safe way.
        rc2, blob_hex = _run(
            ["git", "hash-object", "eval_test.json"], echo=False)
        rc3, ref_hex = _run(
            ["git", "rev-parse", "milestone-7:eval_test.json"], echo=False)
        if rc2 == 0 and rc3 == 0 and \
                blob_hex.split()[0] == ref_hex.split()[0]:
            _ok("eval_test.json identical to milestone-7 (untouched)")
        else:
            _fail("eval_test.json differs from milestone-7!")


# ── 4. Pipeline wiring sanity ────────────────────────────────────────────────

def check_pipeline_wiring():
    print("\n=== 4. PIPELINE WIRING SANITY ===")
    try:
        import config  # noqa: E402
        from agent.pipeline import (AgentPipeline, _pooled_evidence,  # noqa: E402
                                    _evidence_band, _SUFFICIENCY_SCHEMA,
                                    _ANSWER_SYSTEM)
    except Exception as exc:  # noqa: BLE001
        _fail(f"pipeline import failed: {exc}")
        return

    p = AgentPipeline(llm=object(), search_fn=lambda *a, **k: [])
    exp_a = float(getattr(config, "AGENT_ACCEPT_THRESHOLD", -1.6397))
    exp_r = float(getattr(config, "AGENT_REJECT_THRESHOLD", -6.3698))
    if abs(p.accept_threshold - exp_a) < 1e-9 and \
            abs(p.reject_threshold - exp_r) < 1e-9:
        _ok(f"default thresholds accept={p.accept_threshold} "
            f"reject={p.reject_threshold} (match config)")
    else:
        _fail(f"threshold mismatch: accept={p.accept_threshold} "
              f"reject={p.reject_threshold} vs config {exp_a}/{exp_r}")

    if "sufficient" in (_SUFFICIENCY_SCHEMA.get("properties") or {}):
        _ok("borderline Gemini sufficiency schema wired")
    else:
        _fail("sufficiency schema missing 'sufficient' property")

    if "every part" in _ANSWER_SYSTEM.lower() and \
            "do not explicitly connect" in _ANSWER_SYSTEM.lower():
        _ok("partial-answer synthesis prompt wired")
    else:
        _fail("answer prompt is not the partial-answer variant")

    ev = _pooled_evidence([[{"rerank_score": 1.0},
                            {"rerank_score": -3.0}],
                           [{"rerank_score": 0.5}]])
    if ev["max"] == 1.0 and ev["n_results"] == 3:
        _ok("_pooled_evidence pools across sub-queries")
    else:
        _fail(f"_pooled_evidence broken: {ev}")
    band_probe = (p.reject_threshold + p.accept_threshold) / 2
    if _evidence_band(band_probe, p.accept_threshold,
                      p.reject_threshold) == "borderline":
        _ok("borderline band maps correctly with calibrated thresholds")
    else:
        _fail("borderline band mis-mapped")


# ── 5. git status clean (expected M8 files only) ─────────────────────────────

def check_git_status():
    print("\n=== 5. GIT STATUS (expected M8 files only) ===")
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
        _ok(f"git status clean: {len(paths)} path(s), all expected M8 "
           "deliverables or pre-existing untracked docs")
        for p in sorted(paths):
            tag = " (pre-existing untracked)" if p in pre else ""
            print(f"    - {p}{tag}")


def main():
    print("=" * 62)
    print("  MILESTONE 8 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_unit_tests()
    check_calibration_artifacts()
    check_pipeline_wiring()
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
