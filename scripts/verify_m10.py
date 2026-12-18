# verify_m10.py
"""Milestone 10 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline; data/embeddings.npy hash is
     reported (informational, no M0 baseline recorded).
  2. eval_test_v2.json integrity: 47 entries, unique ids, zero overlap with
     eval_tune_v2.json, all expected_books resolve in data/metadata.json.
  3. eval_dev_audit.md exists and documents all nine audited 0/0/0 ids.
  4. eval.py M10 rules present: disclosure detection, faithfulness=0 for
     non-disclosing expect_refusal answers, judge != generator and
     temperature=0.0 preserved.
  5. Unit + negative-control tests pass:
     python -m unittest tests.test_eval_v2 tests.test_judge_neg_controls
     (the live judge controls require Gemini keys; >=4/5 fabricated claims
     must score faithfulness == 0).
  6. scripts/make_eval_comparison_v2.py runs and eval_comparison_v2.md
     contains the McNemar exact-test section.
  7. git status contains ONLY the expected Milestone-10 files; the sealed
     eval_test_v3.json and pre-existing untracked docs stay untouched.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True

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

AUDITED_IDS = ["v2-01", "v2-03", "v2-04", "v2-05", "v2-10",
               "v2-13", "v2-32", "v2-33", "v2-38"]

# Files this milestone is allowed to add or modify.
EXPECTED_PATHS = {
    "eval.py",
    "eval_test_v2.json",
    "eval_dev_audit.md",
    "tests/test_judge_neg_controls.py",
    "scripts/make_eval_comparison_v2.py",
    "scripts/verify_m10.py",
    "eval_comparison_v2.md",
    "GATE_REPORT.md",
}
# Pre-existing untracked files that must remain untouched/uncommitted.
PREEXISTING_UNTRACKED = {
    "delegation_v2.md",
    "delegation_v3.md",
    "EVAL_REPORT_FOR_CLAUDE.md",
    "M9_RESULTS_FOR_CLAUDE.md",
    "QUERY_GEN_SPEC_FOR_CLAUDE.md",
    "eval_test_v3.json",
    "_pagesearch.py",
    "nul",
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


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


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
    emb = os.path.join(BASE_DIR, "data", "embeddings.npy")
    if os.path.isfile(emb):
        _info(f"data/embeddings.npy sha256={_sha256(emb)} (informational)")


# ── 2. eval_test_v2.json integrity ───────────────────────────────────────────

def check_eval_set():
    print("\n=== 2. eval_test_v2.json INTEGRITY ===")
    v2_path = os.path.join(BASE_DIR, "eval_test_v2.json")
    tune_path = os.path.join(BASE_DIR, "eval_tune_v2.json")
    meta_path = os.path.join(BASE_DIR, "data", "metadata.json")
    if not all(os.path.isfile(p) for p in (v2_path, tune_path, meta_path)):
        _fail("eval files or metadata.json missing")
        return
    entries = json.load(open(v2_path, encoding="utf-8"))
    tune = json.load(open(tune_path, encoding="utf-8"))
    meta = json.load(open(meta_path, encoding="utf-8"))
    book_ids = {b["book_id"] for b in meta}

    ids = [e.get("id") for e in entries]
    if len(entries) == 47 and len(set(ids)) == 47:
        _ok("47 entries, 47 unique ids")
    else:
        _fail(f"entry count {len(entries)} or duplicate ids")

    tq = {_norm(e.get("question")) for e in tune}
    overlap = [e["id"] for e in entries
               if _norm(e.get("question")) in tq]
    if overlap:
        _fail(f"question overlap with eval_tune_v2.json: {overlap}")
    else:
        _ok("zero question overlap with eval_tune_v2.json")

    bad = [(e["id"], b) for e in entries
           for b in (e.get("expected_books") or []) if b not in book_ids]
    if bad:
        _fail(f"expected_books not in metadata: {bad}")
    else:
        _ok("all expected_books resolve in data/metadata.json")

    n_refuse = sum(1 for e in entries if e.get("expect_refusal"))
    if n_refuse == 6:
        _ok("6 refusal entries preserved")
    else:
        _fail(f"refusal count {n_refuse} != 6")


# ── 3. eval_dev_audit.md ─────────────────────────────────────────────────────

def check_audit_doc():
    print("\n=== 3. eval_dev_audit.md ===")
    path = os.path.join(BASE_DIR, "eval_dev_audit.md")
    if not os.path.isfile(path):
        _fail("eval_dev_audit.md missing")
        return
    text = open(path, encoding="utf-8").read()
    missing = [i for i in AUDITED_IDS if i not in text]
    if missing:
        _fail(f"audit doc missing ids: {missing}")
    else:
        _ok(f"eval_dev_audit.md documents all {len(AUDITED_IDS)} "
           "audited 0/0/0 queries")


# ── 4. eval.py M10 rules present ─────────────────────────────────────────────

def check_eval_py_rules():
    print("\n=== 4. eval.py M10 RULES ===")
    src = open(os.path.join(BASE_DIR, "eval.py"), encoding="utf-8").read()
    checks = [
        ("detects_not_in_books_disclosure", "disclosure detector"),
        ("disclosed_not_in_books", "disclosure flag in verdict"),
        ("faithfulness = 0.0", "non-disclosing faithfulness=0 rule"),
    ]
    for needle, label in checks:
        if needle in src:
            _ok(f"eval.py contains {label} ({needle!r})")
        else:
            _fail(f"eval.py missing {label} ({needle!r})")
    if "temperature=0.0" in src:
        _ok("judge call keeps temperature=0.0")
    else:
        _fail("judge temperature=0.0 not found")
    if "DEFAULT_JUDGE" in src and "DEFAULT_GENERATOR" in src:
        import eval as ev
        if ev.DEFAULT_JUDGE != ev.DEFAULT_GENERATOR:
            _ok(f"judge ({ev.DEFAULT_JUDGE}) != generator "
               f"({ev.DEFAULT_GENERATOR})")
        else:
            _fail("judge model equals generator model!")


# ── 5. unit + negative-control tests ─────────────────────────────────────────

def check_tests():
    print("\n=== 5. UNIT + NEGATIVE-CONTROL TESTS ===")
    rc, text = _run(
        [sys.executable, "-m", "unittest",
         "tests.test_eval_v2", "tests.test_judge_neg_controls", "-v"],
        timeout=900)
    neg_ok = re.search(r"test_negative_controls_flagged.*?\.\.\. ok",
                       text, re.S) is not None
    if rc == 0 and "OK" in text:
        if neg_ok:
            _ok("unittest suite OK; live negative-control test ran and "
               "passed (>=4/5 fabricated claims flagged)")
        elif "test_negative_controls_flagged" in text:
            _fail("negative-control test did not report '... ok' "
                  "(skipped or failed?)")
        else:
            _fail("test_negative_controls_flagged did not run "
                  "(keys missing? judge skipped?)")
    else:
        _fail("unittest run failed (see output above)")


# ── 6. comparison report + McNemar ───────────────────────────────────────────

def check_comparison():
    print("\n=== 6. COMPARISON REPORT + MCNEMAR ===")
    rc, text = _run([sys.executable, "scripts/make_eval_comparison_v2.py"],
                    timeout=120)
    if rc != 0:
        _fail("make_eval_comparison_v2.py failed")
        return
    path = os.path.join(BASE_DIR, "eval_comparison_v2.md")
    if not os.path.isfile(path):
        _fail("eval_comparison_v2.md missing")
        return
    body = open(path, encoding="utf-8").read()
    if "McNemar" in body and "mcnemar_exact" in \
            open(os.path.join(BASE_DIR, "scripts",
                              "make_eval_comparison_v2.py"),
                 encoding="utf-8").read():
        _ok("eval_comparison_v2.md contains McNemar exact-test section")
    else:
        _fail("McNemar section missing from comparison report/script")


# ── 7. git status ────────────────────────────────────────────────────────────

def check_git_status():
    print("\n=== 7. GIT STATUS (expected M10 files only) ===")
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
    if unexpected:
        _fail(f"unexpected files in git status: {unexpected}")
    else:
        _ok(f"git status clean: {len(paths)} path(s), all expected M10 "
           "deliverables or pre-existing untracked files")
        for p in sorted(paths):
            tag = " (pre-existing untracked)" \
                if p in PREEXISTING_UNTRACKED else ""
            print(f"    - {p}{tag}")
    # eval_test_v3.json must remain untracked (M12 deliverable)
    rc, st = _run(["git", "status", "--porcelain", "eval_test_v3.json"],
                  echo=False)
    if "??" in st:
        _ok("eval_test_v3.json still untracked (untouched for M12)")
    elif st.strip() == "":
        _info("eval_test_v3.json not present in git status")
    else:
        _fail(f"eval_test_v3.json git state unexpected: {st.strip()}")


def main():
    print("=" * 62)
    print("  MILESTONE 10 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_eval_set()
    check_audit_doc()
    check_eval_py_rules()
    check_tests()
    check_comparison()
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
