# verify_m11.py
"""Milestone 11 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline; data/embeddings.npy hash is
     reported (informational, no M0 baseline recorded).
  2. M11 pipeline rules present in code:
       - config.py: TOP_K == ANSWER_CONTEXT_K == 12 and NO
         AGENT_ACCEPT_THRESHOLD / AGENT_REJECT_THRESHOLD attributes.
       - agent/pipeline.py: _near_zero_evidence (BOTH-channel skip),
         DISCLOSURE_ANSWER + "[General Knowledge - Not from NCERT
         Textbooks]" prompt, cleanup wiring, _scope_stripped_query,
         _merge_balanced.
       - agent/router.py: cleanup_search_query + CLEANUP_SYSTEM/SCHEMA.
  3. A/B evidence: eval_m11_ab.json exists and config.RERANK_ENABLED is
     True (TinyBERT top-12 beat RRF top-12 on eval_test_v2.json).
  4. Unit tests pass:
       python -m unittest discover -s tests -p "test_*.py"
  5. Live dev check: scripts/dev_check_m11.py exits 0 and
     dev_check_m11.json records all_passed for v2-01/03/28/33/39/40.
  6. git status contains ONLY the expected Milestone-11 files; the sealed
     eval_test_v3.json and pre-existing untracked docs stay untouched.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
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

# Files this milestone is allowed to add or modify.
EXPECTED_PATHS = {
    "config.py",
    "eval.py",
    "agent/pipeline.py",
    "agent/router.py",
    "agent_cli.py",
    "tests/test_agent_m4b.py",
    "tests/test_fast_path_m7.py",
    "tests/test_gating_m8.py",
    "tests/test_reranker_m3.py",
    "tests/test_v3_pipeline_m11.py",
    "scripts/tune_m11_ab.py",
    "scripts/dev_check_m11.py",
    "scripts/verify_m11.py",
    "eval_m11_ab.json",
    "dev_check_m11.json",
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

DEV_TARGETS = ["v2-01", "v2-03", "v2-28", "v2-33", "v2-39", "v2-40"]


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


# ── 2. M11 code rules ────────────────────────────────────────────────────────

def check_m11_rules():
    print("\n=== 2. M11 PIPELINE RULES IN CODE ===")
    import config
    if getattr(config, "TOP_K", None) == 12 and \
            getattr(config, "ANSWER_CONTEXT_K", None) == 12:
        _ok("config.TOP_K == ANSWER_CONTEXT_K == 12")
    else:
        _fail(f"TOP_K={getattr(config, 'TOP_K', None)} "
              f"ANSWER_CONTEXT_K={getattr(config, 'ANSWER_CONTEXT_K', None)}")
    for name in ("AGENT_ACCEPT_THRESHOLD", "AGENT_REJECT_THRESHOLD"):
        if hasattr(config, name):
            _fail(f"config.{name} must be removed in M11")
        else:
            _ok(f"config.{name} absent (TinyBERT veto deleted)")

    pipe_src = open(os.path.join(BASE_DIR, "agent", "pipeline.py"),
                    encoding="utf-8").read()
    router_src = open(os.path.join(BASE_DIR, "agent", "router.py"),
                      encoding="utf-8").read()
    pipe_needles = [
        ("_near_zero_evidence", "both-channel near-zero skip"),
        ("DISCLOSURE_ANSWER", "disclose-and-answer constant"),
        ("[General Knowledge - Not from NCERT Textbooks]",
         "labeled GK fallback in prompt"),
        ("_scope_stripped_query", "scope-word stripping for retrieval"),
        ("_merge_balanced", "balanced sub-query context merge"),
        ("cleanup_search_query", "query cleanup wiring"),
        ("[Synthesis / Connecting Note]",
         "synthesis note label"),
    ]
    for needle, label in pipe_needles:
        if needle in pipe_src:
            _ok(f"pipeline.py contains {label} ({needle!r})")
        else:
            _fail(f"pipeline.py missing {label} ({needle!r})")
    for needle, label in [
            ("cleanup_search_query", "LLM query cleanup"),
            ("CLEANUP_SYSTEM", "cleanup system prompt"),
            ("CLEANUP_SCHEMA", "cleanup JSON schema")]:
        if needle in router_src:
            _ok(f"router.py contains {label} ({needle!r})")
        else:
            _fail(f"router.py missing {label} ({needle!r})")


# ── 3. A/B evidence + reranker decision ──────────────────────────────────────

def check_ab_evidence():
    print("\n=== 3. A/B EVIDENCE (RRF top-12 vs TinyBERT top-12) ===")
    path = os.path.join(BASE_DIR, "eval_m11_ab.json")
    if not os.path.isfile(path):
        _fail("eval_m11_ab.json missing (run scripts/tune_m11_ab.py)")
        return
    data = json.load(open(path, encoding="utf-8"))
    arms = data.get("arms") or {}
    rrf = (arms.get("rrf_top12_no_reranker") or {}).get("page_hit12")
    tb = (arms.get("tinybert_top12_reranked") or {}).get("page_hit12")
    if rrf is None or tb is None:
        _fail(f"eval_m11_ab.json missing arm scores: {sorted(arms)}")
        return
    _info(f"page Hit@12: rrf_top12_no_reranker={rrf} "
          f"tinybert_top12_reranked={tb}")
    import config
    if bool(getattr(config, "RERANK_ENABLED", False)) == (tb >= rrf):
        _ok(f"RERANK_ENABLED={config.RERANK_ENABLED} matches A/B winner "
           f"(tinybert page_hit12 {tb} vs rrf {rrf})")
    else:
        _fail("config.RERANK_ENABLED does not match the A/B winner")


# ── 4. unit tests ────────────────────────────────────────────────────────────

def check_tests():
    print("\n=== 4. UNIT TESTS (full suite) ===")
    rc, text = _run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests",
         "-p", "test_*.py"],
        timeout=1200)
    if rc == 0 and "OK" in text:
        _ok("unittest discover: all tests passed")
    else:
        _fail("unittest discover failed (see output above)")


# ── 5. live dev check ────────────────────────────────────────────────────────

def check_dev():
    print("\n=== 5. LIVE DEV CHECK (v2-01/03/28/33/39/40) ===")
    rc, text = _run([sys.executable, "scripts/dev_check_m11.py"],
                    timeout=1200)
    path = os.path.join(BASE_DIR, "dev_check_m11.json")
    if not os.path.isfile(path):
        _fail("dev_check_m11.json missing")
        return
    data = json.load(open(path, encoding="utf-8"))
    if rc == 0 and data.get("all_passed"):
        _ok(f"dev check {data.get('n_pass')}/{data.get('n_total')} passed")
    else:
        _fail(f"dev check failed: rc={rc} "
              f"all_passed={data.get('all_passed')}")
        for row in data.get("per_query", []):
            if not row.get("passed"):
                _fail(f"  {row.get('id')}: checks={row.get('checks')} "
                      f"missing={row.get('missing_keywords')}")


# ── 6. git status ────────────────────────────────────────────────────────────

def check_git_status():
    print("\n=== 6. GIT STATUS (expected M11 files only) ===")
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
        _ok(f"git status clean: {len(paths)} path(s), all expected M11 "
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
    print("  MILESTONE 11 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_m11_rules()
    check_ab_evidence()
    check_tests()
    check_dev()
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
