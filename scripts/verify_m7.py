# verify_m7.py
"""Milestone 7 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. Unit tests pass: tests.test_fast_path_m7 (M7) plus the full tests suite
     (includes M2-M6 regression coverage).
  3. Live smoke test (in-process, real indices + real LLM backends):
       a. a simple single-book query takes the M3 FAST PATH: trace.path ==
          "fast", exactly ONE llm_call (the streamed answer), answer-stream
          TTFT < 4.0s, Gemini backend (no lm_studio fallback);
       b. a multi-part follow-up-style query triggers the ROUTER:
          trace.path == "router" with a cheap trigger (multi_part /
          follow_up) in trace.router_triggers and a "route"-tagged
          llm_call proving the Gemini router ran (the answer call is
          optional -- the router path may legitimately refuse).
  4. git status contains ONLY the expected Milestone-7 files (clean tree);
     the two pre-existing untracked docs are tolerated and reported.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # never write .pyc into d:/abc

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

ABC_DIR = r"d:\abc"

FAILURES = []

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

TTFT_GATE_S = 4.0

# Files allowed to appear in `git status --porcelain` for this milestone.
EXPECTED_PATHS = {
    "agent/llm_client.py",
    "agent/pipeline.py",
    "tests/test_agent_m4b.py",
    "tests/test_fast_path_m7.py",
    "scripts/verify_m7.py",
    "GATE_REPORT.md",
}
# Pre-existing untracked files that predate Milestone 7; tolerated but
# reported so the tree state is fully visible.
PREEXISTING_UNTRACKED = {
    "delegation_v2.md",
    "EVAL_REPORT_FOR_CLAUDE.md",
}

_state_tmp = None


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


def _prepare_harness_state():
    """Redirect gemini_harness state files into a temp dir so d:/abc is
    never written (same approach as verify_m5.py)."""
    global _state_tmp
    _state_tmp = tempfile.mkdtemp(prefix="m7_harness_state_")
    if os.path.isdir(ABC_DIR):
        for name in os.listdir(ABC_DIR):
            if name.startswith(".gemini_rate_state_") or \
               name == ".gemini_model_limits.json":
                shutil.copy2(os.path.join(ABC_DIR, name),
                             os.path.join(_state_tmp, name))
    os.environ["GEMINI_HARNESS_STATE_DIR"] = _state_tmp
    _info(f"GEMINI_HARNESS_STATE_DIR -> {_state_tmp} (d:/abc read-only)")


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
    print("\n=== 2a. UNIT TESTS: tests.test_fast_path_m7 ===")
    rc, _ = _run([sys.executable, "-m", "unittest",
                  "tests.test_fast_path_m7", "-v"], timeout=300)
    if rc != 0:
        _fail(f"tests.test_fast_path_m7 exited {rc}")
    else:
        _ok("tests.test_fast_path_m7 passed")

    print("\n=== 2b. UNIT TESTS: full suite (unittest discover) ===")
    rc, text = _run([sys.executable, "-m", "unittest", "discover", "tests"],
                    timeout=900, echo=False)
    # echo=False kept output short; re-print only the tail for the report.
    for line in _ascii(text).splitlines()[-15:]:
        print("    " + line)
    if rc != 0:
        _fail(f"unittest discover exited {rc}")
    else:
        _ok("full unit test suite passed (incl. M2-M6 regression)")


# ── 3. Live smoke test: fast path vs router trigger ──────────────────────────

def check_live_smoke():
    print("\n=== 3. LIVE SMOKE TEST (real indices + LLM backends) ===")
    try:
        import agent_cli  # noqa: E402  (loads config/rag_pipeline)
        agent_cli.load_indices()
    except Exception as exc:  # noqa: BLE001
        _fail(f"index load failed: {exc}")
        return

    from agent.pipeline import AgentPipeline  # noqa: E402
    from agent.router import SessionMemory  # noqa: E402

    profile = {"grade": 10, "subject": "Science"}
    pipe = AgentPipeline()

    # 3a. Simple single-book query -> FAST path, ONE llm call, TTFT < 4s.
    q1 = "What is Ohm's law?"
    print(f"  Q1 (fast path expected): {q1}")
    try:
        out1 = pipe.ask(q1, profile=profile, memory=SessionMemory())
    except Exception as exc:  # noqa: BLE001
        _fail(f"fast-path ask() raised: {exc}")
        return
    tr1 = out1["trace"]
    calls1 = tr1.get("llm_calls") or []
    print(f"    path={tr1.get('path')} triggers={tr1.get('router_triggers')} "
          f"llm_calls={len(calls1)} refused={out1.get('refused')}")
    for c in calls1:
        print(f"    llm_call tag={c.get('tag')} backend={c.get('backend_used')} "
              f"model={c.get('model')} ttft_s={c.get('ttft_s')} "
              f"tokens={(c.get('tokens') or {}).get('total_tokens')}")
    print(f"    answer (head): {_ascii(out1.get('answer') or '')[:160]}")

    if tr1.get("path") != "fast":
        _fail(f"Q1 path={tr1.get('path')!r} != 'fast' "
              f"(triggers={tr1.get('router_triggers')})")
    elif len(calls1) != 1:
        _fail(f"Q1 llm_calls={len(calls1)} != 1 (expected single "
              "streamed generation, no router call)")
    else:
        _ok("Q1 used fast path with exactly 1 LLM call")
    if calls1:
        ttft = calls1[-1].get("ttft_s")
        if ttft is None:
            _fail("Q1 answer stream reported no ttft_s")
        elif ttft >= TTFT_GATE_S:
            _fail(f"Q1 answer TTFT {ttft:.3f}s >= {TTFT_GATE_S}s")
        else:
            _ok(f"Q1 answer TTFT {ttft:.3f}s < {TTFT_GATE_S}s")
        backs = {c.get("backend_used") for c in calls1}
        if "lm_studio" in backs or "gemini" not in backs:
            _fail(f"Q1 backend_used={sorted(backs)} (expected gemini only)")
        else:
            _ok(f"Q1 served by Gemini backend(s): {sorted(backs)}")

    # 3b. Multi-part query -> ROUTER path (cheap multi_part trigger).
    q2 = ("What is Ohm's law? How does it differ from Kirchhoff's "
          "circuit laws?")
    print(f"  Q2 (router expected): {q2}")
    try:
        out2 = pipe.ask(q2, profile=profile, memory=SessionMemory())
    except Exception as exc:  # noqa: BLE001
        _fail(f"router-path ask() raised: {exc}")
        return
    tr2 = out2["trace"]
    calls2 = tr2.get("llm_calls") or []
    print(f"    path={tr2.get('path')} triggers={tr2.get('router_triggers')} "
          f"llm_calls={len(calls2)} refused={out2.get('refused')}")
    for c in calls2:
        print(f"    llm_call tag={c.get('tag')} backend={c.get('backend_used')} "
              f"model={c.get('model')} ttft_s={c.get('ttft_s')} "
              f"tokens={(c.get('tokens') or {}).get('total_tokens')}")
    print(f"    router_output: {tr2.get('router_output')}")
    print(f"    answer (head): {_ascii(out2.get('answer') or '')[:160]}")

    if tr2.get("path") != "router":
        _fail(f"Q2 path={tr2.get('path')!r} != 'router' "
              f"(triggers={tr2.get('router_triggers')})")
    elif not ({"multi_part", "follow_up", "cross_grade",
               "low_confidence"} & set(tr2.get("router_triggers") or [])):
        _fail(f"Q2 router_triggers={tr2.get('router_triggers')} "
              "has no known trigger")
    elif not any(c.get("tag") == "route" for c in calls2):
        _fail(f"Q2 llm_calls={[(c.get('tag'), c.get('backend_used')) for c in calls2]} "
              "has no 'route' call -- router did not run")
    else:
        _ok("Q2 triggered the router "
           f"(triggers={tr2.get('router_triggers')}, "
           f"llm_calls={len(calls2)}, "
           f"route_backend={[c.get('backend_used') for c in calls2 if c.get('tag') == 'route']})")


# ── 4. git status clean (expected M7 files only) ─────────────────────────────

def check_git_status():
    print("\n=== 4. GIT STATUS (expected M7 files only) ===")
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
        _ok(f"git status clean: {len(paths)} path(s), all expected M7 "
           "deliverables or pre-existing untracked docs")
        for p in sorted(paths):
            tag = " (pre-existing untracked)" if p in pre else ""
            print(f"    - {p}{tag}")


def main():
    print("=" * 62)
    print("  MILESTONE 7 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    _prepare_harness_state()

    check_hashes()
    check_unit_tests()
    check_live_smoke()
    check_git_status()

    if _state_tmp:
        shutil.rmtree(_state_tmp, ignore_errors=True)
        os.environ.pop("GEMINI_HARNESS_STATE_DIR", None)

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
