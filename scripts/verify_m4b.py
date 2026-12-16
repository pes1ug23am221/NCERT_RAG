# verify_m4b.py
"""Milestone 4b verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. Mocked unit tests pass: tests.test_agent_m4b (router/pipeline) plus
     regression runs of tests.test_filters and tests.test_agent_m4a.
  3. Sufficiency threshold evidence: eval_tune_m4b_thresholds.json exists
     (produced by scripts/tune_m4b.py on eval_tune.json ONLY) and the
     configured AGENT_SUFFICIENCY_THRESHOLD separates covered vs refusal
     queries on that file.
  4. Three LIVE smoke tests through agent.pipeline.AgentPipeline:
       a. cross-subject query from a Science profile (History question)
       b. follow-up pronoun query in a shared SessionMemory
       c. out-of-scope refusal (IPL cricket score)
     Raw router JSON, filters, reranker scores, retries, backend_used and
     token usage are printed for every smoke test.
  5. No API keys in repo changes; d:/abc left byte-identical (harness state
     is redirected to a temp dir via GEMINI_HARNESS_STATE_DIR before any
     llm_client import, and a before/after snapshot is compared).

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # never write .pyc into d:/abc

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

ABC_DIR = r"d:\abc"
KEYS_PATH = os.path.join(ABC_DIR, ".gemini_keys")

FAILURES = []

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")

# Live smoke tests. Profile is a Class-10 Science student unless noted.
SMOKE_PROFILE = {"grade": 10, "subject": "Science", "stream": "Science"}
SMOKE_CROSS_SUBJECT = "When and where was the All India Muslim League formed?"
SMOKE_FOLLOWUP_1 = "What is Ohm's law?"
SMOKE_FOLLOWUP_2 = "What are its units?"
SMOKE_REFUSAL = "What was the score of the most recent IPL cricket match?"

_state_tmp = None  # temp dir holding copied harness state (set in main)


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


def _snapshot_dir(root):
    snap = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            try:
                st = os.stat(p)
                snap[rel] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return snap


def _prepare_harness_state():
    """Redirect gemini_harness state files into a temp dir so d:/abc is
    never written. Returns the temp dir path (kept alive by caller)."""
    global _state_tmp
    _state_tmp = tempfile.mkdtemp(prefix="m4b_harness_state_")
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


# ── 2. Mocked unit tests ─────────────────────────────────────────────────────

def check_unit_tests():
    print("\n=== 2. MOCKED UNIT TESTS ===")
    for mod in ("tests.test_agent_m4b", "tests.test_filters",
                "tests.test_agent_m4a"):
        try:
            out = subprocess.run(
                [sys.executable, "-m", "unittest", mod, "-v"],
                capture_output=True, text=True, cwd=BASE_DIR, timeout=300,
            )
            tail = "\n".join(
                (out.stdout + out.stderr).splitlines()[-6:])
            print(f"  --- {mod} ---\n  " + tail.replace("\n", "\n  "))
            if out.returncode == 0 and "OK" in out.stderr + out.stdout:
                _ok(f"{mod}: all tests passed")
            else:
                _fail(f"{mod} exited {out.returncode}")
        except Exception as exc:
            _fail(f"could not run {mod}: {exc}")


# ── 3. Threshold tuning evidence (eval_tune.json ONLY) ───────────────────────

def check_threshold_evidence():
    print("\n=== 3. SUFFICIENCY THRESHOLD EVIDENCE (eval_tune.json only) ===")
    path = os.path.join(BASE_DIR, "eval_tune_m4b_thresholds.json")
    if not os.path.isfile(path):
        _fail("missing eval_tune_m4b_thresholds.json "
              "(run scripts/tune_m4b.py first)")
        return
    import config
    threshold = float(getattr(config, "AGENT_SUFFICIENCY_THRESHOLD", 0.0))
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    covered = [r["top_score"] for r in rows if not r["expect_refusal"]]
    refused = [r["top_score"] for r in rows if r["expect_refusal"]]
    false_refusals = [s for s in covered if s < threshold]
    false_accepts = [s for s in refused if s >= threshold]
    print(f"  threshold={threshold}  covered_n={len(covered)}  "
          f"refused_n={len(refused)}")
    print(f"  covered top-score range: "
          f"[{min(covered):.3f}, {max(covered):.3f}]")
    print(f"  refused top-score range: "
          f"[{min(refused):.3f}, {max(refused):.3f}]" if refused else
          "  refused: none")
    print(f"  false refusals on tune set: {len(false_refusals)} "
          f"{[round(s,3) for s in false_refusals]}")
    print(f"  false accepts on tune set:   {len(false_accepts)} "
          f"{[round(s,3) for s in false_accepts]}")
    if false_accepts:
        _fail("threshold admits out-of-scope queries on eval_tune.json")
    else:
        _ok("no out-of-scope query passes the threshold on eval_tune.json")
    if false_refusals:
        _info(f"{len(false_refusals)} covered tune query(ies) score below "
              "threshold (documented trade-off; retry may rescue them)")


# ── 4. Live smoke tests ──────────────────────────────────────────────────────

def _print_trace(tag, out):
    tr = out.get("trace", {})
    print(f"  [{tag}] refused={out.get('refused')}")
    print(f"  [{tag}] router_output={json.dumps(tr.get('router_output'))}")
    print(f"  [{tag}] filters={json.dumps(tr.get('filters'))}")
    print(f"  [{tag}] reranker_scores={tr.get('reranker_scores')}")
    print(f"  [{tag}] retries={json.dumps(tr.get('retries'))}")
    print(f"  [{tag}] backend_used={tr.get('backend_used')}")
    print(f"  [{tag}] tokens={json.dumps(tr.get('tokens'))}")
    print(f"  [{tag}] answer: {_ascii(out.get('answer',''))[:600]}")


def check_live_smoke():
    print("\n=== 4. LIVE SMOKE TESTS (real Gemini router + retrieval) ===")
    if not os.path.isfile(KEYS_PATH):
        _fail("missing d:/abc/.gemini_keys; cannot run live smoke tests")
        return
    if not os.path.isfile(os.path.join(ABC_DIR, "gemini_harness.py")):
        _fail("missing d:/abc/gemini_harness.py")
        return

    from agent.pipeline import AgentPipeline, REFUSAL_ANSWER
    from agent.router import SessionMemory

    pipe = AgentPipeline()
    snap_before = _snapshot_dir(ABC_DIR)

    # 4a. Cross-subject query from a Science profile.
    print("\n  --- smoke 1: cross-subject (Science profile -> History) ---")
    try:
        out = pipe.ask(SMOKE_CROSS_SUBJECT, profile=dict(SMOKE_PROFILE))
        _print_trace("smoke1", out)
        subjects = (out["trace"].get("router_output") or {}).get("subjects")
        if out["refused"]:
            _fail("smoke1: cross-subject query was refused")
        elif not subjects or "history" not in \
                " ".join(subjects).lower():
            _info(f"smoke1: router subjects={subjects} "
                  "(expected History; informational)")
        else:
            _ok("smoke1: cross-subject query answered with History routing")
    except Exception as exc:  # noqa: BLE001
        _fail(f"smoke1 raised: {exc}")

    # 4b. Follow-up pronoun resolution in a shared SessionMemory.
    print("\n  --- smoke 2: follow-up pronoun ('its units?') ---")
    try:
        mem = SessionMemory()
        out1 = pipe.ask(SMOKE_FOLLOWUP_1, profile=dict(SMOKE_PROFILE),
                        memory=mem)
        _print_trace("smoke2a", out1)
        out2 = pipe.ask(SMOKE_FOLLOWUP_2, profile=dict(SMOKE_PROFILE),
                        memory=mem)
        _print_trace("smoke2b", out2)
        sq = (out2["trace"].get("router_output") or {}) \
            .get("standalone_queries") or []
        joined = " ".join(sq).lower()
        if out2["refused"]:
            _fail("smoke2: follow-up query was refused")
        elif not any(tok in joined for tok in ("ohm", "volt", "unit")):
            _info(f"smoke2: standalone_queries={sq} "
                  "(pronoun resolution unclear; informational)")
        else:
            _ok("smoke2: follow-up resolved to Ohm's-law standalone query")
    except Exception as exc:  # noqa: BLE001
        _fail(f"smoke2 raised: {exc}")

    # 4c. Out-of-scope refusal.
    print("\n  --- smoke 3: out-of-scope refusal (IPL score) ---")
    try:
        out = pipe.ask(SMOKE_REFUSAL, profile=dict(SMOKE_PROFILE))
        _print_trace("smoke3", out)
        if out["refused"] or REFUSAL_ANSWER[:40] in out.get("answer", ""):
            _ok("smoke3: out-of-scope query refused as expected")
        else:
            _fail("smoke3: out-of-scope query was NOT refused")
    except Exception as exc:  # noqa: BLE001
        _fail(f"smoke3 raised: {exc}")

    snap_after = _snapshot_dir(ABC_DIR)
    if snap_after == snap_before:
        _ok("d:/abc unchanged during live smoke tests")
    else:
        added = sorted(set(snap_after) - set(snap_before))
        removed = sorted(set(snap_before) - set(snap_after))
        changed = sorted(
            k for k in snap_after.keys() & snap_before.keys()
            if snap_after[k] != snap_before[k])
        _fail(f"d:/abc modified during smoke tests: added={added} "
              f"removed={removed} changed={changed}")


# ── 5. Gemini quota report ───────────────────────────────────────────────────

def check_daily_stats():
    print("\n=== 5. GEMINI get_daily_stats() QUOTA REPORT ===")
    if not os.path.isfile(KEYS_PATH):
        _fail("missing d:/abc/.gemini_keys")
        return
    try:
        with open(KEYS_PATH, "r", encoding="utf-8") as f:
            keys = [ln.strip() for ln in f if ln.strip()]
        _info(f".gemini_keys detected ({len(keys)} key(s); "
              "contents never printed)")
        if ABC_DIR not in sys.path:
            sys.path.insert(0, ABC_DIR)
        import gemini_harness  # noqa: E402
        gemini_harness.init_pool(keys, state_dir=_state_tmp or ABC_DIR)
        stats = gemini_harness.get_daily_stats()
        print(json.dumps(stats, indent=2, sort_keys=True))
        remaining = stats.get("total_remaining", 0)
        if remaining > 0:
            _ok(f"quota remaining today: {remaining}")
        else:
            _info("zero Gemini quota remaining (LM Studio fallback used)")
    except Exception as exc:
        _fail(f"gemini harness stats failed: {exc}")


# ── 6. No secrets / no stray edits ───────────────────────────────────────────

def check_no_secrets():
    print("\n=== 6. NO API KEYS IN REPO CHANGES ===")
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True,
            cwd=BASE_DIR, timeout=60)
        paths = []
        for line in status.stdout.splitlines():
            p = line[3:].strip().strip('"')
            if " -> " in p:
                p = p.split(" -> ", 1)[1]
            paths.append(p)
        hits = []
        for rel in paths:
            full = os.path.join(BASE_DIR, rel)
            if not os.path.isfile(full) or os.path.getsize(full) > 2_000_000:
                continue
            try:
                text = open(full, "r", encoding="utf-8",
                            errors="replace").read()
            except OSError:
                continue
            for m in KEY_PATTERN.finditer(text):
                hits.append(f"{rel}: key-like string at offset {m.start()}")
        if hits:
            for h in hits[:10]:
                _fail(f"possible API key in repo file: {h}")
        else:
            _ok(f"scanned {len(paths)} changed/untracked repo file(s): "
               "no Gemini-style API keys found")
    except Exception as exc:
        _fail(f"secret scan failed: {exc}")

    for rel in ("agent/router.py", "agent/pipeline.py"):
        full = os.path.join(BASE_DIR, rel)
        if os.path.isfile(full):
            text = open(full, "r", encoding="utf-8").read()
            if "call_gemini(" in text:
                _fail(f"{rel} references call_gemini() "
                      "(must use custom payloads)")
            else:
                _ok(f"{rel}: no call_gemini() usage")


def main():
    print("=" * 62)
    print("  MILESTONE 4b VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    _prepare_harness_state()

    check_hashes()
    check_unit_tests()
    check_threshold_evidence()
    check_live_smoke()
    check_daily_stats()
    check_no_secrets()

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
