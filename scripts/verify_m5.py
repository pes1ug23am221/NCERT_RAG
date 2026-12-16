# verify_m5.py
"""Milestone 5 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. eval_m5.json exists, was produced on the frozen eval_test.json with the
     fixed gemini-3.1-flash-lite judge, and is 100% Gemini-clean: zero
     lm_studio fallback in ANY per-query backend_used / llm_calls entry.
  3. Numeric gate vs eval_baseline_v2.json and eval_m3.json:
       - cross_grade correctness BEATS both baselines
       - follow_up correctness >= best baseline (baselines already perfect;
         regression fails)
       - refusal accuracy BEATS both baselines
       - ZERO single-book Hit@5 regression vs m3 (per-query, not just mean)
  4. Latency gate: p50 TTFT (answer stream) < 4.0s and p95 total < 10.0s.
  5. agent_cli.py --trace smoke test passes live (router JSON, filters,
     reranker scores, retries, backend_used, token cost all printed).
  6. eval_comparison.md exists and covers all three runs.
  7. git status contains ONLY the expected Milestone-5 files (clean tree).

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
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
KEYS_PATH = os.path.join(ABC_DIR, ".gemini_keys")

FAILURES = []

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

EXPECTED_JUDGE = "gemini-3.1-flash-lite"
EVAL_FILE = "eval_test.json"
M5_FILE = "eval_m5.json"
BASELINE_FILE = "eval_baseline_v2.json"
M3_FILE = "eval_m3.json"
COMPARISON_FILE = "eval_comparison.md"

TTFT_P50_GATE_S = 4.0
TOTAL_P95_GATE_S = 10.0

# Files allowed to appear in `git status --porcelain` for this milestone.
EXPECTED_PATHS = {
    "agent_cli.py",
    "eval.py",
    "agent/pipeline.py",
    "agent/llm_client.py",
    "eval_m5.json",
    "eval_comparison.md",
    "README.md",
    "requirements.txt",
    "scripts/make_eval_comparison.py",
    "scripts/verify_m5.py",
    "GATE_REPORT.md",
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


def _load(name):
    with open(os.path.join(BASE_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def _prepare_harness_state():
    """Redirect gemini_harness state files into a temp dir so d:/abc is
    never written (same approach as verify_m4b.py)."""
    global _state_tmp
    _state_tmp = tempfile.mkdtemp(prefix="m5_harness_state_")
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


# ── 2. eval_m5.json integrity + 100% Gemini ─────────────────────────────────

def check_eval_m5():
    print("\n=== 2. eval_m5.json INTEGRITY + 100% GEMINI ===")
    path = os.path.join(BASE_DIR, M5_FILE)
    if not os.path.isfile(path):
        _fail(f"missing {M5_FILE} (run eval.py --mode agent first)")
        return None
    data = _load(M5_FILE)
    if data.get("eval_file") != EVAL_FILE:
        _fail(f"eval_file={data.get('eval_file')!r} != {EVAL_FILE!r}")
    if data.get("judge_model") != EXPECTED_JUDGE:
        _fail(f"judge_model={data.get('judge_model')!r} != "
              f"{EXPECTED_JUDGE!r}")
    else:
        _ok(f"judge model fixed: {data.get('judge_model')}")
    if data.get("pipeline") != "agent":
        _fail(f"pipeline={data.get('pipeline')!r} != 'agent'")

    per_query = data.get("per_query") or []
    bad = []
    for r in per_query:
        backs = r.get("backends") or []
        joined = r.get("backend_used") or ""
        if r.get("fallback_contaminated") or \
           any(b != "gemini" for b in backs) or \
           "lm_studio" in joined or "unknown" in joined.split("+"):
            bad.append((r.get("id"), backs, joined))
    summary = data.get("summary") or {}
    n_fb = summary.get("n_fallback_queries")
    if bad or n_fb:
        _fail(f"{len(bad)} quer(ies) contaminated / "
              f"n_fallback_queries={n_fb}: {bad[:5]}")
    else:
        _ok(f"100% Gemini: all {len(per_query)} queries served by Gemini, "
           "zero lm_studio fallback")
    bc = summary.get("backend_counts") or {}
    _info(f"backend_counts={bc} tokens_total="
          f"{(summary.get('tokens_total') or {}).get('total_tokens')}")
    return data


# ── helpers for numeric gate ────────────────────────────────────────────────

def _cat_rows(data, cat):
    return [r for r in data.get("per_query", [])
            if r.get("category") == cat]


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _cat_correctness(data, cat):
    return _mean([(r.get("judge") or {}).get("correctness")
                  for r in _cat_rows(data, cat)])


def _cat_refusal_acc(data):
    vals = [r.get("refusal_correct") for r in _cat_rows(data, "refusal")]
    vals = [v for v in vals if v is not None]
    return (sum(1 for v in vals if v) / len(vals)) if vals else None


def _cat_hit5(data, cat):
    vals = [r.get("hit_at_5") for r in _cat_rows(data, cat)]
    vals = [v for v in vals if v is not None]
    return _mean([1 if v else 0 for v in vals])


# ── 3. Numeric quality gate ──────────────────────────────────────────────────

def check_numeric(m5):
    print("\n=== 3. NUMERIC GATE vs baseline_v2 / m3_reranked ===")
    if m5 is None:
        _fail("eval_m5.json missing; cannot run numeric gate")
        return
    try:
        base = _load(BASELINE_FILE)
        m3 = _load(M3_FILE)
    except OSError as exc:
        _fail(f"cannot load baseline files: {exc}")
        return

    areas = [
        ("cross_grade", lambda d: _cat_correctness(d, "cross_grade")),
        ("follow_up", lambda d: _cat_correctness(d, "follow_up")),
        ("refusal", _cat_refusal_acc),
    ]
    for name, fn in areas:
        vb = fn(base)
        vm = fn(m3)
        v5 = fn(m5)
        cands = [v for v in (vb, vm) if v is not None]
        best = max(cands) if cands else None
        print(f"  {name:12s} baseline_v2={vb}  m3={vm}  m5={v5}")
        if v5 is None or best is None:
            _fail(f"{name}: missing metric (m5={v5}, best_baseline={best})")
        elif best >= 1.0:
            # Baselines already perfect: the gate is "no regression".
            if v5 >= 1.0:
                _ok(f"{name}: perfect score maintained (m5={v5})")
            else:
                _fail(f"{name}: regressed below perfect baselines "
                      f"(m5={v5} < 1.0)")
        elif v5 > best:
            _ok(f"{name}: m5 {v5:.3f} beats best baseline {best:.3f}")
        else:
            _fail(f"{name}: m5 {v5:.3f} does not beat best baseline "
                  f"{best:.3f}")

    # Zero single-book Hit@5 regression vs M3, checked PER QUERY.
    m3_hits = {r["id"]: r.get("hit_at_5")
               for r in _cat_rows(m3, "single_book")}
    regressions = []
    for r in _cat_rows(m5, "single_book"):
        if m3_hits.get(r["id"]) and not r.get("hit_at_5"):
            regressions.append(r["id"])
    m5_sb = _cat_hit5(m5, "single_book")
    m3_sb = _cat_hit5(m3, "single_book")
    print(f"  single_book Hit@5: m3={m3_sb}  m5={m5_sb}  "
          f"regressions={regressions}")
    if regressions:
        _fail(f"single_book Hit@5 regressed vs m3 on: {regressions}")
    else:
        _ok("zero single_book Hit@5 regression vs m3_reranked")


# ── 4. Latency gate ──────────────────────────────────────────────────────────

def check_latency(m5):
    print("\n=== 4. LATENCY GATE ===")
    if m5 is None:
        _fail("eval_m5.json missing; cannot run latency gate")
        return
    s = m5.get("summary") or {}
    ttft = s.get("ttft_p50_s")
    p95 = s.get("latency_p95_s")
    print(f"  p50 TTFT (answer stream) = {ttft} s  (gate < "
          f"{TTFT_P50_GATE_S} s)")
    print(f"  p95 total latency       = {p95} s  (gate < "
          f"{TOTAL_P95_GATE_S} s)")
    print(f"  p50 e2e TTFT (incl. routing/retrieval) = "
          f"{s.get('e2e_ttft_p50_s')} s")
    if ttft is None:
        _fail("ttft_p50_s missing from eval_m5.json summary")
    elif ttft >= TTFT_P50_GATE_S:
        _fail(f"p50 TTFT {ttft:.3f}s >= {TTFT_P50_GATE_S}s")
    else:
        _ok(f"p50 TTFT {ttft:.3f}s < {TTFT_P50_GATE_S}s")
    if p95 is None:
        _fail("latency_p95_s missing from eval_m5.json summary")
    elif p95 >= TOTAL_P95_GATE_S:
        _fail(f"p95 total latency {p95:.3f}s >= {TOTAL_P95_GATE_S}s")
    else:
        _ok(f"p95 total latency {p95:.3f}s < {TOTAL_P95_GATE_S}s")


# ── 5. agent_cli.py --trace smoke test ───────────────────────────────────────

def check_cli_trace():
    print("\n=== 5. agent_cli.py --trace SMOKE TEST ===")
    if not os.path.isfile(os.path.join(BASE_DIR, "agent_cli.py")):
        _fail("agent_cli.py missing")
        return
    env = dict(os.environ)
    env["GEMINI_HARNESS_STATE_DIR"] = _state_tmp or ABC_DIR
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "agent_cli.py", "--query",
           "What is Ohm's law?", "--trace", "--no-stream"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             cwd=BASE_DIR, timeout=600, env=env)
    except Exception as exc:  # noqa: BLE001
        _fail(f"agent_cli.py subprocess failed: {exc}")
        return
    text = _ascii(out.stdout + "\n" + out.stderr)
    print("  --- agent_cli output (tail) ---")
    for line in text.splitlines()[-40:]:
        print("  " + line)
    print("  --- end agent_cli output ---")
    if out.returncode != 0:
        _fail(f"agent_cli.py exited {out.returncode}")
        return
    required = ["--- Trace ---", "router_output", "filters",
                "reranker_scores", "retries", "backend_used",
                "llm_calls", "tokens"]
    missing = [k for k in required if k not in text]
    if missing:
        _fail(f"trace output missing markers: {missing}")
    elif "lm_studio" in text:
        _fail("agent_cli trace shows lm_studio fallback")
    else:
        _ok("agent_cli --trace smoke test passed "
           "(router/filters/scores/retries/backend/tokens printed, "
           "Gemini backend)")


# ── 6. eval_comparison.md exists ─────────────────────────────────────────────

def check_comparison():
    print("\n=== 6. eval_comparison.md ===")
    path = os.path.join(BASE_DIR, COMPARISON_FILE)
    if not os.path.isfile(path):
        _fail(f"missing {COMPARISON_FILE} "
              "(run scripts/make_eval_comparison.py)")
        return
    text = open(path, encoding="utf-8").read()
    for tag in ("baseline_v2", "m3_reranked", "m5_agentic"):
        if tag not in text:
            _fail(f"{COMPARISON_FILE} does not mention {tag}")
            return
    _ok(f"{COMPARISON_FILE} covers all three runs")


# ── 7. git status clean (expected M5 files only) ─────────────────────────────

def check_git_status():
    print("\n=== 7. GIT STATUS (expected M5 files only) ===")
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
    unexpected = [p for p in paths if p not in EXPECTED_PATHS]
    if unexpected:
        _fail(f"unexpected files in git status: {unexpected}")
    else:
        _ok(f"git status clean: {len(paths)} file(s), all expected M5 "
           "deliverables")
        for p in sorted(paths):
            print(f"    - {p}")


def main():
    print("=" * 62)
    print("  MILESTONE 5 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    _prepare_harness_state()

    check_hashes()
    m5 = check_eval_m5()
    check_numeric(m5)
    check_latency(m5)
    check_cli_trace()
    check_comparison()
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
