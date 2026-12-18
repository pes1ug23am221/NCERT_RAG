# verify_m9.py
"""Milestone 9 verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. eval_test_v2.json integrity: 45-50 entries, unique ids, zero exact
     question overlap with eval_tune_v2.json, zero Maths expected_books,
     every expected_books entry exists in data/metadata.json, every
     source.pdf_idx exists in data/pages/<book_id>.jsonl, 5-6 refusal
     entries (>=1 Maths refusal), and eval_test.json untouched.
  3. Sealed-benchmark runs exist: eval_v2_baseline.json,
     eval_v2_m3.json, eval_v2_agentic.json, eval_comparison_v2.md.
  4. Zero LM Studio fallback contamination across all 3 runs.
  5. Agentic gate vs baselines (per-query correctness/refusal from the
     run JSONs): v2_agentic beats the best baseline on
     higher_from_lower_profile, cross_grade, cross_subject, multi_turn
     and refusal; single_book Hit@5 has no regression vs m3_reranked.
  6. Latency gates on v2_agentic: p50 TTFT < 4s, p95 total < 10s.
  7. git status contains ONLY the expected Milestone-9 files (clean
     tree); pre-existing untracked docs and _pagesearch.py tolerated.

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import math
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

EXPECTED_PATHS = {
    "eval_test_v2.json",
    "eval_v2_baseline.json",
    "eval_v2_m3.json",
    "eval_v2_agentic.json",
    "eval_comparison_v2.md",
    "scripts/make_eval_comparison_v2.py",
    "scripts/verify_m9.py",
    "GATE_REPORT.md",
    "README.md",
}
PREEXISTING_UNTRACKED = {
    "delegation_v2.md",
    "EVAL_REPORT_FOR_CLAUDE.md",
    "_pagesearch.py",
    "nul",
}

GATE_CATEGORIES = ["higher_from_lower_profile", "cross_grade",
                   "cross_subject", "multi_turn", "refusal"]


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


# ── 2. eval_test_v2.json integrity ───────────────────────────────────────────

def check_eval_set():
    print("\n=== 2. eval_test_v2.json INTEGRITY ===")
    v2_path = os.path.join(BASE_DIR, "eval_test_v2.json")
    tune_path = os.path.join(BASE_DIR, "eval_tune_v2.json")
    meta_path = os.path.join(BASE_DIR, "data", "metadata.json")
    if not all(os.path.isfile(p) for p in (v2_path, tune_path, meta_path)):
        _fail("eval_test_v2.json / eval_tune_v2.json / metadata.json missing")
        return

    entries = json.load(open(v2_path, encoding="utf-8"))
    tune = json.load(open(tune_path, encoding="utf-8"))
    meta = {b["book_id"]: b
            for b in json.load(open(meta_path, encoding="utf-8"))}

    n = len(entries)
    ids = [e.get("id") for e in entries]
    if 45 <= n <= 50 and len(set(ids)) == n:
        _ok(f"{n} entries, {len(set(ids))} unique ids")
    else:
        _fail(f"entry count {n} (need 45-50) or duplicate ids")

    tq = {_norm(e.get("question")) for e in tune}
    overlap = [e["id"] for e in entries
               if _norm(e.get("question")) in tq]
    if overlap:
        _fail(f"question overlap with eval_tune_v2.json: {overlap}")
    else:
        _ok("zero question overlap with eval_tune_v2.json")

    maths = [e["id"] for e in entries
             if any("mathematics" in b for b in
                    (e.get("expected_books") or []))]
    if maths:
        _fail(f"Maths expected_books present: {maths}")
    else:
        _ok("zero Maths expected_books")

    n_refuse = sum(1 for e in entries if e.get("expect_refusal"))
    # Maths-refusal detection: refusal entries whose question mentions
    # maths-related terms count as the >=1 Maths refusal requirement.
    maths_q = sum(
        1 for e in entries
        if e.get("expect_refusal")
        and re.search(r"math|pythagor|integral|algebra|geometry|trig",
                      str(e.get("question", "")), re.I))
    if 5 <= n_refuse <= 6 and maths_q >= 1:
        _ok(f"{n_refuse} refusal entries ({maths_q} Maths-related)")
    else:
        _fail(f"refusal count {n_refuse} (need 5-6, >=1 Maths); "
              f"maths_q={maths_q}")

    errs = []
    pages_dir = os.path.join(BASE_DIR, "data", "pages")
    for e in entries:
        for b in e.get("expected_books") or []:
            if b not in meta:
                errs.append((e["id"], "unknown book", b))
        src = e.get("source") or {}
        bid = src.get("book_id")
        if bid:
            pf = os.path.join(pages_dir, f"{bid}.jsonl")
            if not os.path.isfile(pf):
                errs.append((e["id"], "missing pages file", bid))
                continue
            idxs = {json.loads(l)["pdf_idx"]
                    for l in open(pf, encoding="utf-8") if l.strip()}
            if src.get("pdf_idx") not in idxs:
                errs.append((e["id"], "bad pdf_idx", src.get("pdf_idx")))
            if bid in meta and \
                    src.get("relative_path") != meta[bid]["relative_path"]:
                errs.append((e["id"], "bad relative_path"))
    if errs:
        _fail(f"corpus reference errors: {errs[:10]}")
    else:
        _ok("all expected_books/source references resolve in corpus")

    # eval_test.json must be untouched (identical to milestone-7 blob).
    rc2, blob_hex = _run(["git", "hash-object", "eval_test.json"],
                         echo=False)
    rc3, ref_hex = _run(["git", "rev-parse", "milestone-7:eval_test.json"],
                        echo=False)
    if rc2 == 0 and rc3 == 0 and \
            blob_hex.split()[0] == ref_hex.split()[0]:
        _ok("eval_test.json identical to milestone-7 (untouched)")
    else:
        _fail("eval_test.json differs from milestone-7!")


# ── 3. Run artifacts present ─────────────────────────────────────────────────

def check_artifacts():
    print("\n=== 3. RUN ARTIFACTS ===")
    for fn in ("eval_v2_baseline.json", "eval_v2_m3.json",
               "eval_v2_agentic.json", "eval_comparison_v2.md"):
        p = os.path.join(BASE_DIR, fn)
        if os.path.isfile(p) and os.path.getsize(p) > 100:
            _ok(f"{fn} present ({os.path.getsize(p)} bytes)")
        else:
            _fail(f"{fn} missing or empty")


# ── 4-6. Run metrics ─────────────────────────────────────────────────────────

def _load_run(name):
    with open(os.path.join(BASE_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def _cat_metric(data, cat, field):
    rows = [r for r in data.get("per_query", [])
            if r.get("category") == cat]
    if field == "refusal_accuracy":
        vals = [r.get("refusal_correct") for r in rows]
        vals = [v for v in vals if v is not None]
        return (sum(1 for v in vals if v) / len(vals)) if vals else None
    vals = [(r.get("judge") or {}).get(field) for r in rows]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def check_runs():
    print("\n=== 4. FALLBACK CONTAMINATION (all 3 runs) ===")
    runs = {}
    ok = True
    for tag, fn in (("baseline_v2", "eval_v2_baseline.json"),
                    ("m3_reranked", "eval_v2_m3.json"),
                    ("v2_agentic", "eval_v2_agentic.json")):
        if not os.path.isfile(os.path.join(BASE_DIR, fn)):
            _fail(f"{fn} missing; cannot check contamination")
            ok = False
            continue
        d = _load_run(fn)
        runs[tag] = d
        s = d.get("summary", {})
        n_fb = s.get("n_fallback_queries")
        bad_rows = [r.get("id") for r in d.get("per_query", [])
                    if r.get("fallback_contaminated")]
        if s.get("fallback_contaminated") or bad_rows:
            _fail(f"{tag}: {n_fb} fallback-contaminated query(ies) "
                  f"{bad_rows[:8]}")
            ok = False
        else:
            _ok(f"{tag}: 0 fallback-contaminated queries")
    if not ok:
        return

    print("\n=== 5. AGENTIC GATE vs BASELINES ===")
    ag, bl, m3 = runs["v2_agentic"], runs["baseline_v2"], runs["m3_reranked"]
    all_ok = True
    for cat in GATE_CATEGORIES:
        va = _cat_metric(ag, cat, "correctness") \
            if cat != "refusal" else _cat_metric(ag, cat,
                                                 "refusal_accuracy")
        vb = _cat_metric(bl, cat, "correctness") \
            if cat != "refusal" else _cat_metric(bl, cat,
                                                 "refusal_accuracy")
        vm = _cat_metric(m3, cat, "correctness") \
            if cat != "refusal" else _cat_metric(m3, cat,
                                                 "refusal_accuracy")
        cands = [x for x in (vb, vm) if x is not None]
        best = max(cands) if cands else None
        if va is None or best is None:
            _fail(f"{cat}: missing metric (agentic={va} best_base={best})")
            all_ok = False
            continue
        passed = (va >= best) if best >= 1.0 else (va > best)
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_ok = False
        _info(f"{cat}: baseline={vb} m3={vm} agentic={va} -> {status}")
        if passed:
            _ok(f"{cat}: v2_agentic {va:.3f} vs best baseline "
               f"{best:.3f}")
        else:
            _fail(f"{cat}: v2_agentic {va:.3f} !> best baseline "
                  f"{best:.3f}")

    # single_book Hit@5 regression vs m3
    def hit5(d, cat):
        rows = [r for r in d.get("per_query", [])
                if r.get("category") == cat]
        rows = [r for r in rows if not r.get("expect_refusal")]
        vals = [r.get("hit_at_5") for r in rows]
        vals = [v for v in vals if v is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None

    sa, sm = hit5(ag, "single_book"), hit5(m3, "single_book")
    if sa is None or sm is None:
        _fail(f"single_book Hit@5 missing (agentic={sa} m3={sm})")
        all_ok = False
    elif sa >= sm:
        _ok(f"single_book Hit@5: agentic {sa:.3f} >= m3 {sm:.3f} "
            "(no regression)")
    else:
        _fail(f"single_book Hit@5 regression: agentic {sa:.3f} < "
              f"m3 {sm:.3f}")
        all_ok = False

    print("\n=== 6. LATENCY GATES (v2_agentic) ===")
    s = ag.get("summary", {})
    ttft = s.get("ttft_p50_s")
    p95 = s.get("latency_p95_s")
    if ttft is not None and ttft < 4.0:
        _ok(f"p50 TTFT {ttft:.3f}s < 4.0s")
    else:
        _fail(f"p50 TTFT {ttft}s not < 4.0s")
        all_ok = False
    if p95 is not None and p95 < 10.0:
        _ok(f"p95 total latency {p95:.3f}s < 10.0s")
    else:
        _fail(f"p95 total latency {p95}s not < 10.0s")
        all_ok = False
    if not all_ok:
        FAILURES.append("agentic gate block failed (see above)")


# ── 7. git status ────────────────────────────────────────────────────────────

def check_git_status():
    print("\n=== 7. GIT STATUS (expected M9 files only) ===")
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
        _ok(f"git status clean: {len(paths)} path(s), all expected M9 "
           "deliverables or pre-existing untracked files")
        for p in sorted(paths):
            tag = " (pre-existing untracked)" \
                if p in PREEXISTING_UNTRACKED else ""
            print(f"    - {p}{tag}")


def main():
    print("=" * 62)
    print("  MILESTONE 9 VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_eval_set()
    check_artifacts()
    check_runs()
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
