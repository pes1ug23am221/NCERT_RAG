# dev_check_m11.py
"""Milestone 11 dev verification: run the key eval_test_v2.json queries
through the live AgentPipeline and confirm they pass cleanly.

Queries: v2-01 (profile chatter + salt bridge), v2-03 (Class 10+11
photosynthesis comparison), v2-28 (atmospheric refraction), v2-33 (mirror
formula arithmetic), v2-39 (typo), v2-40 (Hinglish).

A query PASSES when:
  - the pipeline returns without exception and a non-empty answer,
  - every ``required_keywords`` entry is found in the answer
    (same regex/substring rule as eval.check_required_keywords),
  - for non-refusal entries the answer is not the bare disclosure line,
  - the trace shows only gemini backends (no LM Studio contamination).

Writes dev_check_m11.json and prints an ASCII summary. Exits 0 when all
six pass, 1 otherwise.
"""

import json
import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

import eval as eval_mod  # noqa: E402
from agent.pipeline import AgentPipeline, DISCLOSURE_ANSWER  # noqa: E402

EVAL_PATH = os.path.join(BASE_DIR, "eval_test_v2.json")
OUT_PATH = os.path.join(BASE_DIR, "dev_check_m11.json")
TARGET_IDS = ["v2-01", "v2-03", "v2-28", "v2-33", "v2-39", "v2-40"]


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def check_entry(pipe, entry):
    mem = eval_mod._seed_memory(entry)
    t0 = time.time()
    out = pipe.ask(entry["question"], profile={}, memory=mem)
    latency = time.time() - t0
    answer = out.get("answer", "")
    trace = out.get("trace") or {}

    kw = eval_mod.check_required_keywords(entry, answer)
    keywords_ok = kw.get("keywords_ok")
    if keywords_ok is None:
        keywords_ok = True  # no required keywords -> vacuous pass

    disclosed_only = answer.strip() == DISCLOSURE_ANSWER.strip()
    refused = bool(out.get("refused"))
    expect_refusal = bool(entry.get("expect_refusal"))

    backends = [b for b in (trace.get("backend_used") or []) if b]
    all_gemini = bool(backends) and all(b == "gemini" for b in backends)

    checks = {
        "nonempty_answer": bool(answer.strip()),
        "keywords_ok": bool(keywords_ok),
        "not_bare_disclosure": not (refused and disclosed_only
                                    and not expect_refusal),
        "all_gemini": all_gemini,
    }
    passed = all(checks.values()) and not (
        expect_refusal and not (refused or disclosed_only))
    if expect_refusal:
        checks["disclosed_or_refused"] = bool(
            refused or eval_mod.detects_not_in_books_disclosure(answer))
        passed = all(checks.values())

    return {
        "id": entry.get("id"),
        "question": entry["question"],
        "passed": bool(passed),
        "checks": checks,
        "refused": refused,
        "latency_s": round(latency, 2),
        "path": trace.get("path"),
        "router_triggers": trace.get("router_triggers"),
        "query_cleanup": trace.get("query_cleanup"),
        "llm_calls": len(trace.get("llm_calls") or []),
        "backends": backends,
        "n_sources": len(out.get("sources") or []),
        "missing_keywords": kw.get("missing"),
        "answer": answer[:3000],
    }


def main():
    with open(EVAL_PATH, encoding="utf-8") as f:
        entries = {e["id"]: e for e in json.load(f)}
    missing = [i for i in TARGET_IDS if i not in entries]
    if missing:
        print(f"[FAIL] ids missing from eval set: {missing}")
        sys.exit(1)

    print("loading indices...", flush=True)
    import rag_pipeline
    if not rag_pipeline.load_index_if_exists():
        raise SystemExit("no index")
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)

    pipe = AgentPipeline()
    rows = []
    for qid in TARGET_IDS:
        print(f"\n=== {qid} ===", flush=True)
        try:
            row = check_entry(pipe, entries[qid])
        except Exception as exc:  # noqa: BLE001
            row = {"id": qid, "passed": False,
                   "error": f"{type(exc).__name__}: {exc}"[:300]}
        rows.append(row)
        status = "PASS" if row.get("passed") else "FAIL"
        print(f"[{status}] {qid} path={row.get('path')} "
              f"triggers={row.get('router_triggers')} "
              f"calls={row.get('llm_calls')} lat={row.get('latency_s')}s "
              f"checks={row.get('checks')}", flush=True)
        cleanup = row.get("query_cleanup") or {}
        if cleanup.get("changed"):
            print(f"    cleanup: {cleanup.get('original')!r} -> "
                  f"{cleanup.get('search_query')!r}", flush=True)
        ans = (row.get("answer") or "").replace("\n", " ")
        print(f"    answer: {_ascii(ans[:220])}", flush=True)

    n_pass = sum(1 for r in rows if r.get("passed"))
    out = {"targets": TARGET_IDS, "n_pass": n_pass, "n_total": len(rows),
           "all_passed": n_pass == len(rows), "per_query": rows}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n{n_pass}/{len(rows)} dev queries passed -> {OUT_PATH}")
    sys.exit(0 if out["all_passed"] else 1)


if __name__ == "__main__":
    main()
