# m13_gate_sim.py
"""Q10: simulate a gated hybrid - AgentPipeline only on queries with
(history OR cleanup-changed OR numeric content), reranked pipeline on
the rest - using stored M13 per-query results.

Cleanup-changed is recomputed live via agent.router.cleanup_search_query
(one small temp-0 structured call per query). Numeric = digit or
number-word present in the question. History = entry['history'] non-empty.

Outputs gate_sim.json + prints the simulated correctness / p50 latency /
calls-per-query.
"""

import json
import os
import re
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

NUM_RE = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|"
                    r"ten|eleven|twelve|half|quarter)\b", re.I)


def percentile(xs, pct):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def main():
    entries = json.load(open("eval_test_v3.json", encoding="utf-8"))
    ag = {r["id"]: r for r in json.load(
        open("eval_v3_agentic.json", encoding="utf-8"))["per_query"]}
    rr = {r["id"]: r for r in json.load(
        open("eval_v3_reranked.json", encoding="utf-8"))["per_query"]}

    from agent import router as router_mod

    cleanup = {}
    for i, e in enumerate(entries, 1):
        q = e["question"]
        try:
            cleaned = router_mod.cleanup_search_query(q)
        except Exception:
            cleaned = q.strip()
        cleanup[e["id"]] = {"original": q, "search_query": cleaned,
                            "changed": cleaned != q.strip()}
        if i % 25 == 0:
            print(f"[cleanup {i}/150]", flush=True)

    gated, plain = [], []
    for e in entries:
        qid = e["id"]
        has_hist = bool(e.get("history"))
        changed = cleanup[qid]["changed"]
        numeric = bool(NUM_RE.search(e["question"]))
        is_gated = has_hist or changed or numeric
        (gated if is_gated else plain).append(qid)
        e["_gate"] = {"history": has_hist, "cleanup_changed": changed,
                      "numeric": numeric, "gated": is_gated}

    n_hist = sum(1 for e in entries if e["_gate"]["history"])
    n_chg = sum(1 for e in entries if e["_gate"]["cleanup_changed"])
    n_num = sum(1 for e in entries if e["_gate"]["numeric"])
    n_gate = len(gated)
    print(f"history={n_hist} cleanup_changed={n_chg} numeric={n_num} "
          f"-> gated={n_gate} plain={len(plain)}")

    # correctness: agentic verdict on gated, reranked on plain
    corr_pairs = []
    lat = []
    calls = []
    detail = []
    for e in entries:
        qid = e["id"]
        src = ag[qid] if e["_gate"]["gated"] else rr[qid]
        tag = "agentic" if e["_gate"]["gated"] else "reranked"
        c = (src.get("judge") or {}).get("correctness")
        if not e.get("expect_refusal") and c is not None:
            corr_pairs.append(bool(c))
        lat.append(src.get("latency_s"))
        calls.append(src.get("llm_calls") if tag == "agentic" else 1.0)
        detail.append({"id": qid, "used": tag, "gate": e["_gate"],
                       "correctness": c,
                       "latency_s": src.get("latency_s"),
                       "llm_calls": calls[-1]})

    out = {
        "counts": {"history": n_hist, "cleanup_changed": n_chg,
                   "numeric": n_num, "gated": n_gate, "plain": len(plain)},
        "correctness_mean": (sum(corr_pairs) / len(corr_pairs)
                             if corr_pairs else None),
        "n_correctness": len(corr_pairs),
        "latency_p50": percentile(lat, 50),
        "latency_p95": percentile(lat, 95),
        "llm_calls_mean": (sum(calls) / len(calls) if calls else None),
        "cleanup": cleanup,
        "per_query": detail,
    }
    with open("gate_sim.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in
                      ("counts", "correctness_mean", "n_correctness",
                       "latency_p50", "latency_p95", "llm_calls_mean")},
                     indent=2))
    # breakdown of gate triggers among gated
    trig = {"history_only": 0, "cleanup_only": 0, "numeric_only": 0,
            "multi": 0}
    for e in entries:
        g = e["_gate"]
        if not g["gated"]:
            continue
        k = sum([g["history"], g["cleanup_changed"], g["numeric"]])
        trig["multi" if k > 1 else
             ("history_only" if g["history"] else
              "cleanup_only" if g["cleanup_changed"] else "numeric_only")] += 1
    print("trigger breakdown:", trig)


if __name__ == "__main__":
    main()
