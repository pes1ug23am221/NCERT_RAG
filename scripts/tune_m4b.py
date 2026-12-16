# tune_m4b.py
"""Milestone-4b sufficiency-threshold tuning on eval_tune.json ONLY.

Runs unfiltered hybrid_search (rerank + page expansion enabled) for every
eval_tune query and prints the top reranker score per query, split by
expect_refusal, so a threshold separating covered from uncovered questions
can be chosen. NEVER touches eval_test.json.

Usage:
    .venv/Scripts/python.exe scripts/tune_m4b.py
"""

import json
import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

import config  # noqa: E402
import rag_pipeline  # noqa: E402

EVAL_PATH = os.path.join(BASE_DIR, "eval_tune.json")
K = int(getattr(config, "AGENT_RETRIEVAL_K", 10))


def _score(res):
    for key in ("rerank_score", "score"):
        v = res.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


def main():
    with open(EVAL_PATH, encoding="utf-8") as f:
        entries = json.load(f)

    rows = []
    for e in entries:
        q = e["question"]
        t0 = time.time()
        try:
            results = rag_pipeline.hybrid_search(q, k=K,
                                                 mode=config.DEFAULT_SEARCH_MODE)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERR] {e['id']}: {exc}")
            continue
        dt = time.time() - t0
        scores = sorted((_score(r) for r in results), reverse=True)
        top = scores[0] if scores else 0.0
        top5 = scores[:5]
        rows.append({
            "id": e["id"],
            "category": e.get("category"),
            "expect_refusal": bool(e.get("expect_refusal")),
            "top_score": round(top, 4),
            "top5_mean": round(sum(top5) / len(top5), 4) if top5 else 0.0,
            "n_results": len(results),
            "latency_s": round(dt, 2),
        })
        print(f"{e['id']:>4} refuse={int(bool(e.get('expect_refusal')))} "
              f"top={top:.4f} top5mean={rows[-1]['top5_mean']:.4f} "
              f"n={len(results)} {dt:.1f}s  {q[:60]}", flush=True)

    covered = [r["top_score"] for r in rows if not r["expect_refusal"]]
    refused = [r["top_score"] for r in rows if r["expect_refusal"]]
    print("\n=== SUMMARY ===")
    print(f"covered (expect_refusal=False): n={len(covered)} "
          f"min={min(covered) if covered else None} "
          f"scores={sorted(round(s,3) for s in covered)}")
    print(f"refused (expect_refusal=True):  n={len(refused)} "
          f"max={max(refused) if refused else None} "
          f"scores={sorted(round(s,3) for s in refused)}")

    out = os.path.join(BASE_DIR, "eval_tune_m4b_thresholds.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
