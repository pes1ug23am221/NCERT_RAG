# tune_m8.py
"""Milestone-8 pooled-gating calibration on eval_tune_v2.json ONLY.

For every eval_tune_v2 entry, runs unfiltered ``rag_pipeline.hybrid_search``
(rerank + page expansion enabled) on the raw question and records the
POOLED reranker evidence the M8 gate consumes:

    pooled_max    = max rerank_score over all retrieved chunks
    pooled_top5   = mean of the top-5 rerank_scores

Because the tune set is scored retrieval-only (no Gemini router), each
question is treated as a single sub-query; pooled evidence across
sub-queries reduces to pooled evidence across results, which is exactly
what the M8 gate computes after merging per-sub-query result lists.

An ROC curve is then computed on ``pooled_max`` (label = NOT
expect_refusal) and ``ACCEPT_THRESHOLD`` / ``REJECT_THRESHOLD`` are chosen:

    ACCEPT  = threshold maximising Youden's J = TPR - FPR
              (tie-break: higher TPR, then lower FPR)
    REJECT  = just below the lowest-scoring answerable query, so no
              in-corpus question falls into the refuse band; the
              borderline band is [REJECT, ACCEPT).

Outputs:
    eval_tune_m8_scores.json  - per-query pooled scores
    tuning_roc_m8.md          - ROC table + chosen thresholds

NEVER touches eval_test.json / eval_test_v2.json.

Usage:
    .venv/Scripts/python.exe scripts/tune_m8.py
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

EVAL_PATH = os.path.join(BASE_DIR, "eval_tune_v2.json")
SCORES_PATH = os.path.join(BASE_DIR, "eval_tune_m8_scores.json")
REPORT_PATH = os.path.join(BASE_DIR, "tuning_roc_m8.md")
K = int(getattr(config, "AGENT_RETRIEVAL_K", 10))
TOP_K_POOL = 5
REJECT_MARGIN = 0.10  # reject sits this far below the weakest answerable


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _score(res):
    for key in ("rerank_score", "score"):
        v = res.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


def _pooled(results, top_k=TOP_K_POOL):
    """Mirror of agent.pipeline._pooled_evidence for a single result list."""
    scores = sorted((_score(r) for r in results), reverse=True)
    top = scores[:top_k]
    return {
        "max": round(scores[0], 4) if scores else None,
        "topk_mean": round(sum(top) / len(top), 4) if top else None,
        "n_results": len(scores),
    }


def collect_scores():
    with open(EVAL_PATH, encoding="utf-8") as f:
        entries = json.load(f)

    if not rag_pipeline.load_index_if_exists():
        raise RuntimeError("Indices not found; cannot calibrate.")
    # Pin the loaded FAISS index onto the package (same workaround as
    # eval.py) so hybrid_search does not reload 95MB per query.
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    if getattr(config, "RERANK_ENABLED", False):
        import reranker
        reranker.warmup()
        print("[INFO] reranker warm-loaded", flush=True)

    rows = []
    for e in entries:
        q = e["question"]
        t0 = time.time()
        try:
            results = rag_pipeline.hybrid_search(
                q, k=K, mode=config.DEFAULT_SEARCH_MODE)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERR] {e['id']}: {exc}", flush=True)
            continue
        dt = time.time() - t0
        p = _pooled(results)
        rows.append({
            "id": e["id"],
            "category": e.get("category"),
            "expect_refusal": bool(e.get("expect_refusal")),
            "pooled_max": p["max"],
            "pooled_top5_mean": p["topk_mean"],
            "n_results": p["n_results"],
            "latency_s": round(dt, 2),
        })
        print(f"{e['id']:>4} refuse={int(bool(e.get('expect_refusal')))} "
              f"max={p['max']} top5={p['topk_mean']} "
              f"n={p['n_results']} {dt:.1f}s  {_ascii(q)[:60]}", flush=True)

    with open(SCORES_PATH, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
    print(f"wrote {SCORES_PATH}")
    return rows


def roc_points(rows, key="pooled_max"):
    """ROC sweep over pooled_max. y=1 means 'answerable' (not refusal)."""
    pts = [(r[key], 0 if r["expect_refusal"] else 1) for r in rows
           if r.get(key) is not None]
    pos = [s for s, y in pts if y == 1]
    neg = [s for s, y in pts if y == 0]
    n_pos, n_neg = len(pos), len(neg)

    thresholds = sorted({s for s, _ in pts}, reverse=True)
    # also probe just above the max so TPR=FPR=0 is representable
    sweep = ([max(thresholds) + 1e-6] if thresholds else []) + thresholds
    out = []
    for t in sweep:
        tp = sum(1 for s in pos if s >= t)
        fp = sum(1 for s in neg if s >= t)
        tpr = tp / n_pos if n_pos else 0.0
        fpr = fp / n_neg if n_neg else 0.0
        out.append({"threshold": round(t, 4), "tp": tp, "fp": fp,
                    "fn": n_pos - tp, "tn": n_neg - fp,
                    "tpr": round(tpr, 4), "fpr": round(fpr, 4),
                    "j": round(tpr - fpr, 4)})
    return out, n_pos, n_neg


def choose_thresholds(roc):
    # ACCEPT: max Youden J; tie-break higher TPR then lower FPR.
    best = max(roc, key=lambda r: (r["j"], r["tpr"], -r["fpr"]))
    accept = best["threshold"]
    return accept, best


def main():
    rows = collect_scores()
    roc, n_pos, n_neg = roc_points(rows)

    pos_scores = sorted(r["pooled_max"] for r in rows
                        if not r["expect_refusal"]
                        and r.get("pooled_max") is not None)
    neg_scores = sorted(r["pooled_max"] for r in rows
                        if r["expect_refusal"]
                        and r.get("pooled_max") is not None)

    accept, best = choose_thresholds(roc)
    # REJECT: highest sweep point that still accepts EVERY answerable query
    # (TPR == 1.0), pulled down by a safety margin.
    full_tpr = [r for r in roc if r["tpr"] >= 1.0]
    if full_tpr:
        reject_raw = max(r["threshold"] for r in full_tpr)
    else:
        reject_raw = (min(pos_scores) if pos_scores else accept) - REJECT_MARGIN
    reject = round(reject_raw - REJECT_MARGIN, 4)
    if reject >= accept:
        reject = round(accept - 0.5, 4)

    lines = []
    w = lines.append
    w("# Milestone 8 - Pooled-Gating ROC Calibration (eval_tune_v2.json)")
    w("")
    w("Tune set: `eval_tune_v2.json` (35 queries: 20 carried over from "
      "`eval_tune.json` + 15 new cross-grade / cross-subject / multi-part "
      "queries; NO Maths; `eval_test.json` untouched).")
    w("")
    w("Evidence score: pooled max reranker (`rerank_score`) across all "
      "retrieved chunks for the raw question (single sub-query proxy; the "
      "pipeline pools identically across router sub-queries).")
    w("")
    w(f"- answerable queries (label=accept): {n_pos}")
    w(f"- refusal queries  (label=reject): {n_neg}")
    w("")
    w("## Score distributions")
    w("")
    w("| group | n | min | max | scores |")
    w("|---|---|---|---|---|")
    w(f"| answerable | {len(pos_scores)} | "
      f"{min(pos_scores) if pos_scores else '-'} | "
      f"{max(pos_scores) if pos_scores else '-'} | "
      f"{', '.join(f'{s:.3f}' for s in pos_scores)} |")
    w(f"| refusal | {len(neg_scores)} | "
      f"{min(neg_scores) if neg_scores else '-'} | "
      f"{max(neg_scores) if neg_scores else '-'} | "
      f"{', '.join(f'{s:.3f}' for s in neg_scores)} |")
    w("")
    w("## ROC sweep (pooled_max)")
    w("")
    w("| threshold | TP | FP | FN | TN | TPR | FPR | Youden J |")
    w("|---|---|---|---|---|---|---|---|")
    for r in roc:
        w(f"| {r['threshold']} | {r['tp']} | {r['fp']} | {r['fn']} | "
          f"{r['tn']} | {r['tpr']} | {r['fpr']} | {r['j']} |")
    w("")
    w("## Chosen thresholds")
    w("")
    w(f"- **ACCEPT_THRESHOLD = {accept}** "
      f"(Youden J = {best['j']}, TPR = {best['tpr']}, FPR = {best['fpr']})")
    w(f"- **REJECT_THRESHOLD = {reject}** "
      "(below the weakest answerable pooled score minus a "
      f"{REJECT_MARGIN} safety margin; every answerable query scores "
      ">= REJECT)")
    w(f"- **borderline band = [{reject}, {accept})** -> a single Gemini "
      "sufficiency check decides accept vs refuse")
    w("")
    w("## Per-query pooled scores")
    w("")
    w("| id | category | expect_refusal | pooled_max | pooled_top5 |")
    w("|---|---|---|---|---|")
    for r in rows:
        w(f"| {r['id']} | {r['category']} | {r['expect_refusal']} | "
          f"{r['pooled_max']} | {r['pooled_top5_mean']} |")
    w("")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {REPORT_PATH}")
    print(f"ACCEPT_THRESHOLD={accept} REJECT_THRESHOLD={reject}")


if __name__ == "__main__":
    main()
