# tune_m11_ab.py
"""Milestone 11 A/B: RRF top-12 (rerank OFF) vs TinyBERT ordering (top-12)
on the FROZEN dev set eval_test_v2.json.

Retrieval-only comparison (same methodology as scripts/tune_m3.py): for
each of the two configs it runs rag_pipeline.hybrid_search(k=12) and
scores book-level Hit@12 and page-level Hit@12 exactly the way eval.py
does. The winner is the config with the higher page Hit@12, tie-broken
by book Hit@12 then retrieval latency. The result is written to
eval_m11_ab.json; the coordinator gate reads the winner from there.

Usage:
    .venv/Scripts/python.exe scripts/tune_m11_ab.py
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
import eval as eval_mod  # noqa: E402

EVAL_PATH = os.path.join(BASE_DIR, "eval_test_v2.json")
OUT_PATH = os.path.join(BASE_DIR, "eval_m11_ab.json")
K = 12  # Milestone-11 generous context depth


def score_config(entries, rel_map, fn_map, tag):
    per = []
    t_all = []
    for entry in entries:
        q = entry["question"]
        expected = set(entry.get("expected_books") or [])
        t0 = time.time()
        results = rag_pipeline.hybrid_search(q, k=K,
                                             mode=config.DEFAULT_SEARCH_MODE)
        dt = time.time() - t0
        t_all.append(dt)
        ranked_books = []
        for rank, res in enumerate(results, start=1):
            bid = eval_mod.chunk_book_id(res, res.get("doc_idx", -1),
                                         rel_map, fn_map)
            ranked_books.append(bid)
        hit12 = bool(expected & set(ranked_books[:K]))
        gold = None
        src = entry.get("source") or {}
        if src.get("pdf_idx") is not None and expected:
            gold = int(src["pdf_idx"])
        page12 = None
        if gold is not None:
            page12 = any(
                eval_mod.chunk_book_id(res, res.get("doc_idx", -1),
                                       rel_map, fn_map) in expected
                and res.get("pdf_idx") == gold
                for res in results[:K])
        per.append({"id": entry.get("id"), "hit12": hit12,
                    "page12": page12, "cat": entry.get("category", "")})
    scored = [p for p in per if p["page12"] is not None]

    def agg(key, subset):
        vals = [p[key] for p in subset if p[key] is not None]
        return sum(vals) / len(vals) if vals else None

    ts = sorted(t_all)
    return {
        "tag": tag,
        "book_hit12": agg("hit12", per),
        "page_hit12": agg("page12", scored),
        "n_page": len(scored),
        "ret_p50": ts[len(ts) // 2] if ts else None,
        "ret_p95": ts[int(len(ts) * 0.95) - 1] if ts else None,
        "per_query": per,
    }


def main():
    with open(EVAL_PATH, encoding="utf-8") as f:
        entries = json.load(f)

    print("loading indices...", flush=True)
    if not rag_pipeline.load_index_if_exists():
        raise SystemExit("no index")
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    rel_map, fn_map = eval_mod.load_book_maps()

    # Arm A: pure RRF top-12, no cross-encoder.
    config.RERANK_ENABLED = False
    arm_rrf = score_config(entries, rel_map, fn_map,
                           "rrf_top12_no_reranker")
    print(f"RRF top-12:   book12={arm_rrf['book_hit12']:.3f} "
          f"page12={arm_rrf['page_hit12']:.3f} "
          f"p95={arm_rrf['ret_p95']:.2f}s", flush=True)

    # Arm B: TinyBERT cross-encoder ordering + page expansion, top-12.
    config.RERANK_ENABLED = True
    try:
        import reranker
        reranker.warmup()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] reranker unavailable ({exc}); arm B = RRF", flush=True)
    arm_tiny = score_config(entries, rel_map, fn_map,
                            "tinybert_top12_reranked")
    print(f"TinyBERT top-12: book12={arm_tiny['book_hit12']:.3f} "
          f"page12={arm_tiny['page_hit12']:.3f} "
          f"p95={arm_tiny['ret_p95']:.2f}s", flush=True)

    def key(s):
        return ((s["page_hit12"] if s["page_hit12"] is not None else -1),
                (s["book_hit12"] if s["book_hit12"] is not None else -1),
                -(s["ret_p95"] or 9))

    winner = "tinybert_top12_reranked" if key(arm_tiny) > key(arm_rrf) \
        else "rrf_top12_no_reranker"
    out = {
        "eval_file": "eval_test_v2.json",
        "k": K,
        "arms": {"rrf_top12_no_reranker": arm_rrf,
                 "tinybert_top12_reranked": arm_tiny},
        "winner": winner,
        "rerank_enabled_default": bool(config.RERANK_ENABLED),
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nWINNER: {winner}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
