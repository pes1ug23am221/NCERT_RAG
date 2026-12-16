# tune_m3.py
"""Milestone-3 parameter sweep on eval_tune.json (NEVER eval_test.json).

Retrieval-only: computes book-level and page-level Hit@5/Hit@10 exactly the
way eval.py does, but skips answer generation/judging so many parameter
combinations can be compared quickly. The cross-encoder is loaded once per
process; config values are overridden between runs.

Usage:
    .venv/Scripts/python.exe scripts/tune_m3.py
"""

import itertools
import json
import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

import config  # noqa: E402
import rag_pipeline  # noqa: E402
import eval as eval_mod  # noqa: E402  (reuse book/page hit logic)

EVAL_PATH = os.path.join(BASE_DIR, "eval_tune.json")
K = 10  # matches eval.py EVAL_RETRIEVAL_K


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
        hit5 = bool(expected & set(ranked_books[:5]))
        hit10 = bool(expected & set(ranked_books[:10]))
        gold = None
        src = entry.get("source") or {}
        if src.get("pdf_idx") is not None and expected:
            gold = int(src["pdf_idx"])
        page5 = page10 = None
        if gold is not None:
            page5 = any(
                eval_mod.chunk_book_id(res, res.get("doc_idx", -1),
                                       rel_map, fn_map) in expected
                and res.get("pdf_idx") == gold
                for res in results[:5])
            page10 = any(
                eval_mod.chunk_book_id(res, res.get("doc_idx", -1),
                                       rel_map, fn_map) in expected
                and res.get("pdf_idx") == gold
                for res in results[:10])
        per.append({"id": entry.get("id"), "hit5": hit5, "hit10": hit10,
                    "page5": page5, "page10": page10,
                    "n_res": len(results), "cat": entry.get("category", "")})
    scored = [p for p in per if p["page5"] is not None]
    def agg(key, subset):
        vals = [p[key] for p in subset if p[key] is not None]
        return sum(vals) / len(vals) if vals else None
    summary = {
        "tag": tag,
        "book_hit5": agg("hit5", per),
        "book_hit10": agg("hit10", per),
        "page_hit5": agg("page5", scored),
        "page_hit10": agg("page10", scored),
        "n_page": len(scored),
        "ret_p50": sorted(t_all)[len(t_all) // 2] if t_all else None,
        "ret_p95": sorted(t_all)[int(len(t_all) * 0.95) - 1] if t_all else None,
        "ret_max": max(t_all) if t_all else None,
    }
    return summary, per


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

    # warm the cross-encoder once
    import reranker
    reranker.warmup()

    # baseline: rerank disabled (pure M2 RRF behaviour)
    config.RERANK_ENABLED = False
    summary, per = score_config(entries, rel_map, fn_map, "baseline_rerank_off")
    print(f"baseline: book5={summary['book_hit5']:.3f} "
          f"page5={summary['page_hit5']} page10={summary['page_hit10']} "
          f"ret_p95={summary['ret_p95']:.2f}s", flush=True)
    config.RERANK_ENABLED = True
    baseline_summary = summary

    grid = []
    for cand, keep, window in itertools.product(
            [20, 30], [5, 8], [1, 2]):
        grid.append({"RERANK_CANDIDATES": cand,
                     "RERANK_KEEP_CHUNKS": keep,
                     "EXPANSION_PAGE_WINDOW": window})

    results = [baseline_summary]
    for g in grid:
        for key, val in g.items():
            setattr(config, key, val)
        tag = f"cand={g['RERANK_CANDIDATES']} keep={g['RERANK_KEEP_CHUNKS']} win={g['EXPANSION_PAGE_WINDOW']}"
        t0 = time.time()
        summary, per = score_config(entries, rel_map, fn_map, tag)
        results.append(summary)
        misses = [p["id"] for p in per
                  if p["page5"] is False or (p["page5"] is None and not p["hit5"])]
        print(f"{tag}: book5={summary['book_hit5']:.3f} "
              f"page5={summary['page_hit5']} page10={summary['page_hit10']} "
              f"ret_p95={summary['ret_p95']:.2f}s misses={misses}",
              flush=True)

    print("\n=== TUNE SUMMARY (eval_tune.json, retrieval-only) ===")
    print(json.dumps(results, indent=2))
    best = max(results, key=lambda r: (
        (r["page_hit5"] if r["page_hit5"] is not None else 0),
        (r["book_hit5"] or 0), -(r["ret_p95"] or 9)))
    print("BEST:", json.dumps(best))


if __name__ == "__main__":
    main()
