# m17_dev_ablations.py
"""Milestone 17 retrieval ablations on DEV set (eval_test_v2.json, 47 queries).

NEVER touches eval_test_v3.json or eval_test_v3.1.json.

Compares retrieval configs (Hit@12 book, Page Hit@12 exact / +/-1 / +/-3):
  A. reranked_k12        - direct hybrid_search(k=12), no cleanup, no filters
  B. agent_default_k24   - AgentPipeline cleanup + router filters, k=24
  C. agent_filters_off   - cleanup ON, router filters OFF, k=24
  D. agent_cleanup_off   - cleanup OFF, router filters ON, k=24
  E. agent_k12           - cleanup ON, router filters ON, k=12

Writes m17_dev_ablations.json. ASCII-only output with progress meter.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import eval as eval_mod  # noqa: E402
import rag_pipeline  # noqa: E402
from agent import pipeline as pipe_mod  # noqa: E402
from agent import router as router_mod  # noqa: E402

DEV_PATH = "eval_test_v2.json"
OUT_PATH = "m17_dev_ablations.json"


def _bar(i, n, width=20):
    f = int(width * i / max(n, 1))
    return "[" + "#" * f + "-" * (width - f) + "]"


def _score_results(entry, results, rel_map, fn_map):
    expected = set(entry.get("expected_books") or [])
    src = entry.get("source") or {}
    gold = set(int(p) for p in src["pdf_idx_set"]) if src.get("pdf_idx_set") else (
        {int(src["pdf_idx"])} if src.get("pdf_idx") is not None else set())
    top12 = results[:12]
    bids12 = [eval_mod.chunk_book_id(r, r.get("doc_idx", -1), rel_map, fn_map)
              for r in top12]
    book_hit = bool(expected & set(bids12)) if expected else None
    if not gold or not expected:
        return book_hit, None, None, None
    def ph(w):
        for r, b in zip(top12, bids12):
            rp = r.get("pdf_idx")
            if b in expected and rp is not None:
                if any(abs(int(rp) - gp) <= w for gp in gold):
                    return True
        return False
    return book_hit, ph(0), ph(1), ph(3)


def _agg(rows, idx):
    vals = [r[idx] for r in rows if r[idx] is not None]
    return round(sum(1 for v in vals if v) / len(vals), 4) if vals else None


def main():
    entries = json.load(open(DEV_PATH, encoding="utf-8"))
    rel_map, fn_map = eval_mod.load_book_maps()
    config.RERANK_ENABLED = True
    config.EXPANSION_ENABLED = True
    rag_pipeline.load_index_if_exists()
    import reranker
    reranker.warmup()

    # Precompute cleaned query + routed standalone/filters once per dev entry
    # so all ablations share identical LLM calls and run fast!
    print(f"[PREP] Precomputing cleanup + route for {len(entries)} dev queries...",
          flush=True)
    meta = []
    t0 = time.time()
    for i, e in enumerate(entries, start=1):
        q = e["question"]
        mem = eval_mod._seed_memory(e)
        cleaned = router_mod.cleanup_search_query(q)
        triggers = pipe_mod._router_triggers(q, mem)
        if triggers:
            ro = router_mod.route(q, memory=mem, profile={})
            standalone = list(ro.get("standalone_queries") or [cleaned])
            filters = pipe_mod.build_filters(ro, {}, grade_scope=ro.get("grade_scope") or "same")
        else:
            standalone = [cleaned]
            filters = {}
        meta.append({"entry": e, "q": q, "cleaned": cleaned,
                     "triggers": triggers, "standalone": standalone,
                     "filters": filters})
        if i % 10 == 0 or i == len(entries):
            el = time.time() - t0
            eta = el * (len(entries) - i) / i
            print(f"  {_bar(i, len(entries))} {i}/{len(entries)} "
                  f"elapsed={el:.0f}s eta={eta:.0f}s", flush=True)

    arms = [
        ("reranked_k12",      dict(use_cleanup=False, use_filters=False, use_route=False, k=12)),
        ("agent_default_k24", dict(use_cleanup=True,  use_filters=True,  use_route=True,  k=24)),
        ("agent_filters_off", dict(use_cleanup=True,  use_filters=False, use_route=True,  k=24)),
        ("agent_cleanup_off", dict(use_cleanup=False, use_filters=True,  use_route=True,  k=24)),
        ("agent_k12",         dict(use_cleanup=True,  use_filters=True,  use_route=True,  k=12)),
    ]

    summary = {}
    for name, cfg in arms:
        rows = []
        t1 = time.time()
        for m in meta:
            e = m["entry"]
            if e.get("expect_refusal"):
                continue
            qs = (m["standalone"] if cfg["use_route"]
                  else ([m["cleaned"]] if cfg["use_cleanup"] else [m["q"]]))
            if cfg["use_route"] and not cfg["use_cleanup"] and not m["triggers"]:
                qs = [m["q"]]
            per_q = []
            for sq in qs:
                flt = (pipe_mod._filters_for_query(m["filters"], sq)
                       if cfg["use_filters"] else None)
                sq_s = pipe_mod._scope_stripped_query(sq) if cfg["use_route"] else sq
                res = rag_pipeline.hybrid_search(
                    sq_s, k=cfg["k"], mode=config.DEFAULT_SEARCH_MODE,
                    filters=flt or None)
                per_q.append(res)
            merged = (pipe_mod._merge_balanced(per_q, 12)
                      if len(per_q) > 1 else per_q[0][:12])
            rows.append(_score_results(e, merged, rel_map, fn_map))
        s = {
            "n_scored": len(rows),
            "hit_at_12_book": _agg(rows, 0),
            "page_hit_at_12_exact": _agg(rows, 1),
            "page_hit_at_12_w1": _agg(rows, 2),
            "page_hit_at_12_w3": _agg(rows, 3),
            "seconds": round(time.time() - t1, 1),
        }
        summary[name] = s
        print(f"  {name:20s} book@12={s['hit_at_12_book']:.4f}  "
              f"exact={s['page_hit_at_12_exact']:.4f}  "
              f"w1={s['page_hit_at_12_w1']:.4f}  "
              f"w3={s['page_hit_at_12_w3']:.4f}  ({s['seconds']:.1f}s)",
              flush=True)

    json.dump({"eval_file": DEV_PATH, "arms": summary},
              open(OUT_PATH, "w", encoding="utf-8"), indent=2)
    print(f"[ OK ] wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
