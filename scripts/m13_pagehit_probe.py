# m13_pagehit_probe.py
# Q4 probe: for queries where reranked page-Hit@12=True but agentic=False,
# re-run AgentPipeline and record whether the gold pdf_idx appeared in
# `retrieved` (merged) vs `sources` (the 12-page context actually fed to
# the generator), to see if balanced sub-query slots pushed it out.

import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

IDS = ["v3-012", "v3-052", "v3-062", "v3-075", "v3-082",
       "v3-087", "v3-095", "v3-102", "v3-125", "v3-129"]


def main():
    ev = {e["id"]: e for e in
          json.load(open("eval_test_v3.json", encoding="utf-8"))}
    ag = {r["id"]: r for r in
          json.load(open("eval_v3_agentic.json", encoding="utf-8"))["per_query"]}

    import rag_pipeline
    if not rag_pipeline.load_index_if_exists():
        raise SystemExit("no index")
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    import eval as eval_mod
    from agent.pipeline import AgentPipeline

    pipe = AgentPipeline()
    out_rows = []
    for qid in IDS:
        entry = ev[qid]
        mem = eval_mod._seed_memory(entry)
        res = pipe.ask(entry["question"], profile={}, memory=mem)
        gold = (entry.get("source") or {}).get("pdf_idx")
        exp = set(entry.get("expected_books") or [])
        rel_map, fn_map = eval_mod.load_book_maps()

        def info(lst):
            rows = []
            for i, c in enumerate(lst):
                bid = eval_mod.chunk_book_id(
                    c, c.get("doc_idx", -1), rel_map, fn_map)
                rows.append({"i": i, "book_id": bid,
                             "pdf_idx": c.get("pdf_idx"),
                             "printed": c.get("printed_label")})
            return rows

        retrieved = info(list(res.get("retrieved") or []))
        sources = info(list(res.get("sources") or []))
        gold_in_ret = [r for r in retrieved
                       if r["pdf_idx"] == gold and r["book_id"] in exp]
        gold_in_src = [r for r in sources
                       if r["pdf_idx"] == gold and r["book_id"] in exp]
        trace = res.get("trace") or {}
        row = {
            "id": qid, "question": entry["question"][:120],
            "gold_pdf_idx": gold, "expected_books": sorted(exp),
            "router_output": trace.get("router_output"),
            "n_subqueries": len((trace.get("router_output") or {})
                                .get("standalone_queries") or []),
            "gold_in_retrieved": bool(gold_in_ret),
            "gold_in_sources": bool(gold_in_src),
            "retrieved": retrieved[:30],
            "sources": sources,
            "stored_page_hit12": (ag[qid].get("page_hit_at_12")),
        }
        out_rows.append(row)
        print(f"{qid}: gold={gold} in_retrieved={row['gold_in_retrieved']} "
              f"in_sources={row['gold_in_sources']} "
              f"n_src={len(sources)} subq={row['n_subqueries']}", flush=True)

    with open("m13_pagehit_probe.json", "w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)
    print("wrote m13_pagehit_probe.json")


if __name__ == "__main__":
    main()
