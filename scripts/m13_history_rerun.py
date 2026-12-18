# m13_history_rerun.py
"""Q1 follow-up: rerun the 15 multi_turn eval entries WITH history for
all three M13 configs, to check whether baseline/reranked were
disadvantaged (rag mode ignores entry['history'] in eval.py).

History injection for rag configs: the prior turns are prepended to the
question as a transcript block used for BOTH retrieval and the answer
prompt (the only mechanism available to the non-agentic pipeline).
Agentic config uses eval._seed_memory() exactly like the original run.

Outputs eval_v3_mt_history.json with per-config blocks.
Judge: gemini-3.1-flash-lite; generator: gemini-3.5-flash-lite.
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
from generation import prompt_template  # noqa: E402

EVAL_PATH = os.path.join(BASE_DIR, "eval_test_v3.json")
OUT_PATH = os.path.join(BASE_DIR, "eval_v3_mt_history.json")
GENERATOR = "gemini-3.5-flash-lite"
JUDGE = "gemini-3.1-flash-lite"
K = 12


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _info(m):
    print(f"[INFO] {_ascii(m)}", flush=True)


def history_block(entry):
    """Render entry['history'] as a transcript prefix for rag configs."""
    lines = []
    pending = None
    for h in entry.get("history") or []:
        if h.get("role") == "user":
            pending = str(h.get("content", ""))
        elif h.get("role") == "assistant" and pending is not None:
            lines.append(f"Student: {pending}")
            lines.append(f"Assistant: {str(h.get('content',''))}")
            pending = None
    if not lines:
        return ""
    return ("Conversation so far:\n" + "\n".join(lines)
            + "\n\nCurrent question: ")


def run_rag_config(entries, rel_map, fn_map, rerank, expansion, tag):
    config.RERANK_ENABLED = rerank
    config.EXPANSION_ENABLED = expansion
    config.TOP_K = 12
    config.ANSWER_CONTEXT_K = 12
    rows = []
    for i, entry in enumerate(entries, 1):
        qid = entry["id"]
        aug = history_block(entry) + entry["question"]
        results = rag_pipeline.hybrid_search(
            aug, k=K, mode=config.DEFAULT_SEARCH_MODE)
        ranked_books = []
        for rank, res in enumerate(results, 1):
            bid = eval_mod.chunk_book_id(res, res.get("doc_idx", -1),
                                         rel_map, fn_map)
            ranked_books.append({"rank": rank, "book_id": bid})
        expected = set(entry.get("expected_books") or [])
        hit12 = bool(expected & {b["book_id"] for b in ranked_books[:12]})
        gold = None
        src = entry.get("source") or {}
        if src.get("pdf_idx") is not None and expected:
            gold = int(src["pdf_idx"])
        page12 = None
        if gold is not None:
            page12 = any(
                eval_mod.chunk_book_id(res, res.get("doc_idx", -1),
                                       rel_map, fn_map) in expected
                and res.get("pdf_idx") == gold for res in results[:12])
        prompt = prompt_template.build_prompt(aug, results[:12])
        answer, backend, gen_model, _tok = \
            eval_mod.generate_answer_with_fallback(prompt, GENERATOR)
        verdict = eval_mod.judge_answer(
            entry, results[:12], answer, JUDGE,
            pipeline_refused=False)
        rows.append({
            "id": qid, "question": entry["question"],
            "augmented_query": aug,
            "hit_at_12": hit12, "page_hit_at_12": page12,
            "answer": answer, "backend_used": backend,
            "judge": verdict,
            "refusal_correct": (bool(verdict.get("refused")
                                     or verdict.get("disclosed_not_in_books"))
                                if entry.get("expect_refusal") else None),
        })
        _info(f"[{tag} {i}/{len(entries)}] {qid} hit12={int(bool(hit12))} "
              f"page12={page12} corr={(verdict.get('correctness'))} "
              f"backend={backend}")
    return rows


def run_agentic(entries):
    from agent.pipeline import AgentPipeline
    pipe = AgentPipeline()
    rows = []
    for i, entry in enumerate(entries, 1):
        a = eval_mod.run_agent_entry(pipe, entry)
        verdict = eval_mod.judge_answer(
            entry, a.get("sources") or a["results"][:12], a["answer"],
            JUDGE, pipeline_refused=bool(a.get("refused_pipeline")))
        expected = set(entry.get("expected_books") or [])
        rel_map, fn_map = _book_maps
        ranked = [{"rank": r_, "book_id": eval_mod.chunk_book_id(
            res, res.get("doc_idx", -1), rel_map, fn_map)}
            for r_, res in enumerate(a["results"], 1)]
        hit12 = bool(expected & {b["book_id"] for b in ranked[:12]})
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
                for res in a["results"][:12])
        rows.append({
            "id": entry["id"], "question": entry["question"],
            "hit_at_12": hit12,
            "page_hit_at_12": page12,
            "answer": a["answer"], "backend_used": a["backend_used"],
            "judge": verdict,
            "refusal_correct": (bool(verdict.get("refused")
                                     or verdict.get("disclosed_not_in_books"))
                                if entry.get("expect_refusal") else None),
            "llm_calls": a["llm_calls"], "latency_s": a["latency_s"],
        })
        _info(f"[agentic {i}/{len(entries)}] {entry['id']} "
              f"corr={verdict.get('correctness')} "
              f"backend={a['backend_used']}")
    return rows


_book_maps = (None, None)


def main():
    global _book_maps
    entries = [e for e in json.load(open(EVAL_PATH, encoding="utf-8"))
               if e.get("category") == "multi_turn"]
    _info(f"{len(entries)} multi_turn entries")
    _book_maps = eval_mod.load_book_maps()
    rel_map, fn_map = _book_maps

    _info("loading indices...")
    if not rag_pipeline.load_index_if_exists():
        raise SystemExit("no index")
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)

    # warm reranker once (used by reranked + agentic arms)
    try:
        import reranker
        reranker.warmup()
        _info("reranker warm")
    except Exception as exc:
        _info(f"reranker warm failed: {exc}")

    out = {"note": "multi_turn entries rerun WITH history for all "
                   "configs; rag configs received the transcript "
                   "prepended to query+prompt",
           "generator": GENERATOR, "judge": JUDGE, "k": K}
    out["baseline_hist"] = run_rag_config(entries, rel_map, fn_map,
                                        False, False, "baseline")
    out["reranked_hist"] = run_rag_config(entries, rel_map, fn_map,
                                        True, True, "reranked")
    out["agentic_hist"] = run_agentic(entries)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    _info(f"wrote {OUT_PATH}")
    for tag in ("baseline_hist", "reranked_hist", "agentic_hist"):
        rows = out[tag]
        corr = [ (r['judge'].get('correctness')) for r in rows]
        corr = [c for c in corr if c is not None]
        hits = [r['hit_at_12'] for r in rows]
        _info(f"{tag}: n={len(rows)} hit12={sum(hits)}/{len(hits)} "
              f"corr={sum(corr)}/{len(corr)}")


if __name__ == "__main__":
    main()
