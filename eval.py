# eval.py
"""Milestone 1/2 evaluation harness: book-level + page-level retrieval
and answer quality.

Measures, per query in an eval JSON file:
  - Book-level Hit@5 / Hit@10
  - Page-level Hit@5 / Hit@10 (M2+: only for entries with ``source.pdf_idx``;
    a hit requires the expected book AND the chunk's start page == gold
    ``pdf_idx``)
  - Answer faithfulness & correctness, scored by a SEPARATE judge model
  - Refusal accuracy for out-of-scope queries
  - Latency p50 / p95 (retrieval + answer generation)
  - backend_used per query ("gemini" vs "lm_studio_fallback")

IMPORTANT (M1 override): answer generation uses Gemini via
gemini_client.py (custom payloads through _get_pool()/KeyPool/MODELS) --
NOT qwen/qwen3-4b and NOT gemini_harness.call_gemini(). The judge is a
DIFFERENT model from MODELS, fixed for all milestones.

rag_pipeline.py, faiss_store/ and bm25_search/ are used read-only.
All print() output is ASCII-only (Windows cp1252 safety).

Usage:
    python eval.py --eval eval_test.json --out eval_baseline.json
    python eval.py --eval eval_tune.json --out eval_tune_scores.json --limit 5
"""

import argparse
import json
import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import rag_pipeline  # noqa: E402
import gemini_client  # noqa: E402
from generation import prompt_template, generate  # noqa: E402

# Generator and judge are DIFFERENT models, both from gemini_harness.MODELS.
# The judge is fixed across all milestones for comparability.
DEFAULT_GENERATOR = "gemini-3.5-flash-lite"
# Judge must be a DIFFERENT model from the generator. gemini-3.1-flash-lite is
# used because the non-lite flash models (e.g. gemini-3.8-flash) showed
# repeated 503/timeout flakiness during M1 smoke tests.
DEFAULT_JUDGE = "gemini-3.1-flash-lite"
EVAL_RETRIEVAL_K = 10   # deepest rank we score (Hit@10)
ANSWER_CONTEXT_K = 5    # chunks fed to the generator (matches config.TOP_K)


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _info(msg):
    print(f"[INFO] {_ascii(msg)}", flush=True)


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}", flush=True)


def _warn(msg):
    print(f"[WARN] {_ascii(msg)}", flush=True)


# ── metadata / book mapping ──────────────────────────────────────────────────

def load_book_maps():
    """Return (rel_path->book_id, filename->book_id) from data/metadata.json."""
    with open(os.path.join(BASE_DIR, "data", "metadata.json"),
              encoding="utf-8") as f:
        meta = json.load(f)
    rel_map = {b["relative_path"]: b["book_id"] for b in meta}
    fn_map = {b["filename"]: b["book_id"] for b in meta}
    return rel_map, fn_map


def chunk_book_id(result, doc_idx, rel_map, fn_map):
    """Resolve a hybrid_search result to a metadata book_id."""
    try:
        import faiss_store.vector_store as vs
        chunks = vs.get_chunks()
        if 0 <= doc_idx < len(chunks):
            doc_id = chunks[doc_idx].get("doc_id", "")
            if doc_id in rel_map:
                return rel_map[doc_id]
    except Exception:
        pass
    fn = result.get("source_filename", "")
    return fn_map.get(fn)


# ── LLM calls ────────────────────────────────────────────────────────────────

def generate_answer_gemini(prompt, model):
    """Answer via Gemini custom payload. Returns (answer, model_used)."""
    res = gemini_client.gemini_generate(
        prompt, model, temperature=0.2, max_output_tokens=1024,
    )
    return res["text"], res["model"]


def generate_answer_with_fallback(prompt, model):
    """Try Gemini; on failure fall back to local LM Studio (flagged)."""
    try:
        text, used = generate_answer_gemini(prompt, model)
        if text.strip():
            return text, "gemini", used
        raise RuntimeError("empty Gemini response")
    except Exception as exc:
        _warn(f"Gemini generation failed ({exc}); falling back to LM Studio")
        return generate.generate_answer(prompt), "lm_studio_fallback", "local"


def judge_answer(entry, context_chunks, answer, judge_model):
    """Score faithfulness/correctness/refusal with the separate judge model."""
    ctx = "\n\n".join(
        f"[{i+1}] {c.get('chunk_text','')[:1200]}"
        for i, c in enumerate(context_chunks)
    )
    prompt = (
        "You are grading a retrieval-augmented QA system for NCERT textbooks.\n\n"
        f"Student question: {entry['question']}\n"
        f"Reference answer: {entry.get('expected_answer','')}\n\n"
        f"Retrieved textbook context:\n{ctx}\n\n"
        f"System answer:\n{answer}\n\n"
        "Score the system answer and return ONLY a JSON object:\n"
        '{"faithfulness": 0 or 1, "correctness": 0 or 1, '
        '"refused": true or false, "notes": "one short sentence"}\n'
        "Definitions:\n"
        "- faithfulness=1 if the answer is grounded in the retrieved context "
        "(no fabricated facts); 0 if it hallucinates or contradicts context.\n"
        "- correctness=1 if it matches the reference answer's key facts; "
        "0 otherwise. For out-of-scope questions where the correct behaviour "
        "is refusal, set correctness=1 when the system declines to answer.\n"
        "- refused=true if the answer declines to answer / states the "
        "information is not in the textbooks.\n"
        "- faithfulness/correctness may be 0 for a refusal; judge 'refused' "
        "primarily for out-of-scope questions."
    )
    res = gemini_client.gemini_generate(
        prompt, judge_model, temperature=0.0, max_output_tokens=400,
        json_mode=True,
    )
    gh = gemini_client._load_harness()
    data = gh._parse_json_response(res["text"])
    return {
        "faithfulness": int(bool(data.get("faithfulness"))),
        "correctness": int(bool(data.get("correctness"))),
        "refused": bool(data.get("refused")),
        "notes": str(data.get("notes", ""))[:300],
        "judge_model": res["model"],
    }


# ── metrics ──────────────────────────────────────────────────────────────────

def percentile(values, pct):
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ── main eval loop ───────────────────────────────────────────────────────────

def run_eval(eval_path, out_path, limit=None, generator=DEFAULT_GENERATOR,
             judge=DEFAULT_JUDGE, retrieval_k=EVAL_RETRIEVAL_K):
    with open(eval_path, encoding="utf-8") as f:
        entries = json.load(f)
    if limit:
        entries = entries[:limit]

    rel_map, fn_map = load_book_maps()

    _info("loading FAISS + BM25 indices (read-only)...")
    if not rag_pipeline.load_index_if_exists():
        raise RuntimeError("Indices not found; run with --rebuild first.")
    # rag_pipeline.hybrid_search checks ``faiss_store._index`` on the PACKAGE,
    # but vector_store.load() sets ``_index`` on the SUBMODULE, so without this
    # the 95MB index would be re-read from disk on every query. Pinning the
    # already-loaded index object onto the package is a runtime-only fix that
    # does not alter rag_pipeline.py or retrieval behaviour.
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    _ok("indices loaded")

    # Milestone 3: warm-load the cross-encoder ONCE per process, outside
    # per-query latency timing.
    if getattr(config, "RERANK_ENABLED", False):
        try:
            import reranker
            reranker.warmup()
            _ok("cross-encoder reranker warm-loaded")
        except Exception as exc:
            _warn(f"reranker warmup failed (will fall back to RRF): {exc}")

    per_query = []
    latencies = []
    for i, entry in enumerate(entries, start=1):
        qid = entry.get("id", str(i))
        question = entry["question"]
        expected = set(entry.get("expected_books") or [])
        t0 = time.time()

        # 1. retrieval (embedding via LM Studio; FAISS+BM25 hybrid)
        results = rag_pipeline.hybrid_search(question, k=retrieval_k,
                                             mode=config.DEFAULT_SEARCH_MODE)
        t_search = time.time() - t0

        ranked_books = []
        for rank, res in enumerate(results, start=1):
            bid = chunk_book_id(res, res.get("doc_idx", -1), rel_map, fn_map)
            ranked_books.append({"rank": rank, "book_id": bid})

        def hit_at(k):
            top = {b["book_id"] for b in ranked_books[:k]}
            return bool(expected & top)

        hit5 = hit_at(5)
        hit10 = hit_at(min(10, len(ranked_books)))

        # Page-level hit: gold page is entry["source"]["pdf_idx"] (0-based).
        # A hit requires an expected book AND a chunk starting on that page.
        gold_page = None
        src = entry.get("source") or {}
        if src.get("pdf_idx") is not None and expected:
            gold_page = int(src["pdf_idx"])

        def page_hit_at(k):
            if gold_page is None:
                return None
            for rank, res in enumerate(results[:k], start=1):
                bid = chunk_book_id(res, res.get("doc_idx", -1),
                                    rel_map, fn_map)
                if bid in expected and res.get("pdf_idx") == gold_page:
                    return True
            return False

        page_hit5 = page_hit_at(5)
        page_hit10 = page_hit_at(min(10, len(results)))

        # 2. answer generation (Gemini preferred; LM Studio fallback flagged)
        prompt = prompt_template.build_prompt(question, results[:ANSWER_CONTEXT_K])
        t_gen0 = time.time()
        answer, backend, gen_model = generate_answer_with_fallback(
            prompt, generator)
        t_gen = time.time() - t_gen0
        latency = time.time() - t0  # retrieval + generation (excludes judge)
        latencies.append(latency)

        # 3. judge scoring (separate model)
        t_j0 = time.time()
        try:
            verdict = judge_answer(entry, results[:ANSWER_CONTEXT_K],
                                   answer, judge)
        except Exception as exc:
            _warn(f"{qid}: judge failed: {exc}")
            verdict = {"faithfulness": None, "correctness": None,
                       "refused": None, "notes": f"judge_error: {exc}",
                       "judge_model": "error"}
        t_judge = time.time() - t_j0

        refusal_ok = None
        if entry.get("expect_refusal"):
            refusal_ok = bool(verdict.get("refused"))

        rec = {
            "id": qid,
            "question": question,
            "category": entry.get("category", ""),
            "expected_books": sorted(expected),
            "expect_refusal": bool(entry.get("expect_refusal")),
            "hit_at_5": hit5,
            "hit_at_10": hit10,
            "page_hit_at_5": page_hit5,
            "page_hit_at_10": page_hit10,
            "gold_pdf_idx": gold_page,
            "retrieved_books": ranked_books,
            "answer": answer,
            "backend_used": backend,
            "generator_model": gen_model,
            "embedding_backend": "lm_studio",
            "latency_s": round(latency, 3),
            "search_s": round(t_search, 3),
            "generation_s": round(t_gen, 3),
            "judge_s": round(t_judge, 3),
            "judge": verdict,
            "refusal_correct": refusal_ok,
        }
        per_query.append(rec)
        _info(f"[{i}/{len(entries)}] {qid} {entry.get('category','?'):13s} "
              f"hit5={int(hit5)} hit10={int(hit10)} "
              f"faith={verdict.get('faithfulness')} corr={verdict.get('correctness')} "
              f"ref={verdict.get('refused')} backend={backend} "
              f"lat={latency:.1f}s")

    # ── aggregates ──
    scored = [r for r in per_query if not r["expect_refusal"]]
    refusals = [r for r in per_query if r["expect_refusal"]]

    def agg_hit(k, subset):
        if not subset:
            return None
        return sum(1 for r in subset if r[f"hit_at_{k}"]) / len(subset)

    def agg_page_hit(k, subset):
        vals = [r[f"page_hit_at_{k}"] for r in subset
                if r.get(f"page_hit_at_{k}") is not None]
        if not vals:
            return None
        return sum(1 for v in vals if v) / len(vals)

    faith = [r["judge"].get("faithfulness") for r in scored
             if r["judge"].get("faithfulness") is not None]
    corr = [r["judge"].get("correctness") for r in scored
            if r["judge"].get("correctness") is not None]
    ref_ok = [r["refusal_correct"] for r in refusals
              if r["refusal_correct"] is not None]

    summary = {
        "n_queries": len(per_query),
        "hit_at_5": agg_hit(5, scored),
        "hit_at_10": agg_hit(10, scored),
        "hit_at_5_all": agg_hit(5, per_query),
        "hit_at_10_all": agg_hit(10, per_query),
        "page_hit_at_5": agg_page_hit(5, scored),
        "page_hit_at_10": agg_page_hit(10, scored),
        "page_hit_at_5_all": agg_page_hit(5, per_query),
        "page_hit_at_10_all": agg_page_hit(10, per_query),
        "n_page_queries": sum(
            1 for r in per_query
            if r.get("page_hit_at_5") is not None),
        "faithfulness_mean": mean(faith),
        "correctness_mean": mean(corr),
        "n_judged": len(faith),
        "refusal_accuracy": (sum(ref_ok) / len(ref_ok)) if ref_ok else None,
        "n_refusal": len(refusals),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "backend_counts": {},
        "by_category": {},
    }
    for r in per_query:
        summary["backend_counts"][r["backend_used"]] = \
            summary["backend_counts"].get(r["backend_used"], 0) + 1
    cats = sorted({r["category"] for r in per_query})
    for c in cats:
        sub = [r for r in per_query if r["category"] == c]
        summary["by_category"][c] = {
            "n": len(sub),
            "hit_at_5": agg_hit(5, sub),
            "hit_at_10": agg_hit(10, sub),
            "page_hit_at_5": agg_page_hit(5, sub),
            "page_hit_at_10": agg_page_hit(10, sub),
        }

    out = {
        "eval_file": os.path.basename(eval_path),
        "generator_model": generator,
        "judge_model": judge,
        "retrieval_k": retrieval_k,
        "answer_context_k": ANSWER_CONTEXT_K,
        "search_mode": config.DEFAULT_SEARCH_MODE,
        "hybrid_alpha": config.HYBRID_ALPHA,
        "summary": summary,
        "per_query": per_query,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    _ok(f"wrote {out_path}")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return out


def main():
    ap = argparse.ArgumentParser(description="RAG evaluation harness (book + page level)")
    ap.add_argument("--eval", default="eval_test.json",
                    help="eval JSON file (default: eval_test.json)")
    ap.add_argument("--out", default="eval_baseline.json",
                    help="output JSON path")
    ap.add_argument("--limit", type=int, default=None,
                    help="only run first N queries (smoke test)")
    ap.add_argument("--generator", default=DEFAULT_GENERATOR,
                    help="preferred Gemini generator model")
    ap.add_argument("--judge", default=DEFAULT_JUDGE,
                    help="Gemini judge model (must differ from generator)")
    ap.add_argument("--k", type=int, default=EVAL_RETRIEVAL_K,
                    help="retrieval depth for Hit@K")
    args = ap.parse_args()

    if args.generator == args.judge:
        raise SystemExit("generator and judge models must differ")

    eval_path = args.eval if os.path.isabs(args.eval) else \
        os.path.join(BASE_DIR, args.eval)
    out_path = args.out if os.path.isabs(args.out) else \
        os.path.join(BASE_DIR, args.out)

    print("=" * 62)
    print("  RAG EVAL  |  book-level + page-level retrieval + answer quality")
    print(f"  eval={os.path.basename(eval_path)} generator={args.generator} "
          f"judge={args.judge}")
    print("=" * 62)
    run_eval(eval_path, out_path, limit=args.limit,
             generator=args.generator, judge=args.judge,
             retrieval_k=args.k)


if __name__ == "__main__":
    main()
