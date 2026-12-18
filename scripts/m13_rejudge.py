# m13_rejudge.py
"""Q12: re-judge a stratified 50-query sample of the reranked M13 run
with a stronger judge (gemini-3.5-flash) and measure agreement with the
original gemini-3.1-flash-lite verdicts.

Context is rebuilt deterministically: hybrid_search(k=12) with the same
config flags as the reranked run, judge_chunks = results[:12] - identical
to what the original judge saw. Answers are reused verbatim from
eval_v3_reranked.json.

Outputs m13_rejudge.json.
"""

import json
import os
import random
import sys
from collections import Counter

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

RUN = "eval_v3_reranked.json"
OUT = "m13_rejudge.json"
N = 50
NEW_JUDGE = "gemini-3.5-flash"
OLD_JUDGE = "gemini-3.1-flash-lite"
K = 12


def main():
    import config
    config.RERANK_ENABLED = True
    config.EXPANSION_ENABLED = True
    config.TOP_K = 12
    config.ANSWER_CONTEXT_K = 12

    data = json.load(open(RUN, encoding="utf-8"))
    entries = {e["id"]: e for e in
               json.load(open("eval_test_v3.json", encoding="utf-8"))}
    per = data["per_query"]

    # stratified sample: proportional across categories, seeded
    random.seed(13)
    by_cat = {}
    for r in per:
        by_cat.setdefault(r["category"], []).append(r)
    sample = []
    cats = sorted(by_cat)
    # proportional allocation
    total = len(per)
    alloc = {c: max(1, round(N * len(v) / total)) for c, v in by_cat.items()}
    # fix rounding to exactly N
    diff = N - sum(alloc.values())
    for c in sorted(alloc, key=lambda c: -len(by_cat[c])):
        if diff == 0:
            break
        if diff > 0:
            alloc[c] += 1
            diff -= 1
        elif alloc[c] > 1:
            alloc[c] -= 1
            diff += 1
    for c in cats:
        sample.extend(random.sample(by_cat[c], min(alloc[c],
                                                    len(by_cat[c]))))
    sample = sample[:N]
    print(f"sampled {len(sample)} queries across {len(cats)} categories",
          flush=True)

    import rag_pipeline
    if not rag_pipeline.load_index_if_exists():
        raise SystemExit("no index")
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    import eval as eval_mod

    # optional: report daily stats if available
    try:
        import gemini_client
        print("daily stats:", json.dumps(gemini_client.get_daily_stats(),
                                         default=str)[:800], flush=True)
    except Exception as exc:
        print("stats unavailable:", exc, flush=True)

    rows = []
    for i, r in enumerate(sample, 1):
        qid = r["id"]
        entry = entries[qid]
        results = rag_pipeline.hybrid_search(
            entry["question"], k=K, mode=config.DEFAULT_SEARCH_MODE)
        chunks = results[:12]
        try:
            verdict = eval_mod.judge_answer(
                entry, chunks, r["answer"], NEW_JUDGE,
                pipeline_refused=False)
        except Exception as exc:
            verdict = {"correctness": None, "faithfulness": None,
                       "judge_model": "error", "notes": str(exc)[:200]}
        old = r.get("judge") or {}
        rows.append({
            "id": qid, "category": r["category"],
            "expect_refusal": bool(r.get("expect_refusal")),
            "old_correctness": old.get("correctness"),
            "old_faithfulness": old.get("faithfulness"),
            "old_judge_model": old.get("judge_model"),
            "new_correctness": verdict.get("correctness"),
            "new_faithfulness": verdict.get("faithfulness"),
            "new_judge_model": verdict.get("judge_model"),
            "new_notes": str(verdict.get("notes"))[:250],
            "question": entry["question"][:160],
        })
        print(f"[{i}/{len(sample)}] {qid} old_c={old.get('correctness')} "
              f"new_c={verdict.get('correctness')} "
              f"new_model={verdict.get('judge_model')}", flush=True)

    # agreement on correctness (both non-None)
    pairs = [(x["old_correctness"], x["new_correctness"]) for x in rows
             if x["old_correctness"] is not None
             and x["new_correctness"] is not None]
    agree = sum(1 for a, b in pairs if bool(a) == bool(b))
    # faithfulness agreement at 0.5 threshold
    fpairs = [(x["old_faithfulness"], x["new_faithfulness"]) for x in rows
              if x["old_faithfulness"] is not None
              and x["new_faithfulness"] is not None]
    fagree = sum(1 for a, b in fpairs
                 if (a >= 0.5) == (b >= 0.5)) if fpairs else None
    summary = {
        "n": len(rows), "n_correctness_pairs": len(pairs),
        "correctness_agreement": (agree / len(pairs)
                                  if pairs else None),
        "n_faithfulness_pairs": len(fpairs),
        "faithfulness_agreement_0.5": (fagree / len(fpairs)
                                       if fpairs else None),
        "old_model": OLD_JUDGE, "new_model": NEW_JUDGE,
        "new_model_counts": dict(Counter(
            x["new_judge_model"] for x in rows)),
        "disagreements": [x["id"] for x in rows
                          if x["old_correctness"] is not None
                          and x["new_correctness"] is not None
                          and bool(x["old_correctness"])
                          != bool(x["new_correctness"])],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_query": rows}, f,
                  ensure_ascii=False, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
