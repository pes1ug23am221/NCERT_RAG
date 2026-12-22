# run_eval_m19.py
"""Milestone 19 runner: apples-to-apples comparison on eval_test_v3.1.json.

Compares under IDENTICAL prompting conventions, [Book, p. N] labels, T=0.0,
pinned judge (gemini-3.1-flash-lite), non-vacuous citation_ok, and 0 fallback:
  1. normal_parity : Strong Normal RAG (hybrid + TinyBERT + page expansion +
                     history + _ANSWER_SYSTEM + [Book, p. N] + T=0.0)
  2. agentic_m19   : Upgraded Accuracy-First Agentic RAG (Speculative Book
                     Union via data/metadata.json + LLM Listwise Page Selector
                     + 2-Pass Draft-and-Verify without Pass-1 GK bailout)

Uses --workers 4 (default) across the 4-key Gemini pool for ~3-4x speedup.
"""

import argparse
import os
import sys
import time

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import eval as eval_mod  # noqa: E402

EVAL_SET = os.path.join(BASE_DIR, "evals", "datasets", "eval_test_v3.1.json")
GENERATOR = "gemini-3.5-flash-lite"
JUDGE = "gemini-3.1-flash-lite"

ARMS = {
    "normal_parity": dict(
        out=os.path.join(BASE_DIR, "evals", "results", "eval_m19_normal_parity.json"),
        mode="rag", prompt_parity=True,
    ),
    "agentic_m19": dict(
        out=os.path.join(BASE_DIR, "evals", "results", "eval_m19_agentic.json"),
        mode="agent", prompt_parity=False,
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if config.ALLOW_LOCAL_LLM_FALLBACK:
        raise SystemExit("ERROR: ALLOW_LOCAL_LLM_FALLBACK must be False")

    config.TOP_K = 12
    config.ANSWER_CONTEXT_K = 12
    config.AGENT_RETRIEVAL_K = 12
    config.RERANK_ENABLED = True
    config.EXPANSION_ENABLED = True
    config.AGENT_ACCURACY_FIRST = True

    os.makedirs(os.path.join(BASE_DIR, "evals", "results"), exist_ok=True)

    for idx, name in enumerate(args.arms, start=1):
        spec = ARMS[name]
        if args.skip_existing and os.path.isfile(spec["out"]):
            print(f"[SKIP] ({idx}/{len(args.arms)}) {name}: {spec['out']} exists",
                  flush=True)
            continue
        t0 = time.time()
        print("\n==============================================================", flush=True)
        print(f"  M19 ARM {idx}/{len(args.arms)}: {name} -> {os.path.basename(spec['out'])}",
              flush=True)
        print(f"  mode={spec['mode']} prompt_parity={spec['prompt_parity']} "
              f"workers={args.workers}", flush=True)
        print("==============================================================", flush=True)
        res = eval_mod.run_eval(
            EVAL_SET,
            spec["out"],
            limit=args.limit,
            generator=GENERATOR,
            judge=JUDGE,
            retrieval_k=12,
            mode=spec["mode"],
            pin_judge=True,
            use_history=True,
            use_cleanup=False,
            prompt_parity=spec["prompt_parity"],
            workers=args.workers,
        )
        s = res["summary"]
        print(f"[ARM DONE] {name} in {(time.time()-t0)/60:.1f} min | "
              f"corr={s.get('correctness_mean')} "
              f"w1={s.get('page_hit_at_12_w1')} w3={s.get('page_hit_at_12_w3')} "
              f"cit_ok={s.get('citation_ok_rate')} "
              f"ref={s.get('refusal_accuracy')} trunc={s.get('n_truncated')} "
              f"fb={s.get('n_fallback_queries')}", flush=True)
        if s.get("fallback_contaminated"):
            raise SystemExit(f"ABORT: {name} had LM Studio fallback contamination")


if __name__ == "__main__":
    main()
