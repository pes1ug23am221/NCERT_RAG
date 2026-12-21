# run_eval_v3_1.py
"""Milestone 18 runner: clean Gemini-only 4-way benchmark on eval_test_v3.1.json.

Arms:
  baseline                 hybrid RRF top-12 + history (rerank OFF, expand OFF)
  reranked (E1)            TinyBERT-L-2 top-12 + page expansion + history
  reranked_cleanup (E2)    E1 + LLM query cleanup
  agentic (E3)             M14+M17 fixed AgentPipeline (disclosure guard ON)

All arms:
  - Generator: gemini-3.5-flash-lite
  - Judge:     gemini-3.1-flash-lite (PINNED)
  - Local LLM fallback: DISABLED (raises on Gemini outage)
  - Tee'd live logs with progress bars + ETA written to eval_v3_1_<arm>.log

Usage:
    .venv/Scripts/python.exe -u scripts/run_eval_v3_1.py
    .venv/Scripts/python.exe -u scripts/run_eval_v3_1.py --arms reranked agentic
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

EVAL_SET = "eval_test_v3.1.json"
GENERATOR = "gemini-3.5-flash-lite"
JUDGE = "gemini-3.1-flash-lite"

ARMS = {
    "baseline": dict(
        out="eval_v3_1_baseline.json", mode="rag",
        rerank=False, expand=False, use_history=True, use_cleanup=False,
    ),
    "reranked": dict(
        out="eval_v3_1_reranked.json", mode="rag",
        rerank=True, expand=True, use_history=True, use_cleanup=False,
    ),
    "reranked_cleanup": dict(
        out="eval_v3_1_reranked_cleanup.json", mode="rag",
        rerank=True, expand=True, use_history=True, use_cleanup=True,
    ),
    "agentic": dict(
        out="eval_v3_1_agentic.json", mode="agent",
        rerank=True, expand=True, use_history=True, use_cleanup=False,
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if config.ALLOW_LOCAL_LLM_FALLBACK:
        raise SystemExit("ERROR: ALLOW_LOCAL_LLM_FALLBACK must be False for M18")

    config.TOP_K = 12
    config.ANSWER_CONTEXT_K = 12

    for idx, name in enumerate(args.arms, start=1):
        spec = ARMS[name]
        if args.skip_existing and os.path.isfile(spec["out"]):
            print(f"[SKIP] ({idx}/{len(args.arms)}) {name}: {spec['out']} exists",
                  flush=True)
            continue
        config.RERANK_ENABLED = spec["rerank"]
        config.EXPANSION_ENABLED = spec["expand"]
        t0 = time.time()
        print(f"\n==============================================================",
              flush=True)
        print(f"  M18 ARM {idx}/{len(args.arms)}: {name} -> {spec['out']}",
              flush=True)
        print(f"  mode={spec['mode']} rerank={spec['rerank']} expand={spec['expand']} "
              f"hist={spec['use_history']} cleanup={spec['use_cleanup']}",
              flush=True)
        print(f"==============================================================",
              flush=True)
        res = eval_mod.run_eval(
            os.path.join(BASE_DIR, EVAL_SET),
            os.path.join(BASE_DIR, spec["out"]),
            limit=args.limit,
            generator=GENERATOR,
            judge=JUDGE,
            retrieval_k=12,
            mode=spec["mode"],
            pin_judge=True,
            use_history=spec["use_history"],
            use_cleanup=spec["use_cleanup"],
        )
        s = res["summary"]
        print(f"[ARM DONE] {name} in {(time.time()-t0)/60:.1f} min | "
              f"corr={s.get('correctness_mean')} "
              f"w1={s.get('page_hit_at_12_w1')} w3={s.get('page_hit_at_12_w3')} "
              f"ref={s.get('refusal_accuracy')} trunc={s.get('n_truncated')} "
              f"fb={s.get('n_fallback_queries')}", flush=True)
        if s.get("fallback_contaminated"):
            raise SystemExit(f"ABORT: {name} had LM Studio fallback contamination")
        if s.get("n_truncated", 0) > 0:
            print(f"[WARN] {name} had {s['n_truncated']} truncated answer(s)",
                  flush=True)


if __name__ == "__main__":
    main()
