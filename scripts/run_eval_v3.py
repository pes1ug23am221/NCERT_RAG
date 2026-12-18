# run_eval_v3.py
"""Milestone 13: run eval.py on the sealed eval_test_v3.json for the three
benchmark configs, with live ASCII logging.

Configs (all use TOP_K=12, ANSWER_CONTEXT_K=12, generator
gemini-3.5-flash-lite, judge gemini-3.1-flash-lite, retrieval k=12):

  baseline   RERANK_ENABLED=False, EXPANSION_ENABLED=False
             -> eval_v3_baseline.json / eval_v3_baseline.log
  reranked   RERANK_ENABLED=True,  EXPANSION_ENABLED=True
             (M11 winner: TinyBERT top-12 + verbatim page expansion)
             -> eval_v3_reranked.json / eval_v3_reranked.log
  agentic    --mode agent (AgentPipeline; same rerank/expansion config)
             -> eval_v3_agentic.json / eval_v3_agentic.log

Usage:
    python scripts/run_eval_v3.py baseline|reranked|agentic
    python scripts/run_eval_v3.py all
"""

import argparse
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

GENERATOR = "gemini-3.5-flash-lite"
JUDGE = "gemini-3.1-flash-lite"
EVAL_PATH = os.path.join(BASE_DIR, "eval_test_v3.json")
K = 12

CONFIGS = {
    "baseline": {
        "rerank": False, "expansion": False, "mode": "rag",
        "out": "eval_v3_baseline.json", "log": "eval_v3_baseline.log",
    },
    "reranked": {
        "rerank": True, "expansion": True, "mode": "rag",
        "out": "eval_v3_reranked.json", "log": "eval_v3_reranked.log",
    },
    "agentic": {
        "rerank": True, "expansion": True, "mode": "agent",
        "out": "eval_v3_agentic.json", "log": "eval_v3_agentic.log",
    },
}


def run_one(tag):
    import config
    import eval as eval_mod

    cfg = CONFIGS[tag]
    config.RERANK_ENABLED = cfg["rerank"]
    config.EXPANSION_ENABLED = cfg["expansion"]
    config.TOP_K = 12
    config.ANSWER_CONTEXT_K = 12

    out_path = os.path.join(BASE_DIR, cfg["out"])
    log_path = os.path.join(BASE_DIR, cfg["log"])

    # Tee stdout to the live log so the full run is preserved.
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
            self.encoding = getattr(streams[0], "encoding", "utf-8") or "utf-8"

        def write(self, s):
            for st in self.streams:
                st.write(s)
                st.flush()

        def flush(self):
            for st in self.streams:
                st.flush()

    lf = open(log_path, "w", encoding="utf-8")
    old = sys.stdout
    sys.stdout = _Tee(old, lf)
    try:
        print("=" * 62)
        print(f"  M13 EVAL RUN: {tag}")
        print(f"  eval=eval_test_v3.json mode={cfg['mode']} "
              f"generator={GENERATOR} judge={JUDGE} k={K}")
        print(f"  RERANK_ENABLED={config.RERANK_ENABLED} "
              f"EXPANSION_ENABLED={config.EXPANSION_ENABLED} "
              f"TOP_K={config.TOP_K} ANSWER_CONTEXT_K={config.ANSWER_CONTEXT_K}")
        print(f"  log -> {cfg['log']}")
        print("=" * 62)
        eval_mod.run_eval(EVAL_PATH, out_path, limit=None,
                          generator=GENERATOR, judge=JUDGE,
                          retrieval_k=K, mode=cfg["mode"])
    finally:
        sys.stdout = old
        lf.close()
    print(f"[DONE] {tag} -> {cfg['out']} (log: {cfg['log']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=list(CONFIGS) + ["all"])
    args = ap.parse_args()
    tags = list(CONFIGS) if args.run == "all" else [args.run]
    for tag in tags:
        run_one(tag)


if __name__ == "__main__":
    main()
