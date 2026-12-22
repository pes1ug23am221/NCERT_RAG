# agent_cli.py
"""Milestone 5 command-line interface for the agentic RAG.

Usage:
    python agent_cli.py "What is Ohm's law?"          # single query
    python agent_cli.py                               # interactive chat
    python agent_cli.py --query "Snell's law?" --grade 12 --subject Physics
    python agent_cli.py --trace                       # interactive + traces

Features:
  * Interactive chat with rolling SessionMemory (summary + recent turns)
    shared across the whole session; /new resets memory, /profile shows it.
  * Single-query mode via positional args or --query.
  * --grade / --subject / --stream are PER-SESSION profile overrides
    (the persisted profile at ~/.ncert_rag/profile.json is never modified).
  * --show-profile prints the effective profile.
  * Streamed answer output by default; --no-stream buffers it.
  * --trace prints the full pipeline trace after each answer: router JSON,
    retrieval filters, reranker scores, retries, backend_used, llm_calls and
    token cost.

All print() output is ASCII-only (Windows cp1252 safety).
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

from agent import profile as profile_mod  # noqa: E402
from agent.pipeline import AgentPipeline  # noqa: E402
from agent.router import SessionMemory  # noqa: E402


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _info(msg):
    print(f"[INFO] {_ascii(msg)}", flush=True)


def _warn(msg):
    print(f"[WARN] {_ascii(msg)}", flush=True)


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}", flush=True)


# ── startup ──────────────────────────────────────────────────────────────────

def load_indices():
    """Load FAISS + BM25 (read-only) and warm the cross-encoder once."""
    if not rag_pipeline.load_index_if_exists():
        raise RuntimeError(
            "Indices not found; run `python rag_pipeline.py --rebuild` first.")
    import faiss_store
    import faiss_store.vector_store as _fsvs
    if getattr(faiss_store, "_index", None) is None:
        faiss_store._index = getattr(_fsvs, "_index", None)
    _ok("indices loaded")
    if getattr(config, "RERANK_ENABLED", False):
        try:
            import reranker
            reranker.warmup()
            _ok("cross-encoder reranker warm-loaded")
        except Exception as exc:  # noqa: BLE001
            _warn(f"reranker warmup failed (RRF order will be used): {exc}")


# ── output helpers ───────────────────────────────────────────────────────────

def print_profile(profile):
    print("--- Profile ---")
    print(f"  grade:   {profile.get('grade')}")
    print(f"  subject: {profile.get('subject')}")
    print(f"  stream:  {profile.get('stream')}")


def print_trace(trace):
    """Pretty-print the pipeline trace (ASCII-only)."""
    print("--- Trace ---")
    print(f"  router_output:  {json.dumps(trace.get('router_output'), ensure_ascii=True)}")
    print(f"  filters:        {json.dumps(trace.get('filters'), ensure_ascii=True)}")
    print(f"  reranker_scores: {trace.get('reranker_scores')}")
    print(f"  query_cleanup:  {json.dumps(trace.get('query_cleanup'), ensure_ascii=True)}")
    print(f"  retries:        {json.dumps(trace.get('retries'), ensure_ascii=True)}")
    print(f"  evidence:       {json.dumps(trace.get('evidence'), ensure_ascii=True)}")
    backends = trace.get("backend_used") or []
    print(f"  backend_used:   {backends}  (all_gemini={all(b == 'gemini' for b in backends) if backends else 'n/a'})")
    calls = trace.get("llm_calls") or []
    print(f"  llm_calls:      {len(calls)}")
    for c in calls:
        print(f"    - {c.get('tag')}: backend={c.get('backend_used')} "
              f"model={c.get('model')} tokens={c.get('tokens')}"
              + (f" finish={c.get('finish_reason')}" if c.get('finish_reason') else "")
              + (f" RETRIED({_ascii(c.get('stream_problem'))})" if c.get('retried') else ""))
    print(f"  tokens:         {json.dumps(trace.get('tokens'), ensure_ascii=True)}")


# ── query execution ──────────────────────────────────────────────────────────

def run_reranked_query(history, question, *, trace=False):
    """M14: simple reranked pipeline (hybrid + TinyBERT rerank + page
    expansion, ONE Gemini call) with conversation history."""
    t0 = time.time()
    try:
        out = rag_pipeline.rag_query(question, history=list(history),
                                     include_meta=True)
    except Exception as exc:  # noqa: BLE001
        _warn(f"pipeline error: {exc}")
        return None
    total = time.time() - t0
    print(_ascii(out.get("answer", "")))
    print(f"[done] {total:.1f}s total, backend={out.get('backend_used')}, "
          f"model={out.get('model')}, finish={out.get('finish_reason')}, "
          f"llm_calls=1")
    if out.get("backend_used") not in (None, "gemini"):
        _warn("answer was NOT generated by Gemini "
              f"(backend_used={out.get('backend_used')}).")
    if trace:
        print("--- Sources ---")
        for i, s in enumerate(out.get("sources") or [], start=1):
            print(f"  {i:2d}. {_ascii(s.get('book_id'))} pdf_idx={s.get('pdf_idx')}"
                  f" p.{_ascii(s.get('printed_label'))}")
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": out.get("answer", "")})
    del history[:-8]  # keep the last 4 exchanges
    return out

def run_query(pipe, memory, profile, question, *, stream=True, trace=False):
    """Run one question through the pipeline; stream the answer if asked."""
    first_delta = {"seen": False, "t": None}

    def on_delta(text):
        if not first_delta["seen"]:
            first_delta["seen"] = True
            first_delta["t"] = time.time()
        if stream:
            sys.stdout.write(_ascii(text))
            sys.stdout.flush()

    t0 = time.time()
    try:
        out = pipe.ask(question, profile=profile, memory=memory,
                       on_delta=on_delta if stream else None)
    except Exception as exc:  # noqa: BLE001
        if stream:
            print()
        _warn(f"pipeline error: {exc}")
        return None
    total = time.time() - t0
    if stream:
        print()
    ttft = (first_delta["t"] - t0) if first_delta["t"] else None
    backends = sorted({b for b in (out["trace"].get("backend_used") or [])
                       if b})
    tok = out["trace"].get("tokens") or {}
    print(f"[done] {total:.1f}s total"
          + (f", TTFT {ttft:.1f}s" if ttft else "")
          + f", backend={'+'.join(backends) or 'unknown'}"
          + f", tokens={tok.get('total_tokens', 0)}"
          + f", llm_calls={len(out['trace'].get('llm_calls') or [])}")
    if any(b == "lm_studio" for b in backends):
        _warn("LM Studio fallback was used for at least one LLM call "
              "(backend_used=lm_studio in trace).")
    if trace:
        print_trace(out["trace"])
    return out


# ── interactive loop ─────────────────────────────────────────────────────────

HELP_TEXT = """Commands:
  /help     show this help
  /profile  show the effective student profile
  /new      reset conversation memory (summary + recent turns)
  /trace    toggle trace printing for subsequent answers
  /quit     exit (or type 'exit'/'quit')
Anything else is sent to the assistant as a question."""


def interactive(pipe, profile, mode="agentic"):
    memory = SessionMemory()
    rr_history = []
    trace_on = False
    print(f"NCERT RAG - interactive mode ({mode})")
    print("Type /help for commands, 'exit' to quit.\n")
    print_profile(profile)
    print()
    while True:
        try:
            line = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not line:
            continue
        low = line.lower()
        if low in {"exit", "quit", "/quit", "/exit"}:
            print("Goodbye!")
            break
        if low == "/help":
            print(HELP_TEXT)
            continue
        if low == "/profile":
            print_profile(profile)
            continue
        if low == "/new":
            memory = SessionMemory()
            rr_history = []
            _info("conversation memory reset")
            continue
        if low == "/trace":
            trace_on = not trace_on
            _info(f"trace printing {'ON' if trace_on else 'OFF'}")
            continue
        if mode == "reranked":
            out = run_reranked_query(rr_history, line, trace=trace_on)
        else:
            out = run_query(pipe, memory, profile, line,
                            stream=True, trace=trace_on)
        if out is None:
            _warn("turn failed; memory unchanged for this question")
    return 0


# ── entry point ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="NCERT Agentic RAG CLI (Gemini router + LM Studio retrieval)")
    ap.add_argument("question", nargs="*",
                    help="single query (omit for interactive chat)")
    ap.add_argument("--query", "-q", default=None,
                    help="single query (alternative to positional args)")
    ap.add_argument("--grade", default=None,
                    help="session profile override: class grade (6-12)")
    ap.add_argument("--subject", default=None,
                    help="session profile override: subject")
    ap.add_argument("--stream", default=None,
                    help="session profile override: stream")
    ap.add_argument("--show-profile", action="store_true",
                    help="print the effective profile")
    ap.add_argument("--trace", action="store_true",
                    help="print the full pipeline trace after each answer")
    ap.add_argument("--no-stream", action="store_true",
                    help="buffer the answer instead of streaming tokens")
    ap.add_argument("--mode", choices=["agentic", "reranked"],
                    default="agentic",
                    help="agentic = Deep / High-Accuracy mode (Speculative "
                         "Book Union + LLM page selector + 2-pass verify); "
                         "reranked = Standard / Fast mode (1 Gemini call, "
                         "hybrid + TinyBERT rerank + history)")
    args = ap.parse_args()

    overrides = {}
    if args.grade is not None:
        overrides["grade"] = args.grade
    if args.subject is not None:
        overrides["subject"] = args.subject
    if args.stream is not None:
        overrides["stream"] = args.stream
    profile = profile_mod.effective_profile(overrides)

    print("=" * 62)
    print("  NCERT AGENTIC RAG CLI  |  Gemini router + hybrid retrieval")
    print("=" * 62)
    if args.show_profile:
        print_profile(profile)
        print()

    question = args.query if args.query else " ".join(args.question).strip()

    try:
        load_indices()
    except Exception as exc:  # noqa: BLE001
        _warn(f"index load failed: {exc}")
        return 1

    pipe = AgentPipeline() if args.mode == "agentic" else None

    if question:
        if args.mode == "reranked":
            out = run_reranked_query([], question, trace=args.trace)
            return 0 if out is not None else 1
        memory = SessionMemory()
        out = run_query(pipe, memory, profile, question,
                        stream=not args.no_stream, trace=args.trace)
        return 0 if out is not None else 1
    return interactive(pipe, profile, mode=args.mode)


if __name__ == "__main__":
    sys.exit(main())
