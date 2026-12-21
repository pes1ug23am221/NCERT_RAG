# GATE_REPORT.md -- Milestone 14

LLM transport reliability and Gemini-only generation mode on branch
`milestone-14` (branched from `milestone-13` @ `e97b410`).

Gate commands:
- Live gate: `.venv/Scripts/python.exe -u scripts/verify_m14.py`
  (30/30 live agent turns OK, 1 live in-band 503 stream recovered,
  2/2 `rag_query()` turns OK, 0 local fallback, 0 Gemma used,
  139/139 mocked unit tests passed; only failure was the Windows
  reserved-device-name quirk `os.path.exists("nul")` returning True).
- After fixing `check_nul_absent()` to inspect `os.listdir(".")`:
  `.venv/Scripts/python.exe -u scripts/verify_m14.py --skip-live` ->
  **exit 0 -- GATE RESULT: PASS**.

## What was changed

1. **`agent/llm_client.py`**
   - In-band SSE `{"error": ...}` chunks and EOF without `finishReason`
     are now treated as failures instead of returning partial text as a
     complete answer: failover before the first token, `StreamInterrupted`
     after text has streamed.
   - `thought` parts are skipped during streaming.
   - `finish_reason` is returned on `_call_api`, `_gemini_generate`, and
     stream `done` events.
   - Local LM Studio fallback is disabled by default (requires both
     `allow_fallback=True` and `config.ALLOW_LOCAL_LLM_FALLBACK=True`);
     otherwise `GeminiUnavailable` is raised.
   - One bounded storm-retry round (`STORM_RETRY_ROUNDS=1`,
     `STORM_BACKOFF_S=6.0`) when every Gemini model fails.
   - Gemma models are excluded from `_model_order()` failover.
2. **`agent/pipeline.py`**
   - `_collect_stream()` no longer drops `{"type": "error"}` events.
   - `_recover_answer()` retries interrupted or non-`STOP` answers once
     with buffered generation (`max_output_tokens` doubled on
     `MAX_TOKENS`), and raises `RuntimeError` if recovery also fails.
   - Route trace entries now record `model` (`route_output["router_model"]`).
3. **`agent/router.py`**
   - Preserves `router_model` from `generate_structured()`.
4. **`gemini_client.py`**
   - Excludes Gemma models from `_model_order()` failover.
   - Surfaces `finish_reason` from `_call_model()` and `gemini_generate()`.
   - Adds one bounded storm-retry round mirroring `agent/llm_client.py`.
5. **`config.py`**
   - Adds `ALLOW_LOCAL_LLM_FALLBACK` (default `False`, env override).
   - Adds `RAG_BACKEND` (default `"gemini"`, env override) and
     `RAG_MAX_OUTPUT_TOKENS = 2048`.
6. **`eval.py`**
   - `generate_answer_with_fallback()` raises instead of calling LM
     Studio when `config.ALLOW_LOCAL_LLM_FALLBACK` is `False`.
7. **`rag_pipeline.py`**
   - `rag_query()` routes generation through Gemini (`agent.llm_client`)
     by default (`config.RAG_BACKEND == "gemini"`), accepts optional
     `history` for multi-turn follow-ups, and keeps the exact 4 legacy
     return keys unless `include_meta=True`.
8. **`agent_cli.py`**
   - Adds `--mode reranked` (hybrid + TinyBERT rerank + page expansion,
     1 Gemini call per turn, conversation history) alongside `agentic`.
   - Prints `finish` and `RETRIED(...)` tags in `--trace`.
9. **Tests & gate**
   - New `tests/test_transport_m14.py` (16 mocked unit tests).
   - Updated `tests/test_agent_m4a.py` (3 legacy fallback tests opt in to
     `ALLOW_LOCAL_LLM_FALLBACK=True`) and `tests/test_filters.py` (2
     mocked-local `rag_query()` tests pin `config.RAG_BACKEND="local"`).
   - New `scripts/verify_m14.py` and `m14_live_probe.json`.
   - Removed stray `nul` file.

## Index integrity (SHA-256)

- `faiss_store/index.faiss`: `bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f` (unchanged vs M0)
- `bm25_search/bm25_index.json`: `0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08` (unchanged vs M0)
- `data/embeddings.npy`: `b855082c1face9fcbcc05284b43395eca37e8783cba9bb09693f3e06ee31abd5` (unchanged vs M0)

## Raw gate output -- live run (`scripts/verify_m14.py`)

```text
=== Milestone 14 Verification Gate ===
[ OK ] config.ALLOW_LOCAL_LLM_FALLBACK == False
[ OK ] config.RAG_BACKEND == 'gemini'
[FAIL] stray 'nul' file still exists
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
[ OK ] unit tests passed in 15.7s: OK
[ OK ] indices loaded
[ OK ] cross-encoder reranker warm-loaded

[LIVE] Running 28 cases (Gemini-only, local chat blocked)...
  [OK] v3-076[0]  12.5s len=1493 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-080[0]   9.7s len=1025 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-045[0]   5.7s len= 474 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-057[0]   9.6s len=1094 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [503] key2[...qVINDA] model=gemini-3.5-flash-lite attempt=1/3 sleeping 1.4s
  [OK] v3-062[0]  11.3s len= 299 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-105[0]  13.3s len=3752 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-107[0]   6.7s len= 298 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-107[1]   4.5s len= 991 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-106[0]   6.2s len= 558 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-141[0]  13.5s len= 928 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-126[0]   8.2s len=3342 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] v3-121[0]   8.3s len=1200 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [stream] key1[...kej8fA] model=gemini-3.5-flash-lite in-band stream error 503 UNAVAILABLE after 522 chars -> interrupted
  [answer] stream error: in-band stream error 503 UNAVAILABLE after 522 chars -> regenerating (buffered)
  [OK+RETRIED] v3-098[0]  12.9s len=1695 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_hinglish[0]   6.5s len=1656 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_typo[0]   4.7s len=2608 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_followup[0]   7.9s len=4320 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_followup[1]   4.6s len=1474 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_offtopic[0]   4.2s len= 557 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_grade6[0]   6.1s len=1109 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] new_enum_long[0]   4.2s len=2604 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_01[0]   6.5s len=3112 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_02[0]   9.5s len=2374 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_03[0]   9.8s len=3817 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_04[0]   8.2s len=2663 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_05[0]   7.6s len=3981 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_06[0]   4.8s len=1847 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_07[0]   4.5s len=2206 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_08[0]   4.7s len=1426 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_09[0]  13.4s len=3708 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']
  [OK] enum_10[0]   4.9s len=2775 finish=STOP models=['gemini-3.5-flash-lite', 'gemini-3.5-flash-lite']

[LIVE] Testing rag_pipeline.rag_query() (reranked + history, Gemini)...
  [OK] rag_query   3.5s len=3067 finish=STOP model=gemini-3.5-flash-lite
  [OK] rag_query   5.4s len=1048 finish=STOP model=gemini-3.5-flash-lite

[LIVE] Summary: {"agent_turns_total": 30, "agent_ok": 30, "agent_explicit_errors": 0, "bad_finish_reason": 0, "short_non_refusal": 0, "non_gemini_backends": 0, "gemma_used": 0, "stream_recoveries_retried": 1}
[ OK ] live probe clean: 30/30 agent turns OK, 1 recovered via buffered retry, 0 explicit errors

GATE RESULT: FAIL (1 failure(s))
```

## Raw gate output -- after `check_nul_absent()` fix (`scripts/verify_m14.py --skip-live`)

```text
=== Milestone 14 Verification Gate ===
[ OK ] config.ALLOW_LOCAL_LLM_FALLBACK == False
[ OK ] config.RAG_BACKEND == 'gemini'
[ OK ] stray 'nul' file absent
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
[ OK ] unit tests passed in 31.3s: OK
[WARN] live probe skipped (--skip-live)

GATE RESULT: PASS
```
