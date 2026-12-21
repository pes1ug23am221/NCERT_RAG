# GATE_REPORT.md -- Milestone 15

Eval harness fixes on branch `milestone-15` (branched from `milestone-14` @ `7909c27`).

Gate command: `.venv/Scripts/python.exe -u scripts/verify_m15.py` -> **exit 0 -- GATE RESULT: PASS**.

## What was changed

1. **`eval.py`**
   - Injects `entry["history"]` in `rag` mode via `rag_pipeline._history_parts()` (`--no-history` disables it).
   - Adds optional `--cleanup` flag in `rag` mode (prepares E2 benchmark arm).
   - Hardens `judge_answer()`: pinned judge model (`pin_judge=True` default; `--no-pin-judge` overrides), `_parse_judge_json()` tolerant JSON repair + regex recovery, up to 2 retries on parse error or non-`STOP` `finish_reason`, rejects non-`STOP` on final attempt.
   - Adds windowed Page Hit metrics (`page_hit_at_{5,10,12}_w{1,3}` + summary aggregates and Wilson 95% CIs) and multi-page gold `source.pdf_idx_set` support.
   - Adds `generate_answer_with_fallback_meta()` (retries once with doubled `max_output_tokens` on `MAX_TOKENS`), per-query `finish_reason`, `truncated`, `retries`, `history_used`, `cleanup_used`, summary `n_truncated`, `truncation_rate`, `judge_model_counts`, `n_judge_unavailable`.
   - CLI exits non-zero on fallback contamination (`2`) or truncation (`3`).
2. **`gemini_client.py`**
   - Adds `pin_model: bool = False` to `gemini_generate()` / `_gemini_generate_once()` so pinned judges never silently switch models.
3. **`rag_pipeline.py`**
   - Fixes index-cache bug: `load_index_if_exists()` now syncs `faiss_store._index = faiss_store.vector_store._index` so `hybrid_search()` stops reloading FAISS + BM25 from disk on every query.
4. **`tests/test_judge_neg_controls.py`**
   - Uses `eval.DEFAULT_JUDGE` (`gemini-3.1-flash-lite`) instead of hardcoded unavailable thinking model `gemini-3.5-flash`. **5/5 fabrications caught (`faithfulness=0.0`, 7.4s).**
5. **`tests/test_harness_m15.py`** -- 5 mocked unit tests covering judge JSON repair, retry/pinning, `pin_model`, `MAX_TOKENS` retry, history injection, windowed Page Hit, `pdf_idx_set`, and truncation tracking.
6. **`scripts/m15_rejudge_and_tier_check.py`** -> `m15_judge_audit.json`:
   - All **5/5** dropped McNemar pairs from M13 recovered on pinned `gemini-3.1-flash-lite`:
     `v3-032=1`, `v3-092=1`, `v3-096=0`, `v3-109=1` (baseline), `v3-007=1` (reranked); all `faith=1.0`.
   - Cross-model agreement (`n=50`): **49/50 (98.0%)** between `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` (only disagreement: `v3-076`, the old M13 truncated answer).
   - Caveat: non-lite `gemini-3.5-flash` timed out and `gemini-3-flash-preview` repeatedly hit `finishReason=MAX_TOKENS` from thinking tokens on 1024/1536 output budgets, so both were excluded from judging.

## Raw gate output (`scripts/verify_m15.py`)

```text
=== Milestone 15 Verification Gate ===
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
[ OK ] unit tests passed: OK
[ OK ] dropped McNemar pairs rejudged: 5/5
[ OK ] cross-tier check: 49/50 (98.0%) gemini-3.5-flash-lite vs gemini-3.1-flash-lite
[ OK ] eval_m15_smoke_rag.json: n=20, 0 fallback, 0 truncated, pinned judge, w1=0.842, w3=0.842, jmodels={'gemini-3.1-flash-lite': 20}
[ OK ] eval_m15_smoke_agent.json: n=20, 0 fallback, 0 truncated, pinned judge, w1=0.947, w3=0.947, jmodels={'gemini-3.1-flash-lite': 20}

GATE RESULT: PASS
```
