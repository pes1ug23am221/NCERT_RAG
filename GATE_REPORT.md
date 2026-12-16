# GATE REPORT — Milestone 4a: Gemini Client & Student Profile

Branch: `milestone-4a` (from `milestone-3`)
Date: 2026-12-16
Code: `agent/__init__.py`, `agent/llm_client.py`, `agent/profile.py`,
`tests/test_agent_m4a.py`, `scripts/verify_m4a.py`
Gate command: `.venv/Scripts/python.exe scripts/verify_m4a.py`
Exit code: **0**

## What was done

1. **`agent/llm_client.py`** — thin LLM wrapper over
   `d:/abc/gemini_harness.py` (`_get_pool()`, `KeyPool`, `MODELS`,
   `pool.pick`, 429 rotation via `record_rejected`/`set_cooldown`/
   `record_success`/`pool.exhausted`, `get_daily_stats()`). Sends CUSTOM
   payloads through the pool-selected `(lim.key, model)`; the harness's
   hardcoded `call_gemini` job-description prompt is never used and
   `d:/abc/` is only read. Public API:
   - `generate(prompt, system, ...)` — plain completion.
   - `generate_structured(prompt, system, schema, ...)` — JSON-mode
     (`responseMimeType: application/json` on Gemini,
     `response_format: json_object` on LM Studio) + tolerant JSON parsing
     (think-tag/fence stripping, brace extraction, truncation repair;
     raises `StructuredParseError` on garbage).
   - `stream(prompt, system, ...)` — SSE streaming
     (`streamGenerateContent?alt=sse` on Gemini, `/chat/completions`
     `stream=True` on LM Studio); yields `delta` events then a `done`
     event with full metadata.
   - Every call returns `backend_used` (`"gemini"` | `"lm_studio"`),
     `model`, `tokens` {input/output/total}, and `fallback_reason` when
     the local backend served the request.
   - Per-query token budget (`token_budget`, default 8192): estimated
     input + clamped `max_output_tokens` never exceeds the budget;
     oversized prompts raise `ValueError`. Per-request `timeout_s`
     (default 90 s; 120 s for LM Studio).
   - Automatic fallback to local LM Studio
     (`{LM_STUDIO_BASE_URL}/chat/completions`, `config.LLM_MODEL_NAME`)
     when Gemini init/calls fail or all keys/models are exhausted;
     `allow_fallback=False` propagates the error instead.
2. **`agent/profile.py`** — persistent student profile at
   `~/.ncert_rag/profile.json` (`grade`, `subject`, `stream`), atomic
   writes, tolerant loads (missing/corrupt -> defaults),
   `update_profile()` merge, and `effective_profile(overrides)` for
   per-session overrides that never touch the file.
3. **`tests/test_agent_m4a.py`** — 15 stdlib unittest cases with a fully
   mocked harness/pool/`_call_api`/`_lm_studio_chat` (no network, no keys,
   no `d:/abc` access): fenced/prose-wrapped/think-tag JSON parsing,
   unparseable -> `StructuredParseError`, daily-429 rotation to the next
   key with `pool.exhausted` marking, all-keys-exhausted fallback
   flagging (`backend_used="lm_studio"` + `fallback_reason`),
   `allow_fallback=False` raising, token-budget `ValueError` + output
   clamp, and profile save/load/update/override/corrupt-file cases.
4. **`scripts/verify_m4a.py`** — gate script (ASCII-only): index SHA-256
   vs M0, unittest subprocess, `get_daily_stats()` quota report (harness
   state files copied to a temp `GEMINI_HARNESS_STATE_DIR` so `d:/abc`
   is never written; `sys.dont_write_bytecode` set before import),
   before/after file snapshot of `d:/abc`, and a repo secret scan for
   Gemini-style key patterns plus a `call_gemini()` usage check.

## Raw gate output (`scripts/verify_m4a.py`, exit 0)

```
==============================================================
  MILESTONE 4a VERIFICATION GATE
  repo: D:\a
  python: 3.12.4 (D:\a\.venv\Scripts\python.exe)
==============================================================

=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)

=== 2. UNIT TESTS (tests.test_agent_m4a) ===
  test_bare_json_and_think_tags (tests.test_agent_m4a.TestStructuredParsing.test_bare_json_and_think_tags) ... ok
  test_fenced_json_with_prose (tests.test_agent_m4a.TestStructuredParsing.test_fenced_json_with_prose) ... ok
  test_unparseable_raises (tests.test_agent_m4a.TestStructuredParsing.test_unparseable_raises) ... ok
  test_output_tokens_clamped_to_budget (tests.test_agent_m4a.TestTokenBudget.test_output_tokens_clamped_to_budget) ... ok
  test_oversized_prompt_raises_valueerror (tests.test_agent_m4a.TestTokenBudget.test_oversized_prompt_raises_valueerror) ... ok

  ----------------------------------------------------------------------
  Ran 15 tests in 0.045s

  OK
[ OK ] tests.test_agent_m4a: all tests passed

=== 3. GEMINI get_daily_stats() QUOTA REPORT ===
[INFO] .gemini_keys detected (4 key(s); contents never printed)
{
  "date": "2026-12-16",
  "exhausted": [],
  "per_key": [
    {"key_idx": 0, "rpd_remaining": 29210, "rpd_used": 70, "suffix": "9QCKVg"},
    {"key_idx": 1, "rpd_remaining": 29210, "rpd_used": 70, "suffix": "kej8fA"},
    {"key_idx": 2, "rpd_remaining": 29214, "rpd_used": 66, "suffix": "qVINDA"},
    {"key_idx": 3, "rpd_remaining": 29214, "rpd_used": 66, "suffix": "VYYlsA"}
  ],
  "per_model": {
    "gemini-3-flash-preview":  {"rpd_limit": 76,    "rpd_used": 0},
    "gemini-3.1-flash-lite":   {"rpd_limit": 1960,  "rpd_used": 121},
    "gemini-3.5-flash":        {"rpd_limit": 76,    "rpd_used": 0},
    "gemini-3.5-flash-lite":   {"rpd_limit": 1960,  "rpd_used": 147},
    "gemini-3.6-flash":        {"rpd_limit": 76,    "rpd_used": 0},
    "gemini-3.8-flash":        {"rpd_limit": 76,    "rpd_used": 3},
    "gemma-4-26b-a4b-it":      {"rpd_limit": 56448, "rpd_used": 1},
    "gemma-4-31b-it":          {"rpd_limit": 56448, "rpd_used": 0}
  },
  "timezone": "America/Los_Angeles",
  "total_remaining": 116848,
  "total_rpd_limit": 117120,
  "total_rpd_used": 272
}
[ OK ] quota remaining today: 116848/117120 (used 272); sufficient for M4b/M5 evals
[ OK ] d:/abc unchanged (file snapshot identical before/after)

=== 4. NO API KEYS IN REPO CHANGES ===
[ OK ] scanned 3 changed/untracked repo file(s): no Gemini-style API keys found
[ OK ] agent/llm_client.py: no call_gemini() usage (custom payloads only)
[ OK ] agent/profile.py: no call_gemini() usage (custom payloads only)

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

## Notes for the coordinator

- Quota: 116,848 / 117,120 requests remaining today (272 used). Flash
  models cap at ~19-20 RPD/key (76/model across 4 keys) — enough for
  M4b/M5 eval-sized workloads; `gemini-3.5-flash-lite` (the client's
  default) has ~1,813 requests left today.
- `stream()` does one `pool.pick` per model with 429 rotation; a
  mid-stream transport failure yields an `error` event rather than
  silently switching backends (pre-first-token failures fall back).
- `eval.py` / `gemini_client.py` (M1 eval infra) were left untouched;
  M4b/M5 can migrate them onto `agent/llm_client`.
