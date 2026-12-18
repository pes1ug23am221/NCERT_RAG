# GATE_REPORT.md — Milestone 13

Final 3-way sealed benchmark on `eval_test_v3.json` (150 queries: 130
answerable + 20 out-of-corpus incl. 10 near-domain refusals), comparing
`baseline` (hybrid RRF top-12, rerank OFF), `reranked` (M11 winner:
TinyBERT-L-2 top-12 + verbatim page expansion) and `v3_agentic`
(`--mode agent` AgentPipeline). Generator `gemini-3.5-flash-lite`,
judge `gemini-3.1-flash-lite` (distinct model; 1,954 RPD at start).
All runs: TOP_K=12, ANSWER_CONTEXT_K=12, retrieval k=12.

Gate command: `python scripts/verify_m13.py` -> **exit 0 — ALL CHECKS PASSED**

## What was done

1. **`eval.py`** — added Hit@12 book/page metrics (`hit_at_12`,
   `page_hit_at_12` + summary aggregates and Wilson CIs) and per-query
   LLM-call/token accounting for rag mode (previously agent-only).
   `generate_answer_with_fallback` now also returns
   `usageMetadata.totalTokenCount`. Backward compatible.
2. **`scripts/run_eval_v3.py`** — runs the three configs on
   `eval_test_v3.json` with live tee'd logs (`eval_v3_*.log`), setting
   `config.RERANK_ENABLED` / `EXPANSION_ENABLED` / `TOP_K` /
   `ANSWER_CONTEXT_K` per arm. Judge fixed to `gemini-3.1-flash-lite`.
3. **Three eval runs** — `eval_v3_baseline.json`,
   `eval_v3_reranked.json`, `eval_v3_agentic.json`; each evaluated all
   150 queries with **0 LM Studio fallback contamination**.
4. **`scripts/make_eval_comparison_v3.py`** -> `eval_comparison_v3.md`:
   correctness, Hit@5/Hit@12 book + page, faithfulness pooled over all
   non-disclosing outputs, disclosure accuracy split refusal_far /
   refusal_near, Wilson 95% CIs, exact two-sided McNemar p-values
   (v3_agentic vs baseline and vs reranked, on correctness and on
   refusal_correct), latency p50/p95 (TTFT + total) and LLM
   calls/tokens per query.
5. **`README.md`** — updated to the final M11+ architecture (no TinyBERT
   veto, LLM query cleanup, 12-page context, disclose-and-answer,
   grounded arithmetic/synthesis) and added the M13 benchmark summary.
6. **`scripts/verify_m13.py`** — gate: 150 queries per run, 0 fallback,
   judge-model mix, comparison report present, index SHA-256 vs M0,
   clean git status.

## Headline results (from eval_comparison_v3.md)

| Metric | baseline | reranked | v3_agentic |
|---|---:|---:|---:|
| Correctness (non-refusal) | 82.5% | 84.5% | 86.9% |
| Hit@5 book | 93.8% | 93.8% | 98.5% |
| Hit@12 book | 96.2% | 96.2% | 99.2% |
| Page Hit@12 | 68.5% | 73.1% | 69.2% |
| Faithfulness (all non-disclosing, claim-pooled) | 99.8% (429/430) | 100.0% (463/463) | 99.8% (579/580) |
| Disclosure accuracy far/near/all | 100% / 100% / 100% | 100% / 100% / 100% | 100% / 100% / 100% |
| p50 / p95 total latency (s) | 1.42 / 2.71 | 2.11 / 3.20 | 3.66 / 7.00 |
| p50 / p95 TTFT (s, streamed) | n/a | n/a | 1.02 / 1.33 |
| LLM calls / query | 1.00 | 1.00 | 2.37 |
| Generator tokens (total) | 532,187 | 1,209,030 | 1,293,303 |

McNemar exact two-sided p-values (correctness, non-refusal queries;
n pairs = 126 vs baseline, 129 vs reranked — 4-5 queries had
judge-side `correctness=None` after judge-call errors):

- v3_agentic vs baseline: b=16, c=10, **p = 0.3269**
- v3_agentic vs reranked: b=15, c=11, **p = 0.5572**
- Disclosure pairs: 0 discordant in both comparisons (all 20/20 correct
  in every run) -> p n/a.

Interpretation for the coordinator gate: the agentic pipeline's
correctness edge is **not statistically significant** (p > 0.05 vs both
baselines) despite better book-level retrieval (Hit@12 99.2% vs 96.2%)
and perfect disclosure; it costs ~2.4x LLM calls/query and ~2.5x p50
latency. Whether `v3_agentic` "earns its keep" is a merge decision for
the coordinator; all evidence is in `eval_comparison_v3.md`.

## Judge model accounting

450 judge calls total: `gemini-3.1-flash-lite` 425 (94.4%),
`gemini-3.5-flash-lite` 19, `gemini-3-flash-preview` 1, `error` 5
(judge call exceptions; those queries carry `correctness=None` and are
excluded from paired tests). Requested-judge share >= 90% gate: PASS.

## Raw outputs

### `python scripts/run_eval_v3.py all` (per-run summaries)

```
baseline | n 150 | fallback 0 | corr 0.8254 | faith 0.9979 | hit5 0.9385
         | hit12 0.9615 | ph5 0.5077 | ph12 0.6846 | ref 1.0
         | lat50 1.42 | lat95 2.71 | calls 1.0 | tok 532187
reranked | n 150 | fallback 0 | corr 0.8450 | faith 1.0    | hit5 0.9385
         | hit12 0.9615 | ph5 0.5615 | ph12 0.7308 | ref 1.0
         | lat50 2.11 | lat95 3.20 | calls 1.0 | tok 1209030
agentic  | n 150 | fallback 0 | corr 0.8692 | faith 0.9846 | hit5 0.9846
         | hit12 0.9923 | ph5 0.5692 | ph12 0.6923 | ref 1.0
         | lat50 3.66 | lat95 7.00 | ttft50 1.024 | calls 2.373
         | tok 1293303
```

(Full per-query logs: `eval_v3_baseline.log`, `eval_v3_reranked.log`,
`eval_v3_agentic.log` — intentionally left untracked.)

### `python scripts/verify_m13.py`

```
==============================================================
  MILESTONE 13 VERIFICATION GATE - sealed v3 benchmark
  repo: D:\a
  python: 3.12.4 (C:\Users\purus\AppData\Local\Programs\Python\Python312\python.exe)
==============================================================

=== 1-3. EVAL RUN OUTPUTS (150 queries, 0 fallback, judge) ===
[ OK ] baseline: 150 per_query rows
[ OK ] baseline: all 150 eval_test_v3 ids evaluated
[ OK ] baseline: 0 LM Studio fallback contamination (all backends gemini)
[ OK ] reranked: 150 per_query rows
[ OK ] reranked: all 150 eval_test_v3 ids evaluated
[ OK ] reranked: 0 LM Studio fallback contamination (all backends gemini)
[ OK ] agentic: 150 per_query rows
[ OK ] agentic: all 150 eval_test_v3 ids evaluated
[ OK ] agentic: 0 LM Studio fallback contamination (all backends gemini)
[INFO] judge model distribution over 450 calls: {'gemini-3.1-flash-lite': 425, 'gemini-3.5-flash-lite': 19, 'error': 5, 'gemini-3-flash-preview': 1}
[ OK ] requested judge gemini-3.1-flash-lite used on 425/450 (94.4%) judge calls

=== 4. eval_comparison_v3.md PRESENT ===
[ OK ] eval_comparison_v3.md present (8049 chars) with all required sections

=== 5. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)

=== 6. GIT STATUS (expected M13 files + untracked logs/docs) ===
[ OK ] git status clean: 14 path(s), all expected M13 deliverables, untracked *.log, or pre-existing docs
    - EVAL_REPORT_FOR_CLAUDE.md (pre-existing untracked)
    - M9_RESULTS_FOR_CLAUDE.md (pre-existing untracked)
    - QUERY_GEN_SPEC_FOR_CLAUDE.md (pre-existing untracked)
    - README.md
    - delegation_v2.md (pre-existing untracked)
    - delegation_v3.md (pre-existing untracked)
    - eval.py
    - eval_comparison_v3.md
    - eval_v3_agentic.json
    - eval_v3_baseline.json
    - eval_v3_reranked.json
    - scripts/make_eval_comparison_v3.py
    - scripts/run_eval_v3.py
    - scripts/verify_m13.py
[ OK ] all 5 coordinator docs remain untracked

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

(Note: `GATE_REPORT.md` itself is added at commit time; `*.log` files are
covered by `.gitignore`/left untracked per the brief.)
