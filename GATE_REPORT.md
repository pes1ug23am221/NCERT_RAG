# GATE REPORT — Milestone 8: Pooled Gating & Partial-Answer Synthesis

Branch: `milestone-8` (from `milestone-7` @ `959b402`)
Date: 2026-12-18
Code: `agent/pipeline.py`, `config.py`, `eval_tune_v2.json`,
`eval_tune_m8_scores.json`, `tuning_roc_m8.md`,
`tests/test_gating_m8.py`, `tests/test_agent_m4b.py`,
`tests/test_fast_path_m7.py`, `scripts/tune_m8.py`,
`scripts/verify_m8.py`
Gate command: `python scripts/verify_m8.py`
Exit code: **0** — ALL CHECKS PASSED.

## What was done

1. **`eval_tune_v2.json` (35 queries)** — the 20 `eval_tune.json`
   entries plus 15 new ones: 8 cross-grade, 5 cross-subject, 2
   multi-part answerable queries and 2 out-of-corpus refusals, all
   grounded in real books from `data/metadata.json` (76-book corpus,
   ZERO Maths). `eval_test.json` was never touched (verified
   byte-identical to `milestone-7`).
2. **Pooled evidence gate (`agent/pipeline.py`)** — the per-sub-query
   `all(scores) >= -1.65` cutoff is replaced by `_pooled_evidence()`:
   the max `rerank_score` across ALL retrieved chunks from ALL
   sub-queries (plus a top-5 mean diagnostic) is mapped by
   `_evidence_band()` to `accept` / `borderline` / `reject` against
   `ACCEPT_THRESHOLD` / `REJECT_THRESHOLD`.
3. **ROC calibration (`scripts/tune_m8.py` -> `tuning_roc_m8.md`)** —
   pooled-max scores for all 35 tune queries (31 answerable, 4
   refusal): ACCEPT = **-1.6397** (Youden J = 0.9032, TPR = 0.9032,
   FPR = 0.0); REJECT = **-6.3698** (keeps TPR = 1.0 — every
   answerable query scores above it). The overlap region
   (-6.27 .. -1.64) contains both answerable and refusal queries, so
   the borderline band [-6.3698, -1.6397) routes to ONE Gemini
   structured sufficiency check (`_SUFFICIENCY_SCHEMA`, tag
   `sufficiency`); failures count as insufficient. Wired into
   `config.py` as `AGENT_ACCEPT_THRESHOLD` / `AGENT_REJECT_THRESHOLD`.
4. **Partial-answer synthesis** — `_ANSWER_SYSTEM` now instructs the
   generator to answer EVERY supported part with `[Book, p. N]`
   citations, state plainly when the books do not explicitly connect
   two ideas (presenting each side separately), and reserve the canned
   refusal for zero-evidence cases. Canned `REFUSAL_ANSWER` is now
   emitted only below REJECT after the single retry, or on a negative
   borderline check.
5. **Fast path** — the cheap M7 gate now uses the same pair: best score
   `>= ACCEPT` answers directly, `< REJECT` refuses with zero LLM
   calls, borderline escalates to the router (which runs the Gemini
   check). Legacy `threshold=` kwarg maps to accept with
   `reject = threshold - FAST_REFUSAL_MARGIN` for backward
   compatibility.
6. **Tests** — `tests/test_gating_m8.py` (11 cases): pooled max across
   sub-queries, band boundaries, borderline LLM check
   (sufficient/insufficient/failure), partial-answer prompt contents.
   `tests/test_agent_m4b.py` FakeLLM learned the sufficiency schema;
   three tests updated for pooled/borderline semantics (weak scores
   moved below the reject floor; the old all() coverage test became a
   pooled-rescue test). `tests/test_fast_path_m7.py` low-confidence
   test updated: borderline reuse now ends in the sufficiency check.

## Gate results (`scripts/verify_m8.py`, exit 0)

- Index SHA-256 unchanged vs M0 for `index.faiss` and
  `bm25_index.json`.
- `tests.test_gating_m8`: 11/11 pass; full `unittest discover`: 87/87
  pass (M2-M7 regression included).
- `tuning_roc_m8.md` present with ROC table + chosen thresholds;
  `eval_tune_m8_scores.json` has all 35 rows; `eval_tune_v2.json`
  has 35 unique entries, 4 refusals, zero Maths books;
  `eval_test.json` byte-identical to milestone-7.
- Pipeline defaults resolve to the calibrated config thresholds;
  borderline band and partial-answer prompt verified in code.
- `git status` clean: only expected M8 files plus the two
  pre-existing untracked docs.

## Raw gate output (`scripts/verify_m8.py`, exit 0)

```
==============================================================
  MILESTONE 8 VERIFICATION GATE
  repo: D:\a
  python: 3.12.4 (D:\a\.venv\Scripts\python.exe)
==============================================================

=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)

=== 2a. UNIT TESTS: tests.test_gating_m8 ===
[INFO] $ D:\a\.venv\Scripts\python.exe -m unittest tests.test_gating_m8 -v
    [WARN] sufficiency check failed: gemini down

    test_borderline_check_failure_is_conservative (tests.test_gating_m8.TestBorderlineSufficiencyCheck.test_borderline_check_failure_is_conservative)
    A raising sufficiency call counts as insufficient. ... ok
    test_borderline_insufficient_refuses (tests.test_gating_m8.TestBorderlineSufficiencyCheck.test_borderline_insufficient_refuses) ... ok
    test_borderline_sufficient_answers_with_one_llm_check (tests.test_gating_m8.TestBorderlineSufficiencyCheck.test_borderline_sufficient_answers_with_one_llm_check) ... ok
    test_answer_system_prompt_is_partial_answer (tests.test_gating_m8.TestPartialAnswerPrompt.test_answer_system_prompt_is_partial_answer) ... ok
    test_streamed_answer_uses_partial_prompt (tests.test_gating_m8.TestPartialAnswerPrompt.test_streamed_answer_uses_partial_prompt) ... ok
    test_empty_results_give_none_max (tests.test_gating_m8.TestPooledEvidence.test_empty_results_give_none_max) ... ok
    test_evidence_band_boundaries (tests.test_gating_m8.TestPooledEvidence.test_evidence_band_boundaries) ... ok
    test_pooled_max_across_subqueries (tests.test_gating_m8.TestPooledEvidence.test_pooled_max_across_subqueries) ... ok
    test_all_weak_subqueries_retry_once_then_refuse (tests.test_gating_m8.TestPooledGating.test_all_weak_subqueries_retry_once_then_refuse) ... ok
    test_legacy_threshold_kwarg_keeps_binary_band (tests.test_gating_m8.TestPooledGating.test_legacy_threshold_kwarg_keeps_binary_band)
    threshold=0.5 -> accept 0.5, reject -0.5 (threshold - margin); ... ok
    test_one_strong_subquery_rescues_weak_sibling (tests.test_gating_m8.TestPooledGating.test_one_strong_subquery_rescues_weak_sibling)
    Old all() gate refused when ANY sub-query was weak; pooled max ... ok

    ----------------------------------------------------------------------
    Ran 11 tests in 0.003s

    OK
[ OK ] tests.test_gating_m8 passed

=== 2b. UNIT TESTS: full suite (unittest discover) ===
[INFO] $ D:\a\.venv\Scripts\python.exe -m unittest discover tests
      [503] key0[...ke-key] model=m-lite attempt=1/3 sleeping 1.2s
      [503] key0[...ke-key] model=m-lite attempt=2/3 sleeping 2.1s
      [503] key0[...ke-key] model=m-lite attempt=3/3 failover budget exhausted -> next model
    [WARN] sufficiency check failed: gemini down
    [RERANK] loaded cross-encoder 'cross-encoder/ms-marco-TinyBERT-L-2-v2' on CPU (max_length=512)

    ...................................................................................Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

    Loading weights:   0%|          | 0/41 [00:00<?, ?it/s]
    Loading weights: 100%|??????????| 41/41 [00:00<00:00, 4947.39it/s]
    ....
    ----------------------------------------------------------------------
    Ran 87 tests in 28.265s

    OK
[ OK ] full unit test suite passed (incl. M2-M7 regression)

=== 3. CALIBRATION ARTIFACTS + EVAL-SET INTEGRITY ===
[ OK ] tuning_roc_m8.md present with thresholds + ROC table
[ OK ] eval_tune_m8_scores.json has 35 scored queries
[ OK ] eval_tune_v2.json: 35 unique entries (4 expect_refusal)
[ OK ] eval_tune_v2.json: zero Maths expected_books
[INFO] $ git show milestone-7:eval_test.json
[INFO] $ git hash-object eval_test.json
[INFO] $ git rev-parse milestone-7:eval_test.json
[ OK ] eval_test.json identical to milestone-7 (untouched)

=== 4. PIPELINE WIRING SANITY ===
[ OK ] default thresholds accept=-1.6397 reject=-6.3698 (match config)
[ OK ] borderline Gemini sufficiency schema wired
[ OK ] partial-answer synthesis prompt wired
[ OK ] _pooled_evidence pools across sub-queries
[ OK ] borderline band maps correctly with calibrated thresholds

=== 5. GIT STATUS (expected M8 files only) ===
[ OK ] git status clean: 12 path(s), all expected M8 deliverables or pre-existing untracked docs
    - EVAL_REPORT_FOR_CLAUDE.md (pre-existing untracked)
    - agent/pipeline.py
    - config.py
    - delegation_v2.md (pre-existing untracked)
    - eval_tune_m8_scores.json
    - eval_tune_v2.json
    - scripts/tune_m8.py
    - scripts/verify_m8.py
    - tests/test_agent_m4b.py
    - tests/test_fast_path_m7.py
    - tests/test_gating_m8.py
    - tuning_roc_m8.md

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

## Notes / scope boundaries

- The ROC shows the pooled-max score alone does NOT perfectly separate
  the classes: the weakest answerable query (t05, -6.27) overlaps the
  refusal band, and the strongest refusal (t20, -1.68) sits inside the
  borderline band. This overlap is exactly what the borderline Gemini
  sufficiency check is for; ACCEPT was chosen at FPR = 0 (no refusal
  auto-accepted) and REJECT at TPR = 1.0 (no answerable query auto-
  refused), maximising recall on the accept side to fix the M4b
  over-refusal defect.
- Calibration used the raw question as a single sub-query proxy;
  `_pooled_evidence` pools identically once the router splits
  multi-part queries, so the semantics carry over.
- `AGENT_SUFFICIENCY_THRESHOLD` (-1.65) is retained in config for
  backward compatibility; the pipeline now reads the ACCEPT/REJECT pair.
- Milestone 9 (sealed 45-query benchmark) was NOT started.
