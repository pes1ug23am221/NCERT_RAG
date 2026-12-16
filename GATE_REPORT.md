# GATE REPORT — Milestone 6: Fix the Eval Judge & Confidence Intervals

Branch: `milestone-6` (from `milestone-5` @ `fee77a0`)
Date: 2026-12-16
Code: `eval.py`, `scripts/make_eval_comparison.py`,
`scripts/verify_m6.py`, `tests/test_eval_v2.py`
Data: `eval_comparison.md` (regenerated; adds Wilson CI section — the
frozen M2/M3/M5 run JSONs predate M6 so their CI cells show plain values)
Gate command: `python scripts/verify_m6.py`
Exit code: **0** — ALL CHECKS PASSED.

## What was done

1. **Full context to the judge (`eval.py`)** — `judge_answer()` no longer
   clips chunk text at `[:1200]`; it receives the EXACT chunks given to
   the generator. In `--mode agent` that is the pipeline's `sources`
   slice (`merged[:context_k]`, newly exposed by `run_agent_entry`), not
   the wider `retrieved` list used for hit metrics; in `rag` mode it is
   `results[:ANSWER_CONTEXT_K]`, identical to what
   `prompt_template.build_prompt` consumed. Each context block now also
   carries the same `[Book, p. N]`-style `Source:` citation label the
   generator saw (`_citation_label`, mirroring
   `agent/pipeline._citation_label`).
2. **Split judging (`eval.py`)** —
   - *Deterministic refusal rule:* `expect_refusal=False` +
     (`pipeline_refused` from the agent trace OR judge-detected refusal)
     forces `correctness=0` with no LLM override and sets
     `deterministic_false_refusal=True`; refused answers get
     `faithfulness=None` so they are excluded from `faithfulness_mean`.
   - *Deterministic citation check:* `parse_citations` /
     `check_citations` verify every `[Book, p. N]` in the answer against
     the retrieved chunks (book label + `printed_label`/`pdf_idx`) and,
     failing that, against the page store (`data/metadata.json` +
     `data/pages/<book_id>.jsonl`, built once by `get_page_store()`).
     Result: `{n_citations, n_valid, citation_ok, citations[]}` with
     `matched_in` = `retrieved` | `page_store`.
   - *Deterministic keyword check:* `check_required_keywords` honours
     optional `required_keywords` eval-entry fields as case-insensitive
     regex (plain-substring fallback for invalid patterns).
   - *LLM judge:* temperature=0.0, `json_mode=True`, upgraded to
     `DEFAULT_JUDGE = "gemini-3.5-flash"` (stronger non-lite flash; still
     differs from the `gemini-3.5-flash-lite` generator). The judge now
     returns atomic `claims` and eval computes claim-level
     faithfulness = faithful/total (scalar `faithfulness` fallback kept);
     correctness is scored against `expected_answer_points` (falling
     back to `expected_answer`).
3. **Wilson 95% CIs** — `wilson_ci(k, n, z=1.96)` plus
   `_ci_for_binary`; `run_eval` summary now emits `<metric>_ci95`
   ([lo, hi]) for all 11 proportion metrics: hit_at_5/10 (+ `_all`),
   page_hit_at_5/10 (+ `_all`), correctness_mean, faithfulness_mean
   (pooled over atomic claims) and refusal_accuracy.
   `scripts/make_eval_comparison.py` gained a "Proportion metrics —
   Wilson 95% CI" section rendering `value [lo-hi]` per run.
4. **`tests/test_eval_v2.py`** — 16 stdlib unittest cases (fully mocked,
   no network/keys/indices): no `[:1200]` clipping + temperature=0.0,
   deterministic false-refusal correctness=0 (pipeline- and
   judge-detected), expected-refusal not overridden, citation check
   (retrieved / page-store / invalid), keyword check, claim-level
   faithfulness, and Wilson CI math.
5. **`scripts/verify_m6.py`** — gate: M0 SHA-256 hashes, static eval.py
   checks (zero `[:1200]`, judge model, helpers, `*_ci95` keys), unit
   tests, comparison script, clean git status.

## Gate results (`scripts/verify_m6.py`, exit 0)

- SHA-256 of `index.faiss` / `bm25_index.json`: **unchanged vs M0**
  (`bc257472...`, `0d50c74c...`).
- eval.py static checks: **zero `[:1200]` clipping**;
  `DEFAULT_JUDGE=gemini-3.5-flash`; deterministic helpers present;
  `judge_answer` accepts `pipeline_refused`; summary emits `*_ci95`
  for all 11 proportion metrics.
- Unit tests: `tests.test_eval_v2` 16/16 OK; full suite
  `unittest discover tests` **61/61 OK**.
- `make_eval_comparison.py` regenerated `eval_comparison.md` with the
  Wilson 95% CI section.
- git status: only expected M6 deliverables plus the two pre-existing
  untracked docs (`delegation_v2.md`, `EVAL_REPORT_FOR_CLAUDE.md`).

## Raw gate output (`scripts/verify_m6.py`, exit 0)

```
==============================================================
  MILESTONE 6 VERIFICATION GATE
  repo: D:\a
  python: 3.12.4 (C:\Users\purus\AppData\Local\Programs\Python\Python312\python.exe)
==============================================================

=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)

=== 2. eval.py JUDGE STATIC CHECKS ===
[ OK ] zero [:1200] clipping in eval.py
[ OK ] DEFAULT_JUDGE=gemini-3.5-flash (stronger non-lite flash model)
[ OK ] eval.check_citations present
[ OK ] eval.check_required_keywords present
[ OK ] eval.parse_citations present
[ OK ] eval.wilson_ci present
[ OK ] eval.get_page_store present
[ OK ] judge_answer accepts pipeline_refused
[ OK ] summary emits *_ci95 keys for 11 proportion metrics

=== 3a. UNIT TESTS: tests.test_eval_v2 ===
[INFO] $ C:\Users\purus\AppData\Local\Programs\Python\Python312\python.exe -m unittest tests.test_eval_v2 -v
    test_citation_check_bad_page_and_book ... ok
    test_citation_check_page_store_fallback ... ok
    test_citation_check_retrieved ... ok
    test_claim_level_faithfulness ... ok
    test_expected_refusal_not_overridden ... ok
    test_faithfulness_scalar_fallback ... ok
    test_false_refusal_judge_detected ... ok
    test_false_refusal_pipeline ... ok
    test_no_context_clipping ... ok
    test_no_required_keywords ... ok
    test_required_keywords ... ok
    test_required_keywords_missing ... ok
    test_ci_for_binary ... ok
    test_wilson_ci_bounds ... ok
    test_wilson_ci_empty ... ok
    test_wilson_ci_known_value ... ok
    ----------------------------------------------------------------------
    Ran 16 tests in 0.011s
    OK
[ OK ] tests.test_eval_v2 passed

=== 3b. UNIT TESTS: full suite (unittest discover) ===
[INFO] $ C:\Users\purus\AppData\Local\Programs\Python\Python312\python.exe -m unittest discover tests
    [RERANK] loaded cross-encoder 'cross-encoder/ms-marco-TinyBERT-L-2-v2' on CPU (max_length=512)
    ----------------------------------------------------------------------
    Ran 61 tests in 71.707s
    OK
[ OK ] full unit test suite passed

=== 4. scripts/make_eval_comparison.py ===
[INFO] $ C:\Users\purus\AppData\Local\Programs\Python\Python312\python.exe scripts/make_eval_comparison.py
    wrote D:\a\eval_comparison.md
[ OK ] eval_comparison.md contains Wilson 95% CI section

=== 5. GIT STATUS (expected M6 files only) ===
[ OK ] git status clean: 8 path(s), all expected M6 deliverables or pre-existing untracked docs
    - EVAL_REPORT_FOR_CLAUDE.md (pre-existing untracked)
    - GATE_REPORT.md
    - delegation_v2.md (pre-existing untracked)
    - eval.py
    - eval_comparison.md
    - scripts/make_eval_comparison.py
    - scripts/verify_m6.py
    - tests/test_eval_v2.py

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

Full untruncated output: `verify_m6.log`. (Unit-test stderr noise from
the mocked m4a suite and the TinyBERT load warning is expected and was
trimmed above for readability; the log has it verbatim.)

## Notes / scope boundaries

- No retrieval, agent, or prompt behaviour was changed; only the eval
  judge path, summary metrics and the comparison script.
- No new eval run was executed in M6 (the frozen M2/M3/M5 JSONs predate
  the new judge fields; M9 will re-run all three pipelines with the
  fixed `eval.py`). `eval_comparison.md` CI cells for those runs show
  plain values until re-run.
- `delegation_v2.md` and `EVAL_REPORT_FOR_CLAUDE.md` were already
  untracked before M6 and are intentionally left uncommitted.
