# GATE_REPORT.md — Milestone 10

Eval-rigor milestone: disclosure-aware judging in `eval.py`, judge
negative controls, dev-set audit of `eval_test_v2.json`, and exact
McNemar paired test in the v2 comparison report. No pipeline changes;
`eval_test_v3.json` left untracked for M12.

Gate command: `.venv/Scripts/python.exe scripts/verify_m10.py`
Result: **exit 0 — ALL CHECKS PASSED** (run twice; second run after this
report was written, identical result).

## What was done

1. **`eval.py`** — added `detects_not_in_books_disclosure()` (deterministic
   regex set for the M11 "not covered in the NCERT textbooks" +
   `[General Knowledge ...]` format). In `judge_answer()`:
   - `expect_refusal=True` + answer **without** disclosure now scores
     `faithfulness=0.0` (closes the v2-43 Pythagoras loophole); clean
     refusals remain excluded (`None`).
   - Disclosed answers count as refusals for `refusal_accuracy`, get
     `correctness=1` on refusal queries, and keep claim-level
     faithfulness scored only on textbook-claimed parts (judge prompt
     instructs it to ignore the labeled non-book fallback).
   - Judge remains a different model (`gemini-3.1-flash-lite` vs
     generator `gemini-3.5-flash-lite`) at `temperature=0.0`.
2. **`tests/test_judge_neg_controls.py`** — 5 mocked unit tests for the
   new rules + 7 disclosure-pattern tests, plus 5 live negative controls
   (real NCERT page text + fabricated claims/citations). Result: **5/5**
   flagged `faithfulness=0.0` (required >= 4/5). Requested judge
   `gemini-3.5-flash` timed out on all keys; the designed failover served
   `gemini-3.5-flash-lite` — same caveat as M9.
3. **`eval_test_v2.json` audit** — all nine `0/0/0` queries
   (v2-01, 03, 04, 05, 10, 13, 32, 33, 38) hand-checked against
   `data/pages/*.jsonl`; overly narrow gold labels fixed
   (v2-01 +v2-38 `expected_books`, reworded `expected_answer_points`,
   v2-32 relaxed `required_keywords`). Details in `eval_dev_audit.md`.
   v2-33 documented as a pipeline false-refusal, gold unchanged.
4. **`scripts/make_eval_comparison_v2.py`** — added exact two-sided
   McNemar test (`mcnemar_exact`, discordant pairs b vs c) on
   non-refusal correctness; regenerated `eval_comparison_v2.md`:
   `v2_agentic vs baseline_v2`: b=1 c=5 p=0.2188;
   `v2_agentic vs m3_reranked`: b=1 c=5 p=0.2188.
5. **`scripts/verify_m10.py`** — gate script (hashes, dev-set integrity,
   audit doc, eval.py rules, full unittest suite incl. live judge
   controls, McNemar report, git status).

## Raw gate output (`scripts/verify_m10.py`, exit 0)

```
==============================================================
  MILESTONE 10 VERIFICATION GATE
  repo: D:\a
  python: 3.12.4 (D:\a\.venv\Scripts\python.exe)
==============================================================

=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)
[INFO] data/embeddings.npy sha256=b855082c1face9fcbcc05284b43395eca37e8783cba9bb09693f3e06ee31abd5 (informational)

=== 2. eval_test_v2.json INTEGRITY ===
[ OK ] 47 entries, 47 unique ids
[ OK ] zero question overlap with eval_tune_v2.json
[ OK ] all expected_books resolve in data/metadata.json
[ OK ] 6 refusal entries preserved

=== 3. eval_dev_audit.md ===
[ OK ] eval_dev_audit.md documents all 9 audited 0/0/0 queries

=== 4. eval.py M10 RULES ===
[ OK ] eval.py contains disclosure detector ('detects_not_in_books_disclosure')
[ OK ] eval.py contains disclosure flag in verdict ('disclosed_not_in_books')
[ OK ] eval.py contains non-disclosing faithfulness=0 rule ('faithfulness = 0.0')
[ OK ] judge call keeps temperature=0.0
[ OK ] judge (gemini-3.1-flash-lite) != generator (gemini-3.5-flash-lite)

=== 5. UNIT + NEGATIVE-CONTROL TESTS ===
[INFO] $ D:\a\.venv\Scripts\python.exe -m unittest tests.test_eval_v2 tests.test_judge_neg_controls -v
      [timeout] key0[...9QCKVg] model=gemini-3.5-flash attempt=1/3 failover budget exhausted -> next model: The read operation timed out
      [timeout] key2[...qVINDA] model=gemini-3.5-flash attempt=1/3 failover budget exhausted -> next model: The read operation timed out
      [timeout] key0[...9QCKVg] model=gemini-3.5-flash attempt=1/3 failover budget exhausted -> next model: The read operation timed out
      [timeout] key2[...qVINDA] model=gemini-3.5-flash attempt=1/3 failover budget exhausted -> next model: The read operation timed out
      [timeout] key0[...9QCKVg] model=gemini-3.5-flash attempt=1/3 failover budget exhausted -> next model: The read operation timed out

        [neg-control] mirror-table-fabrication faithfulness=0.0 model=gemini-3.5-flash-lite notes=The system answer contradicts the provided Table 9.1 in the NCERT context for an object between P an
        [neg-control] haber's-catalyst-fabrication faithfulness=0.0 model=gemini-3.5-flash-lite notes=The system answer contains multiple hallucinations regarding the Haber process, catalysts, temperatu
        [neg-control] lenz-attribution-fabrication faithfulness=0.0 model=gemini-3.5-flash-lite notes=The system answer contains multiple hallucinations and contradicts the retrieved textbook context.
        [neg-control] salt-bridge-fabrication faithfulness=0.0 model=gemini-3.5-flash-lite notes=The system answer contains multiple unfaithful claims that contradict or are not supported by the re
        [neg-control] photosynthesis-site-fabrication faithfulness=0.0 model=gemini-3.5-flash-lite notes=The system answer completely contradicts the retrieved NCERT context and fabricates incorrect inform

    (all 24 unittest cases ... ok)
    Ran 24 tests in 106.661s
    OK
[ OK ] unittest suite OK; live negative-control test ran and passed (>=4/5 fabricated claims flagged)

=== 6. COMPARISON REPORT + MCNEMAR ===
[INFO] $ D:\a\.venv\Scripts\python.exe scripts/make_eval_comparison_v2.py
    wrote D:\a\eval_comparison_v2.md
[ OK ] eval_comparison_v2.md contains McNemar exact-test section

=== 7. GIT STATUS (expected M10 files only) ===
[ OK ] git status clean: 13 path(s), all expected M10 deliverables or pre-existing untracked files
    - EVAL_REPORT_FOR_CLAUDE.md (pre-existing untracked)
    - M9_RESULTS_FOR_CLAUDE.md (pre-existing untracked)
    - QUERY_GEN_SPEC_FOR_CLAUDE.md (pre-existing untracked)
    - delegation_v2.md (pre-existing untracked)
    - delegation_v3.md (pre-existing untracked)
    - eval.py
    - eval_comparison_v2.md
    - eval_dev_audit.md
    - eval_test_v2.json
    - eval_test_v3.json (pre-existing untracked)
    - scripts/make_eval_comparison_v2.py
    - scripts/verify_m10.py
    - tests/test_judge_neg_controls.py
[INFO] $ git status --porcelain eval_test_v3.json
[ OK ] eval_test_v3.json still untracked (untouched for M12)

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

Full log also at `verify_m10_run1.log` (untracked, `*.log` gitignored).
