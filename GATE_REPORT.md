# GATE_REPORT.md — Milestone 11

Pipeline milestone: removed the TinyBERT REJECT/ACCEPT veto, added LLM
query cleanup for retrieval, raised context to 12 pages with balanced
sub-query slots, disclose-and-answer fallback, synthesis-prompt updates,
and explicit class/scope handling for cross-grade queries.
`eval_test_v3.json` left untracked for M12.

Gate command: `python scripts/verify_m11.py`
Result: **exit 0 — ALL CHECKS PASSED**.

## What was done

1. **`config.py`** — `TOP_K=12`, `ANSWER_CONTEXT_K=12`,
   `RERANK_KEEP_CHUNKS=12`, `RERANK_TOP_K=12`, `AGENT_RETRIEVAL_K=24`,
   `ANSWER_TOKEN_BUDGET=40000` (12 verbatim pages overflow the default
   8192-token budget), `NEAR_ZERO_DENSE_SCORE=0.05`,
   `NEAR_ZERO_BM25_SCORE=0.5`. `AGENT_ACCEPT_THRESHOLD` /
   `AGENT_REJECT_THRESHOLD` deleted.
2. **`agent/router.py`** — added `CLEANUP_SYSTEM`, `CLEANUP_SCHEMA` and
   `cleanup_search_query()`: one lightweight structured LLM call rewrites
   the raw student message into clean FAISS+BM25 search terms (strips
   profile chatter, normalizes typos/Hinglish). Retrieval-only; the
   original query + profile still go to the answer generator.
3. **`agent/pipeline.py`** — TinyBERT veto/gating removed entirely
   (`_pooled_evidence`/`_evidence_band`/`REFUSAL_ANSWER` kept only as
   compat aliases). The ONLY pre-LLM skip is `_near_zero_evidence`,
   which fires solely when BOTH dense cosine AND BM25 are near zero.
   Router triggers now also fire on non-empty SessionMemory + elliptical
   query, multi-part/comparison, and explicit cross-class intent.
   Disclose-and-answer prompt: uncovered questions get the exact
   "This topic is not covered in the NCERT textbooks in this collection."
   line plus a labeled `[General Knowledge - Not from NCERT Textbooks]`
   fallback. `_merge_balanced` gives every sub-query balanced slots in
   the 12-page verbatim context. `_explicit_classes` /
   `_filters_for_query` honour "Class N"/"grade N" inside each
   sub-query, and `_scope_stripped_query` removes those scope words from
   the search text (they are filter metadata; keeping them diluted the
   dense+BM25 match — verified on v2-03, where it had pushed the
   Calvin-cycle pages below the context cutoff). Answer stream uses
   `temperature=0.0`, `max_output_tokens=2048` (12-page comparisons were
   truncating at 1024 tokens before reaching later excerpts).
4. **`eval.py` / `agent_cli.py`** — `ANSWER_CONTEXT_K` read via
   `getattr(config, ..., 12)`; CLI trace print covers the new
   `query_cleanup`/`evidence` keys.
5. **A/B reranker decision** (`scripts/tune_m11_ab.py`,
   retrieval-only on `eval_test_v2.json`, k=12): RRF top-12 without
   reranker page Hit@12 = **0.7561** vs TinyBERT-reranked top-12 =
   **0.8049** (book Hit@12 0.872 both). TinyBERT ordering kept →
   `RERANK_ENABLED=True` unchanged. Raw output in `eval_m11_ab.json`.
6. **`scripts/dev_check_m11.py`** — live check of v2-01 (profile
   chatter + salt bridge), v2-03 (Class 10+11 photosynthesis), v2-28
   (refraction disclosure + GK fallback), v2-33 (mirror formula
   arithmetic), v2-39 (typo), v2-40 (Hinglish). Result: **6/6 PASS**,
   all answers gemini-backed, `dev_check_m11.json` saved.
7. **Tests** — `tests/test_v3_pipeline_m11.py` (30 cases: veto deleted,
   near-zero skip, disclose-and-answer prompt, cleanup, triggers,
   explicit-class filters + scope stripping, balanced merge, synthesis
   prompt); m4b/m7/m8/reranker_m3 updated to M11 semantics.
   `python -m unittest discover -s tests` → **128 tests, OK**.

## Raw gate output (`scripts/verify_m11.py`, exit 0)

```
==============================================================
  MILESTONE 11 VERIFICATION GATE
  repo: D:\a
  python: 3.12.4 (C:\Users\purus\AppData\Local\Programs\Python\Python312\python.exe)
==============================================================

=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)
[INFO] data/embeddings.npy sha256=b855082c1face9fcbcc05284b43395eca37e8783cba9bb09693f3e06ee31abd5 (informational)

=== 2. M11 PIPELINE RULES IN CODE ===
[ OK ] config.TOP_K == ANSWER_CONTEXT_K == 12
[ OK ] config.AGENT_ACCEPT_THRESHOLD absent (TinyBERT veto deleted)
[ OK ] config.AGENT_REJECT_THRESHOLD absent (TinyBERT veto deleted)
[ OK ] pipeline.py contains both-channel near-zero skip ('_near_zero_evidence')
[ OK ] pipeline.py contains disclose-and-answer constant ('DISCLOSURE_ANSWER')
[ OK ] pipeline.py contains labeled GK fallback in prompt ('[General Knowledge - Not from NCERT Textbooks]')
[ OK ] pipeline.py contains scope-word stripping for retrieval ('_scope_stripped_query')
[ OK ] pipeline.py contains balanced sub-query context merge ('_merge_balanced')
[ OK ] pipeline.py contains query cleanup wiring ('cleanup_search_query')
[ OK ] pipeline.py contains synthesis note label ('[Synthesis / Connecting Note]')
[ OK ] router.py contains LLM query cleanup ('cleanup_search_query')
[ OK ] router.py contains cleanup system prompt ('CLEANUP_SYSTEM')
[ OK ] router.py contains cleanup JSON schema ('CLEANUP_SCHEMA')

=== 3. A/B EVIDENCE (RRF top-12 vs TinyBERT top-12) ===
[INFO] page Hit@12: rrf_top12_no_reranker=0.7560975609756098 tinybert_top12_reranked=0.8048780487804879
[ OK ] RERANK_ENABLED=True matches A/B winner (tinybert page_hit12 0.8048780487804879 vs rrf 0.7560975609756098)

=== 4. UNIT TESTS (full suite) ===
[INFO] $ ...\python.exe -m unittest discover -s tests -p test_*.py
    (live judge negative controls + mocked suite; key failover noise
     omitted -- all 5 fabricated-claim controls scored faithfulness=0.0)
    ----------------------------------------------------------------------
    Ran 128 tests in 181.865s

    OK
[ OK ] unittest discover: all tests passed

=== 5. LIVE DEV CHECK (v2-01/03/28/33/39/40) ===
[INFO] $ ...\python.exe scripts/dev_check_m11.py
    === v2-01 ===
    [PASS] v2-01 path=router triggers=['cross_grade'] calls=3 lat=69.4s checks={'nonempty_answer': True, 'keywords_ok': True, 'not_bare_disclosure': True, 'all_gemini': True}
        cleanup: 'I am a Class 11 Biology student. Explain what role a salt bridge plays in a galvanic (voltaic) cell and why it is necessary.' -> 'role and necessity of salt bridge in a galvanic voltaic cell'
    === v2-03 ===
    [PASS] v2-03 path=router triggers=['multi_part', 'cross_grade'] calls=3 lat=11.45s checks={'nonempty_answer': True, 'keywords_ok': True, 'not_bare_disclosure': True, 'all_gemini': True}
        cleanup: 'Compare how photosynthesis is explained in Class 10 Science and in Class 11 Biology.' -> 'Compare photosynthesis explanation in Class 10 Science and Class 11 Biology'
    === v2-28 ===
    [PASS] v2-28 path=router triggers=['multi_part'] calls=3 lat=7.5s checks={'nonempty_answer': True, 'keywords_ok': True, 'not_bare_disclosure': True, 'all_gemini': True}
        cleanup: 'Why do we see the sun a little earlier at sunrise and a little later at sunset?' -> 'Why do we see the sun earlier at sunrise and later at sunset due to atmospheric refraction'
    === v2-33 ===
    [PASS] v2-33 path=fast triggers=[] calls=2 lat=3.99s checks={'nonempty_answer': True, 'keywords_ok': True, 'not_bare_disclosure': True, 'all_gemini': True}
    === v2-39 ===
    [PASS] v2-39 path=fast triggers=[] calls=2 lat=6.86s checks={'nonempty_answer': True, 'keywords_ok': True, 'not_bare_disclosure': True, 'all_gemini': True}
        cleanup: 'wat is le chatelier princple?' -> "Le Chatelier's principle"
    === v2-40 ===
    [PASS] v2-40 path=fast triggers=[] calls=2 lat=4.8s checks={'nonempty_answer': True, 'keywords_ok': True, 'not_bare_disclosure': True, 'all_gemini': True}
        cleanup: 'Faraday ka law kya hai?' -> "Faradays law of electromagnetic induction"
    6/6 dev queries passed -> D:\a\dev_check_m11.json
[ OK ] dev check 6/6 passed

=== 6. GIT STATUS (expected M11 files only) ===
[ OK ] git status clean: 21 path(s), all expected M11 deliverables or pre-existing untracked files
    - EVAL_REPORT_FOR_CLAUDE.md (pre-existing untracked)
    - M9_RESULTS_FOR_CLAUDE.md (pre-existing untracked)
    - QUERY_GEN_SPEC_FOR_CLAUDE.md (pre-existing untracked)
    - agent/pipeline.py
    - agent/router.py
    - agent_cli.py
    - config.py
    - delegation_v2.md (pre-existing untracked)
    - delegation_v3.md (pre-existing untracked)
    - dev_check_m11.json
    - eval.py
    - eval_m11_ab.json
    - eval_test_v3.json (pre-existing untracked)
    - scripts/dev_check_m11.py
    - scripts/tune_m11_ab.py
    - scripts/verify_m11.py
    - tests/test_agent_m4b.py
    - tests/test_fast_path_m7.py
    - tests/test_gating_m8.py
    - tests/test_reranker_m3.py
    - tests/test_v3_pipeline_m11.py
[INFO] $ git status --porcelain eval_test_v3.json
[ OK ] eval_test_v3.json still untracked (untouched for M12)

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

## Notes / caveats

- v2-28 discloses non-coverage and answers under the labeled
  `[General Knowledge - Not from NCERT Textbooks]` heading — the
  intended M11 behaviour for out-of-corpus questions.
- v2-03 needed two follow-on fixes during dev checking: (a) explicit
  "Class N" mentions inside router sub-queries now override the class
  filter AND are stripped from the search text (`_scope_stripped_query`),
  and (b) the answer stream was raised to `max_output_tokens=2048` at
  `temperature=0.0` after 12-page comparison answers truncated at 1024
  tokens before reaching the Calvin-cycle excerpt.
- Live Gemini calls showed intermittent 503/key-failover noise during
  the runs; all retried successfully and every dev answer reports
  `backend_used == gemini` only.
