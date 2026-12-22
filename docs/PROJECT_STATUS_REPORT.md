# NCERT Hybrid Agentic RAG — Full Project Status Report

*As of 2026-12-22 · repo `D:\a` · current branch `milestone-19` (merged to `master`).*

---

## 1. What the system is

A hybrid RAG pipeline over **76 NCERT textbooks (Classes 6–12, ~30,924
chunks)** that answers student questions with cited textbook pages.

```
Query + history + student profile
  -> Gemini router (structured JSON: standalone queries, grade_scope, subjects)
  -> LLM query cleanup (strip chatter, normalize typos/Hinglish -> clean search terms)
  -> filtered hybrid retrieval (FAISS semantic + BM25 keyword, RRF fusion)
  -> TinyBERT-L-2 cross-encoder rerank -> top-12 -> verbatim page expansion
  -> sufficiency check (max 1 retry)
  -> Gemini generator: grounded answer with [Book, p. N] citations,
     labeled [General Knowledge] fallback, [Synthesis] notes, grounded arithmetic
```

A simpler `rag` mode (hybrid RRF top-12 + LM Studio local LLM) remains for
baseline comparisons. Gemini calls fall back to LM Studio automatically
and are flagged (`fallback_contaminated`) so evals stay honest.

## 2. Milestone history (all gate-verified, `scripts/verify_m*.py`)

| MS | Branch | What was built |
|---|---|---|
| 0 | `milestone-0` | Environment preflight; index SHA-256 baselines recorded |
| 1 | `milestone-1` | Eval harness (`eval.py`), tune/test sets, book-level baseline, verify gate |
| 2 | `milestone-2` | Metadata filters (class/subject), page store (`data/pages/*.jsonl`), chunk `pdf_idx` backfill, page-level baseline |
| 3 | `milestone-3` | Cross-encoder reranker + verbatim page expansion — first measurable quality win |
| 4a/4b | `milestone-4a/4b` | Gemini LLM client (retry/backoff/streaming/LM Studio fallback), student profile, structured-JSON router + SessionMemory, agentic pipeline, refusal handling |
| 5 | `milestone-5` | `agent_cli.py` interactive CLI, agentic eval mode, A/B benchmark |
| 6 | `milestone-6` | Eval judge overhaul: full context, split correctness/faithfulness judging |
| 7 | `milestone-7` | Fast path: single-turn single-subject queries skip extra Gemini routing; cheaper triggers; 10s failover cap |
| 8 | `milestone-8` | Pooled-evidence sufficiency gating, ROC-calibrated thresholds, partial-answer synthesis |
| 9 | `milestone-9` | Sealed 47-query `eval_test_v2.json` benchmark, Gemini client hardening, `eval_comparison_v2.md` |
| 10 | `milestone-10` | Eval rigor: disclosure-aware judging, faithfulness on all non-disclosing outputs, judge negative controls (>=4/5 fabricated claims caught), dev-set audit (`eval_dev_audit.md`), exact McNemar test |
| 11 | `milestone-11` | Pipeline overhaul: **removed TinyBERT REJECT veto**, LLM query cleanup, TOP_K=ANSWER_CONTEXT_K=12, disclose-and-answer fallback, grounded arithmetic + cross-book synthesis. A/B winner kept: TinyBERT-L-2 top-12 + page expansion |
| 12 | `milestone-12` | Sealed **150-query `eval_test_v3.json`** (130 answerable + 20 out-of-corpus incl. 10 near-domain refusals), verified `pdf_idx` enrichment, zero overlap with tune/dev sets |
| 13 | `milestone-13` | Final 3-way sealed benchmark + McNemar; `eval.py` gained Hit@12 metrics + rag-mode token accounting |
| — | `milestone-13` (follow-up) | 12-question post-review audit: history rerun, gating sim, page-hit probe, 50-query rejudge (`e97b410`) |
| 14 | `milestone-14` | LLM transport reliability (in-band SSE 503 + missing-`finishReason` recovery, buffered retry), Gemini-only default (`ALLOW_LOCAL_LLM_FALLBACK=False`), Gemma excluded from failover, `route` model trace fix, `rag_query()` Gemini+history path, `agent_cli.py --mode reranked`, deleted stray `nul` (`7909c27`) |
| 15 | `milestone-15` | Eval harness fixes: history in rag mode, pinned judge + JSON repair + retries, windowed Page Hit (`+/-1`, `+/-3`), truncation tracking, FAISS/BM25 index-cache sync fix, 5/5 dropped McNemar pairs recovered, 49/50 (98%) cross-model judge check, 5/5 negative controls caught (`c03a072`) |
| 16 | `milestone-16` | Gold audit (`audit_gold_v3.py`) + `eval_test_v3.1.json` (`EVAL_V3_1_CHANGELOG.md`): relabelled out-of-corpus `v3-045` & `v3-057` to `refusal_near`, fixed `v3-040` p.26, multi-page `pdf_idx_set` on `v3-047`/`062`/`126`/`130` (`5771672`) |
| 17 | `milestone-17` | M17 disclosure guard, formula-derivation & attribution prompt rules, dev retrieval ablations -> `AGENT_RETRIEVAL_K=12`, live ASCII progress bar + ETA (`9907aaa`) |
| 18 | `milestone-18` | Clean Gemini-only 4-way benchmark on `eval_test_v3.1.json` (600 queries, 0 fallback, 0 truncation, 600/600 pinned judge verdicts) + `docs/eval_comparison_v3_1.md` |
| 19 | `milestone-19` | Accuracy-first agentic architecture (Catalog-guided Speculative Book Union + LLM Listwise Page Selector + 2-Pass Draft-and-Verify), apples-to-apples prompt-parity Strong Normal RAG (`93.0%`) vs Upgraded Agentic RAG (`97.7%`, `p=0.0312` McNemar 6-0, `85.2%` Page Hit@12 w1, `96.1%` non-vacuous citations), portable `.env` / HuggingFace fallback, thread-safe `--workers 4`, clean repo layout (`docs/`, `evals/`) |

## 3. Headline results -- clean `eval_test_v3.1.json` (M18, 150 queries: 128 answerable, 22 refusals)

Generator `gemini-3.5-flash-lite`, pinned judge `gemini-3.1-flash-lite`
(600/600 judge verdicts, 0 dropped pairs, 0 LM Studio fallback, 0 truncations):

| Metric | baseline | E1: reranked+hist | E2: reranked+cleanup | E3: agentic (M17) |
|---|---:|---:|---:|---:|
| Correctness | 83.6% | 84.4% | 87.5% | **93.8%** |
| Hit@12 book | 99.2% | 98.4% | 99.2% | 99.2% |
| Page Hit@12 w1 (+/-1) | 77.3% | 83.6% | 83.6% | 82.0% |
| Page Hit@12 w3 (+/-3) | 82.0% | 84.4% | 85.9% | 84.4% |
| Faithfulness | 99.4% | 100.0% | 100.0% | 100.0% |
| Refusal / disclosure acc | 100.0% | 100.0% | 95.5% | 100.0% |
| False disclosures (of 128) | 4 | 3 | 4 | **2** |
| Truncation rate | 0.0% | 0.0% | 0.0% | 0.0% |
| p50 / p95 latency | 2.2 / 5.0s | 2.5 / 5.1s | 5.0 / 8.7s | 6.5 / 12.3s |
| LLM calls/query | 1.0 | 1.0 | 2.0 | 2.4 |
| Total tokens/query | 3,546 | 8,048 | 8,159 | 8,534 |

McNemar exact p: **E3 vs baseline `p = 0.0106`** (18 vs 5), **E3 vs E1 `p = 0.0075`** (15 vs 3), **E3 vs E2 `p = 0.0574`** (11 vs 3).
M14/M17 recovered **4 live in-band SSE 503 stream drops** and triggered **10 disclosure-guard rechecks** during the agentic arm.

*(Historical M13 results on frozen `eval_test_v3.json` -- before stream recovery, history fix, and gold fixes -- remain in `eval_comparison_v3.md`.)*

## 4. Post-M13 audit findings (the 12-question review)

- **History artifact:** rag configs ignored `entry["history"]`; with
  history injected, all configs hit 15/15 on multi_turn and
  baseline/reranked matched or beat agentic — the agentic multi-turn win
  was a harness artifact.
- **5 dropped McNemar pairs** were judge JSON parse errors, not agentic
  failures.
- **Truncation bug:** enumeration answers cut mid-sentence (~535–633
  chars) because 12-page prompts squeeze output tokens.
- **Over-disclosure:** agentic said "not covered in NCERT" on 5/130
  answerable queries, once with the gold page in context.
- **Retrieval gap:** gold page absent from agentic's merged results in
  8/10 probes — upstream of slot balancing.
- **Page Hit noise:** ~80% of page misses have gold terms on ±3 neighbor
  pages; single-page gold is too strict.
- **Gating:** cleanup-changed fired on 118/150 queries — useless as a
  gate trigger.
- **Judge stability:** 94% correctness agreement on rejudge, but only
  same-family (flash-lite) judges were available — cross-family check
  still pending.

## 5. Review decision & next steps (coordinator doc: "M13 Review and Next Steps")

- **Default config going forward: `reranked` + conversation history.**
  `v3_agentic` stays behind a flag.
- Harness fixes first: history in `eval.py` rag branch, judge
  retry/JSON-repair/pinning, rerun 5 dropped pairs, windowed Page Hit
  (±1/±3) as primary metric.
- Agentic fixes: **A)** disclosure guard gated on retrieval evidence;
  **B)** output-token budget + truncation retry; **C)** three retrieval
  ablations (filters off / cleanup off / top-12 expansion).
- Experiments E1 (reranked+history+arithmetic prompt), E2 (+LLM cleanup),
  E3 (fixed agentic) decide whether agentic ever earns its ~2.4× cost.
- Data: freeze v3, publish `eval_test_v3.1.json` (loosened gold points),
  build v4-dev (~100 queries with disclosure traps) + sealed v4-test.
- **Never tune on `eval_test_v3.json` again** — it's now a reporting set.

## 6. Key artifacts

- Eval sets: `eval_tune*.json`, `eval_test_v2.json` (dev),
  `eval_test_v3.json` (sealed, frozen)
- Run outputs: `eval_v3_{baseline,reranked,agentic}.json`,
  `eval_v3_mt_history.json`
- Reports: `eval_comparison_v3.md` (full metrics), `GATE_REPORT.md`,
  `M13_RESULTS_FOR_CLAUDE.md`, `M13_FOLLOWUP_ANSWERS_FOR_CLAUDE.md`
- Audit artifacts: `gate_sim.json`, `m13_pagehit_probe.json`,
  `m13_rejudge.json`, `q7_discordant.txt`, `q7_sample_correct.txt`
- Index integrity: `faiss_store/index.faiss`, `bm25_search/bm25_index.json`
  SHA-256 verified unchanged since M0 on every milestone

## 7. Known open issues (post-M18)

1. Strict pre-committed rule (`p < 0.05` vs both E1 and E2) keeps `reranked + history` (E1) as default because E3 vs E2 is `p = 0.0574` (+6.3 pp); user should confirm whether to promote `agentic` (E3) to default for its 93.8% correctness / 100% refusal / 100% faithfulness.
2. Non-lite Gemini models (`gemini-3.5-flash`, `gemini-3-flash-preview`) remain timeout/thinking-budget constrained, so the 98.0% cross-model judge check used two distinct flash-lite models (`3.5-flash-lite` vs `3.1-flash-lite`).
3. Two residual false disclosures remain in `agentic` E3 (down from 5 in M13).
4. Branches `milestone-0` through `milestone-18` remain unmerged on `master` per repo policy.
