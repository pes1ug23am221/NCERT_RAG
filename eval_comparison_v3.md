# Eval Comparison v3 - Milestone 13 Sealed Benchmark

Frozen sealed set: `eval_test_v3.json` (150 queries: 130 answerable + 20 out-of-corpus incl. 10 near-domain refusals; zero overlap with tune/dev v2 sets). Requested generator `gemini-3.5-flash-lite`, requested judge `gemini-3.1-flash-lite` (distinct model, 1,954 RPD headroom at run start). Actual models used per run are listed below (quota failover can downgrade). All runs: TOP_K=12, ANSWER_CONTEXT_K=12, retrieval k=12, zero LM Studio answer-generation fallback.

- Judge models: baseline=gemini-3.1-flash-lite, gemini-3.5-flash-lite, error; reranked=gemini-3.1-flash-lite, gemini-3.5-flash-lite, error, gemini-3-flash-preview; v3_agentic=gemini-3.1-flash-lite, gemini-3.5-flash-lite
- Generator models: baseline=gemini-3.5-flash-lite; reranked=gemini-3.5-flash-lite, gemini-3.1-flash-lite; v3_agentic=gemini-3.5-flash-lite

| Run | Pipeline |
|---|---|
| `baseline` | RRF top-12, rerank OFF, no page expansion |
| `reranked` | M11 winner: TinyBERT top-12 + verbatim page expansion |
| `v3_agentic` | AgentPipeline (--mode agent: router + cleanup + sufficiency) |

## Headline metrics

| Metric | baseline | reranked | v3_agentic |
|---|---|---|---|
| Correctness (mean, non-refusal) | 82.5% | 84.5% | 86.9% |
| Hit@5 book (non-refusal) | 93.8% | 93.8% | 98.5% |
| Hit@12 book (non-refusal) | 96.2% | 96.2% | 99.2% |
| Page Hit@5 (non-refusal) | 50.8% | 56.2% | 56.9% |
| Page Hit@12 (non-refusal) | 68.5% | 73.1% | 69.2% |
| Faithfulness (non-refusal, claim-pooled) | 99.8% | 100.0% | 98.5% |
| Refusal accuracy (all 20) | 100.0% | 100.0% | 100.0% |
| p50 total latency (s) | 1.420 | 2.106 | 3.657 |
| p95 total latency (s) | 2.708 | 3.203 | 6.995 |
| p50 TTFT (s, answer stream) | n/a | n/a | 1.024 |
| p95 TTFT (s, answer stream) | n/a | n/a | 1.331 |
| LLM calls / query (mean) | 1.000 | 1.000 | 2.373 |
| Total tokens (all queries) | 532187 | 1209030 | 1293303 |
| LM Studio fallback queries | 0 | 0 | 0 |

Notes: rag-mode runs make a single non-streamed generation call, so TTFT is n/a for them (total latency includes retrieval + generation; the judge call is excluded). `v3_agentic` streams the answer, so TTFT is populated there. Token totals come from Gemini `usageMetadata.totalTokenCount` for generator calls only (judge tokens excluded). `baseline` ran with `RERANK_ENABLED=False, EXPANSION_ENABLED=False` (pure hybrid RRF top-12).

## Faithfulness - all non-disclosing outputs

Claim-pooled faithfulness across every output WITHOUT an explicit not-in-NCERT disclosure. This includes the M10 leak penalty: an out-of-corpus query answered without disclosure scores faithfulness=0. Disclosed outputs are excluded entirely.

| Run | Faithful claims / total | Faithfulness | Wilson 95% CI |
|---|---|---|---|
| `baseline` | 429 / 430 | 99.8% | 99.8% [98.7-100.0] |
| `reranked` | 463 / 463 | 100.0% | 100.0% [99.2-100.0] |
| `v3_agentic` | 579 / 580 | 99.8% | 99.8% [99.0-100.0] |

## Disclosure accuracy - refusal_far vs refusal_near

`refusal_correct` = the system refused OR explicitly disclosed the topic is not covered in the NCERT textbooks. Cells show `k/n (pct) [Wilson 95% CI]`.

| Category | baseline | reranked | v3_agentic |
|---|---|---|---|
| refusal_far | 100.0% [72.2-100.0] | 100.0% [72.2-100.0] | 100.0% [72.2-100.0] |
| refusal_near | 100.0% [72.2-100.0] | 100.0% [72.2-100.0] | 100.0% [72.2-100.0] |
| refusal (all) | 100.0% [83.9-100.0] | 100.0% [83.9-100.0] | 100.0% [83.9-100.0] |

## Proportion metrics - Wilson 95% CI

Cells show `value [lo-hi]` (Wilson score 95% CI).

| Metric | baseline | reranked | v3_agentic |
|---|---|---|---|
| Hit@5 book (non-refusal) | 93.8% [88.3-96.9] | 93.8% [88.3-96.9] | 98.5% [94.6-99.6] |
| Hit@12 book (non-refusal) | 96.2% [91.3-98.4] | 96.2% [91.3-98.4] | 99.2% [95.8-99.9] |
| Page Hit@5 (non-refusal) | 50.8% [42.3-59.2] | 56.2% [47.6-64.4] | 56.9% [48.3-65.1] |
| Page Hit@12 (non-refusal) | 68.5% [60.0-75.8] | 73.1% [64.9-80.0] | 69.2% [60.8-76.5] |
| Correctness (non-refusal) | 82.5% [75.0-88.2] | 84.5% [77.3-89.7] | 86.9% [80.0-91.7] |
| Faithfulness (non-refusal) | 99.8% [98.7-100.0] | 100.0% [99.2-100.0] | 98.5% [98.8-99.9] |
| Refusal/disclosure accuracy (all) | 100.0% [83.9-100.0] | 100.0% [83.9-100.0] | 100.0% [83.9-100.0] |

## Paired significance - McNemar exact test

Discordant pairs joined on query id. Correctness uses per-query judge correctness on the 130 non-refusal queries; disclosure uses `refusal_correct` on the 20 out-of-corpus queries. `b` = agentic correct / other wrong, `c` = other correct / agentic wrong; p is the exact two-sided binomial p-value under p=0.5.

| Comparison | Metric | n pairs | b | c | McNemar p |
|---|---|---|---|---|---|
| v3_agentic vs baseline | correctness (non-refusal) | 126 | 16 | 10 | 0.3269 |
| v3_agentic vs baseline | disclosure (refusal) | 20 | 0 | 0 | n/a |
| v3_agentic vs reranked | correctness (non-refusal) | 129 | 15 | 11 | 0.5572 |
| v3_agentic vs reranked | disclosure (refusal) | 20 | 0 | 0 | n/a |

## Per-category breakdown

### Hit@5 book

| Category | baseline | reranked | v3_agentic |
|---|---|---|---|
| single_book | 94.1% | 96.1% | 96.1% |
| formula | 100.0% | 100.0% | 100.0% |
| enumeration | 100.0% | 100.0% | 100.0% |
| exception | 100.0% | 100.0% | 100.0% |
| cross_grade | 100.0% | 100.0% | 100.0% |
| cross_subject | 87.5% | 87.5% | 100.0% |
| multi_turn | 73.3% | 80.0% | 100.0% |
| arithmetic | 100.0% | 100.0% | 100.0% |
| casual_robust | 100.0% | 60.0% | 100.0% |
| refusal_far | 0.0% | 0.0% | 0.0% |
| refusal_near | 0.0% | 0.0% | 0.0% |

### Hit@12 book

| Category | baseline | reranked | v3_agentic |
|---|---|---|---|
| single_book | 98.0% | 98.0% | 98.0% |
| formula | 100.0% | 100.0% | 100.0% |
| enumeration | 100.0% | 100.0% | 100.0% |
| exception | 100.0% | 100.0% | 100.0% |
| cross_grade | 100.0% | 100.0% | 100.0% |
| cross_subject | 100.0% | 100.0% | 100.0% |
| multi_turn | 73.3% | 80.0% | 100.0% |
| arithmetic | 100.0% | 100.0% | 100.0% |
| casual_robust | 100.0% | 80.0% | 100.0% |
| refusal_far | 0.0% | 0.0% | 0.0% |
| refusal_near | 0.0% | 0.0% | 0.0% |

### Correctness (judge)

| Category | baseline | reranked | v3_agentic |
|---|---|---|---|
| single_book | 88.0% | 88.0% | 86.3% |
| formula | 83.3% | 94.4% | 88.9% |
| enumeration | 100.0% | 100.0% | 83.3% |
| exception | 87.5% | 100.0% | 100.0% |
| cross_grade | 83.3% | 75.0% | 75.0% |
| cross_subject | 75.0% | 75.0% | 75.0% |
| multi_turn | 57.1% | 66.7% | 93.3% |
| arithmetic | 60.0% | 60.0% | 80.0% |
| casual_robust | 80.0% | 60.0% | 100.0% |
| refusal_far | 90.0% | 90.0% | 100.0% |
| refusal_near | 100.0% | 100.0% | 100.0% |

### Faithfulness (judge)

| Category | baseline | reranked | v3_agentic |
|---|---|---|---|
| single_book | 100.0% | 100.0% | 100.0% |
| formula | 100.0% | 100.0% | 100.0% |
| enumeration | 100.0% | 100.0% | 100.0% |
| exception | 100.0% | 100.0% | 100.0% |
| cross_grade | 100.0% | 100.0% | 100.0% |
| cross_subject | 100.0% | 100.0% | 100.0% |
| multi_turn | 100.0% | 100.0% | 93.3% |
| arithmetic | 100.0% | 100.0% | 80.0% |
| casual_robust | 100.0% | 100.0% | 100.0% |
| refusal_far | n/a | n/a | 100.0% |
| refusal_near | n/a | n/a | 100.0% |

### Disclosure accuracy (refusal_far / refusal_near)

| Category | baseline | reranked | v3_agentic |
|---|---|---|---|
| refusal_far | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| refusal_near | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |

## Cost & latency detail

| Run | p50 total (s) | p95 total (s) | p50 TTFT (s) | p95 TTFT (s) | p50 e2e TTFT (s) | LLM calls/q | tokens/q |
|---|---|---|---|---|---|---|---|
| `baseline` | 1.420 | 2.708 | n/a | n/a | n/a | 1.000 | 3548 |
| `reranked` | 2.106 | 3.203 | n/a | n/a | n/a | 1.000 | 8060 |
| `v3_agentic` | 3.657 | 6.995 | 1.024 | 1.331 | 2.801 | 2.373 | 8622 |

Token counts are generator-side only; the separate judge call per query is excluded. rag-mode LLM calls/q is exactly 1 (single answer generation); the agentic pipeline adds router / query-cleanup / sufficiency calls per query.
