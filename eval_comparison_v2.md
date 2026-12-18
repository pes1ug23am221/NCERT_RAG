# Eval Comparison v2 - Milestone 9 Sealed Benchmark

Frozen held-out set: `eval_test_v2.json` (47 queries, sealed; zero overlap with `eval_tune_v2.json`, zero Maths answerable queries, 6 refusal queries). Requested generator `gemini-3.5-flash-lite`, requested judge `gemini-3.5-flash`; actual models used per run are listed below (quota failover can downgrade to flash-lite). No thresholds were tuned on this set.

- Judge models: baseline_v2=gemini-3.5-flash-lite, gemini-3.5-flash; m3_reranked=gemini-3.5-flash-lite; v2_agentic=gemini-3.5-flash-lite
- Generator models: baseline_v2=gemini-3.5-flash-lite; m3_reranked=gemini-3.5-flash-lite; v2_agentic=gemini-3.5-flash-lite, agent

| Run | Pipeline |
|---|---|
| `baseline_v2` | M2-style unfiltered hybrid RRF (rerank OFF) |
| `m3_reranked` | M3 cross-encoder rerank + page expansion |
| `v2_agentic` | M8 AgentPipeline (pooled gating) |

## Headline metrics

| Metric | baseline_v2 | m3_reranked | v2_agentic |
|---|---|---|---|
| Hit@5 (non-refusal) | 97.6% | 87.8% | 90.2% |
| Hit@10 (non-refusal) | 100.0% | 97.6% | 95.1% |
| Page Hit@5 (non-refusal) | 58.5% | 63.4% | 61.0% |
| Page Hit@10 (non-refusal) | 70.7% | 75.6% | 65.9% |
| Faithfulness (mean) | 100.0% | 100.0% | 100.0% |
| Correctness (mean) | 70.7% | 70.7% | 61.0% |
| Refusal accuracy | 100.0% | 100.0% | 100.0% |
| p50 TTFT (s, answer stream) | n/a | n/a | 1.595 |
| p50 e2e TTFT (s, incl. routing) | n/a | n/a | 3.841 |
| p95 total latency (s) | 4.047 | 5.389 | 7.621 |
| p50 total latency (s) | 2.019 | 3.180 | 4.417 |
| LLM calls / query (mean) | n/a | n/a | 1.511 |
| LLM calls (total) | 0 | 0 | 71 |
| Total tokens | 0 | 0 | 179226 |
| LM Studio fallback queries | 0 | 0 | 0 |

Notes: TTFT/LLM-call/token metrics are populated only by the agentic run; the RAG runs make a single non-streamed generation call. `baseline_v2` ran with `RERANK_ENABLED=False` (unfiltered hybrid RRF).

## Proportion metrics - Wilson 95% CI

Cells show `value [lo-hi]` (Wilson score 95% CI).

| Metric | baseline_v2 | m3_reranked | v2_agentic |
|---|---|---|---|
| Hit@5 (non-refusal) | 97.6% [87.4-99.6] | 87.8% [74.5-94.7] | 90.2% [77.5-96.1] |
| Hit@10 (non-refusal) | 100.0% [91.4-100.0] | 97.6% [87.4-99.6] | 95.1% [83.9-98.7] |
| Page Hit@5 (non-refusal) | 58.5% [43.4-72.2] | 63.4% [48.1-76.4] | 61.0% [45.7-74.3] |
| Page Hit@10 (non-refusal) | 70.7% [55.5-82.4] | 75.6% [60.7-86.2] | 65.9% [50.5-78.4] |
| Faithfulness (claim-pooled) | 100.0% [97.5-100.0] | 100.0% [97.0-100.0] | 100.0% [97.9-100.0] |
| Correctness (mean) | 70.7% [55.5-82.4] | 70.7% [55.5-82.4] | 61.0% [45.7-74.3] |
| Refusal accuracy | 100.0% [61.0-100.0] | 100.0% [61.0-100.0] | 100.0% [61.0-100.0] |

## Paired significance - McNemar exact test

Discordant pairs on per-query judge correctness (non-refusal queries): `b` = agentic correct / other wrong, `c` = other correct / agentic wrong. p is the exact two-sided binomial p-value under p=0.5.

| Comparison | n pairs | b | c | McNemar p |
|---|---|---|---|---|
| v2_agentic vs baseline_v2 | 41 | 1 | 5 | 0.2188 |
| v2_agentic vs m3_reranked | 41 | 1 | 5 | 0.2188 |

## Per-category breakdown

### Hit@5

| Category | baseline_v2 | m3_reranked | v2_agentic |
|---|---|---|---|
| higher_from_lower_profile | 50.0% | 50.0% | 50.0% |
| cross_grade | 100.0% | 100.0% | 100.0% |
| multi_part | 100.0% | 100.0% | 100.0% |
| multi_turn | 100.0% | 88.9% | 88.9% |
| formula | 66.7% | 33.3% | 33.3% |
| enumeration | 100.0% | 100.0% | 100.0% |
| exception | 100.0% | 50.0% | 100.0% |
| casual | 100.0% | 75.0% | 100.0% |
| figure_dependent | 100.0% | 100.0% | 100.0% |
| arithmetic | 100.0% | 100.0% | 100.0% |
| cross_subject | 100.0% | 100.0% | 75.0% |
| robust | 100.0% | 100.0% | 100.0% |
| single_book | 100.0% | 100.0% | 100.0% |
| refusal | 0.0% | 0.0% | 0.0% |

### Correctness (judge)

| Category | baseline_v2 | m3_reranked | v2_agentic |
|---|---|---|---|
| higher_from_lower_profile | 50.0% | 50.0% | 50.0% |
| cross_grade | 0.0% | 0.0% | 0.0% |
| multi_part | 100.0% | 66.7% | 66.7% |
| multi_turn | 77.8% | 77.8% | 77.8% |
| formula | 66.7% | 100.0% | 100.0% |
| enumeration | 75.0% | 100.0% | 50.0% |
| exception | 100.0% | 100.0% | 100.0% |
| casual | 100.0% | 75.0% | 75.0% |
| figure_dependent | 50.0% | 50.0% | 0.0% |
| arithmetic | 50.0% | 50.0% | 50.0% |
| cross_subject | 75.0% | 75.0% | 75.0% |
| robust | 50.0% | 100.0% | 0.0% |
| single_book | 100.0% | 50.0% | 100.0% |
| refusal | 100.0% | 80.0% | 100.0% |

### Faithfulness (judge)

| Category | baseline_v2 | m3_reranked | v2_agentic |
|---|---|---|---|
| higher_from_lower_profile | 100.0% | 100.0% | 100.0% |
| cross_grade | 100.0% | 100.0% | 100.0% |
| multi_part | 100.0% | 100.0% | 100.0% |
| multi_turn | 100.0% | 100.0% | 100.0% |
| formula | 100.0% | 100.0% | 100.0% |
| enumeration | 100.0% | 100.0% | 100.0% |
| exception | 100.0% | 100.0% | 100.0% |
| casual | 100.0% | 100.0% | 100.0% |
| figure_dependent | 100.0% | 100.0% | 100.0% |
| arithmetic | 100.0% | 100.0% | 100.0% |
| cross_subject | 100.0% | 100.0% | 100.0% |
| robust | 100.0% | 100.0% | n/a |
| single_book | 100.0% | 100.0% | 100.0% |
| refusal | n/a | n/a | n/a |

### Refusal accuracy (refusal category)

| Category | baseline_v2 | m3_reranked | v2_agentic |
|---|---|---|---|
| refusal | 100.0% | 100.0% | 100.0% |

## Gate deltas (v2_agentic vs baselines)

| Area | baseline_v2 | m3_reranked | v2_agentic | Gate |
|---|---|---|---|---|
| higher_from_lower_profile | 50.0% | 50.0% | 50.0% | FAIL |
| cross_grade | 0.0% | 0.0% | 0.0% | FAIL |
| cross_subject | 75.0% | 75.0% | 75.0% | FAIL |
| multi_turn | 77.8% | 77.8% | 77.8% | FAIL |
| refusal | 100.0% | 100.0% | 100.0% | PASS (perfect maintained) |
| single_book Hit@5 (vs m3_reranked) | n/a | 100.0% | 100.0% | PASS |

- p50 TTFT (answer stream): 1.595s (gate < 4.0s)
- p95 total latency: 7.621s (gate < 10.0s)
- fallback-contaminated queries: 0
