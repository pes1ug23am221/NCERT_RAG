# Eval Comparison — Milestone 5 A/B Benchmark

Frozen held-out set: `eval_test.json` (30 queries: 8 single_book, 5 formula, 5 cross_grade, 5 cross_subject, 4 follow_up, 3 refusal). Judge model fixed at `gemini-3.1-flash-lite` for every run.

| Run | Pipeline |
|---|---|
| `baseline_v2` | M2 baseline (hybrid RRF) |
| `m3_reranked` | M3 cross-encoder rerank + expansion |
| `m5_agentic` | M5 agentic (Gemini router + sufficiency) |

## Headline metrics

| Metric | baseline_v2 | m3_reranked | m5_agentic |
|---|---|---|---|
| Hit@5 (non-refusal) | 85.2% | 96.3% | 92.6% |
| Hit@10 (non-refusal) | 96.3% | 96.3% | 92.6% |
| Page Hit@5 (non-refusal) | 76.9% | 92.3% | 92.3% |
| Page Hit@10 (non-refusal) | 84.6% | 92.3% | 92.3% |
| Faithfulness (mean) | 100.0% | 77.8% | 70.4% |
| Correctness (mean) | 70.4% | 77.8% | 74.1% |
| Refusal accuracy | 66.7% | 66.7% | 100.0% |
| p50 TTFT (s, answer stream) | n/a | n/a | 3.965 |
| p50 e2e TTFT (s, incl. routing) | n/a | n/a | 13.579 |
| p95 total latency (s) | 8.095 | 8.856 | 71.396 |
| p50 total latency (s) | 2.400 | 2.268 | 14.777 |
| LLM calls / query (mean) | n/a | n/a | 1.900 |
| LLM calls (total) | n/a | n/a | 57 |
| Total tokens (all calls) | n/a | n/a | 99474 |
| LM Studio fallback queries | n/a | n/a | 0 |

Notes: TTFT/LLM-call/token metrics exist only for the agentic run (pre-M5 pipelines made a single non-streamed generation call). `e2e TTFT` additionally includes Gemini routing + filtered retrieval + sufficiency checks.

## Proportion metrics — Wilson 95% CI

Cells show `value [lo-hi]` (Wilson score 95% CI). Faithfulness CI is pooled over atomic claims; all others are binomial over queries.

| Metric | baseline_v2 | m3_reranked | m5_agentic |
|---|---|---|---|
| Hit@5 (non-refusal) | 85.2% | 96.3% | 92.6% |
| Hit@10 (non-refusal) | 96.3% | 96.3% | 92.6% |
| Page Hit@5 (non-refusal) | 76.9% | 92.3% | 92.3% |
| Page Hit@10 (non-refusal) | 84.6% | 92.3% | 92.3% |
| Faithfulness (claim-pooled) | 100.0% | 77.8% | 70.4% |
| Correctness (mean) | 70.4% | 77.8% | 74.1% |
| Refusal accuracy | 66.7% | 66.7% | 100.0% |

## Per-category breakdown

### Hit@5

| Category | baseline_v2 | m3_reranked | m5_agentic |
|---|---|---|---|
| single_book | 87.5% | 100.0% | 100.0% |
| formula | 100.0% | 100.0% | 100.0% |
| cross_grade | 80.0% | 100.0% | 80.0% |
| cross_subject | 60.0% | 80.0% | 80.0% |
| follow_up | 100.0% | 100.0% | 100.0% |
| refusal | 0.0% | 0.0% | 0.0% |

### Correctness (judge)

| Category | baseline_v2 | m3_reranked | m5_agentic |
|---|---|---|---|
| single_book | 100.0% | 87.5% | 75.0% |
| formula | 100.0% | 100.0% | 100.0% |
| cross_grade | 0.0% | 40.0% | 60.0% |
| cross_subject | 40.0% | 60.0% | 40.0% |
| follow_up | 100.0% | 100.0% | 100.0% |
| refusal | 66.7% | 66.7% | 100.0% |

### Faithfulness (judge)

| Category | baseline_v2 | m3_reranked | m5_agentic |
|---|---|---|---|
| single_book | 100.0% | 50.0% | 37.5% |
| formula | 100.0% | 80.0% | 80.0% |
| cross_grade | 100.0% | 100.0% | 100.0% |
| cross_subject | 100.0% | 100.0% | 100.0% |
| follow_up | 100.0% | 75.0% | 50.0% |
| refusal | 100.0% | 66.7% | 100.0% |

### Refusal accuracy (refusal category)

| Category | baseline_v2 | m3_reranked | m5_agentic |
|---|---|---|---|
| refusal | 66.7% | 66.7% | 100.0% |

## Gate deltas (m5_agentic vs baselines)

| Area | baseline_v2 | m3_reranked | m5_agentic | Gate |
|---|---|---|---|---|
| cross_grade | 0.0% | 40.0% | 60.0% | PASS |
| follow_up | 100.0% | 100.0% | 100.0% | PASS (perfect maintained) |
| refusal | 66.7% | 66.7% | 100.0% | PASS |
| single_book Hit@5 (vs m3) | n/a | 100.0% | 100.0% | PASS |

- p50 TTFT (answer stream): 3.965s (gate < 4.0s)
- p95 total latency: 71.396s (gate < 10.0s)
- fallback-contaminated queries: 0
