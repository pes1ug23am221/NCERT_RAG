# Milestone 18 -- Clean 4-Way Benchmark on `eval_test_v3.1.json`

Gemini-only (0 LM Studio fallback), pinned judge `gemini-3.1-flash-lite`, M14 streaming recovery, M15 history + windowed Page Hit + truncation tracking, M16 audited `v3.1` (150 queries: 128 answerable, 22 refusals), M17 disclosure guard + prompt tweaks.

## Headline comparison

| Metric | baseline | E1: reranked+hist | E2: reranked+cleanup | E3: agentic (M17) |
|---|---:|---:|---:|---:|
| Correctness (non-refusal) | 83.6% (76.2-89.0%) | 84.4% (77.1-89.6%) | 87.5% (80.7-92.2%) | 93.8% (88.1-96.8%) |
| Hit@12 book | 99.2% | 98.4% | 99.2% | 99.2% |
| Page Hit@12 w1 (+/-1, primary) | 77.3% | 83.6% | 83.6% | 82.0% |
| Page Hit@12 w3 (+/-3, primary) | 82.0% | 84.4% | 85.9% | 84.4% |
| Page Hit@12 exact | 70.3% | 75.0% | 75.8% | 71.9% |
| Faithfulness mean | 99.4% | 100.0% | 100.0% | 100.0% |
| Refusal / disclosure accuracy | 100.0% | 100.0% | 95.5% | 100.0% |
| False disclosures (of 128) | 4 | 3 | 4 | 2 |
| Truncation rate | 0.0% | 0.0% | 0.0% | 0.0% |
| LM Studio fallback queries | 0 | 0 | 0 | 0 |
| Judge unavailable | 0 | 0 | 0 | 0 |
| Latency p50 / p95 (s) | 2.19 / 5.01 | 2.47 / 5.13 | 4.95 / 8.65 | 6.49 / 12.28 |
| LLM calls / query | 1.00 | 1.00 | 2.00 | 2.40 |
| Total tokens / query | 3546 | 8048 | 8159 | 8534 |

## Exact McNemar tests (correctness, E3 vs others)

| Comparison | E3 only | Other only | Both | Dropped | Exact p |
|---|---:|---:|---:|---:|---:|
| E3 vs `baseline` | 18 | 5 | 102 | 0 | 0.0106 |
| E3 vs `reranked_history_E1` | 15 | 3 | 105 | 0 | 0.0075 |
| E3 vs `reranked_cleanup_E2` | 11 | 3 | 109 | 0 | 0.0574 |

## Default-config decision

**KEEP `reranked + history` (E1) as default** (or E2 if cleanup clearly helps); `agentic_E3` remains available via `--mode agentic` because its correctness delta over E1/E2 is NOT statistically significant at p < 0.05.
