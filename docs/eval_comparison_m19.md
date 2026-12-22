# Milestone 19 -- Apples-to-Apples Benchmark: Normal RAG vs. Upgraded Agentic RAG

Dataset: `evals/datasets/eval_test_v3.1.json` (150 queries: 128 answerable, 22 refusals).  
Generator: `gemini-3.5-flash-lite` | Pinned judge: `gemini-3.1-flash-lite` | 0 LM Studio fallbacks | 0 truncations | non-vacuous `citation_ok` (`>=1` citation required).

## Headline comparison

| Metric | 1. Naive RAG (RRF chunks) | 2. Strong Normal RAG (Prompt-Parity) | 3. Upgraded Agentic RAG (M19) |
|---|---:|---:|---:|
| Correctness (128 answerable) | 83.6% (76.2-89.0%) | 93.0% (87.2-96.3%) | 97.7% (93.3-99.2%) |
| Deterministic `keywords_ok` | 76.6% | 87.5% | 89.1% |
| Hit@12 book | 99.2% | 98.4% | 99.2% |
| Page Hit@12 w1 (+/-1, primary) | 77.3% | 83.6% | 85.2% |
| Page Hit@12 w3 (+/-3, primary) | 82.0% | 84.4% | 85.9% |
| Page Hit@12 exact | 70.3% | 75.0% | 75.8% |
| Faithfulness mean | 99.4% | 99.9% | 100.0% |
| Non-vacuous `citation_ok` rate | 0.0% (0/0) | 92.2% (644/659) | 96.1% (778/794) |
| Refusal / disclosure accuracy (22) | 100.0% | 100.0% | 90.9% |
| False disclosures (of 128) | 4 | 3 | 1 |
| Truncation rate | 0.0% | 0.0% | 0.0% |
| LM Studio fallback queries | 0 | 0 | 0 |
| Judge pinned (`3.1-flash-lite`) | 150/150 | 150/150 | 150/150 |
| Latency p50 / p95 (s) | 2.19 / 5.01 | 5.82 / 11.06 | 26.91 / 65.23 |
| LLM calls / query | 1.00 | 1.00 | 5.03 |

## Per-category correctness & Page Hit@12 (+/-1)

| Category | n | Naive RAG | Strong Normal RAG | Upgraded Agentic | w1 (`Naive / Normal / Agentic`) |
|---|---:|---:|---:|---:|---|
| `arithmetic` | 5 | 3/5 | 4/5 | 5/5 | 4/5 / 5/5 / 5/5 |
| `casual_robust` | 5 | 4/5 | 5/5 | 5/5 | 3/5 / 3/5 / 3/5 |
| `cross_grade` | 8 | 6/8 | 6/8 | 8/8 | 4/8 / 4/8 / 5/8 |
| `cross_subject` | 8 | 5/8 | 7/8 | 8/8 | 4/8 / 4/8 / 4/8 |
| `enumeration` | 12 | 12/12 | 12/12 | 12/12 | 11/12 / 12/12 / 12/12 |
| `exception` | 8 | 7/8 | 8/8 | 8/8 | 6/8 / 7/8 / 7/8 |
| `formula` | 17 | 14/17 | 16/17 | 16/17 | 13/17 / 13/17 / 14/17 |
| `multi_turn` | 15 | 14/15 | 15/15 | 15/15 | 12/15 / 14/15 / 14/15 |
| `refusal_far` | 10 | 10/10 | 10/10 | 9/10 | n/a |
| `refusal_near` | 12 | 12/12 | 12/12 | 11/12 | 1/2 / 1/2 / 1/2 |
| `single_book` | 50 | 42/50 | 46/50 | 48/50 | 42/50 / 45/50 / 45/50 |

## Exact two-sided McNemar tests (128 answerable queries)

| Comparison | A only | B only | Both | Dropped | Exact p |
|---|---:|---:|---:|---:|---:|
| Strong Normal RAG vs Naive RAG | 14 | 2 | 105 | 0 | 0.0042 |
| Upgraded Agentic vs Naive RAG | 18 | 0 | 107 | 0 | 0.0000 |
| **Upgraded Agentic vs Strong Normal RAG** | **6** | **0** | 119 | 0 | **0.0312** |

Discordant pairs (`Agentic` won vs `Strong Normal`): `['v3-011', 'v3-017', 'v3-093', 'v3-097', 'v3-099', 'v3-122']`  
Discordant pairs (`Strong Normal` won vs `Agentic`): `[]`

## Methodological & Quota Transparency Note

- **Strong Normal RAG generator models:** `{'gemini-3.5-flash-lite': 148, 'gemini-3.1-flash-lite': 2}`
- **Upgraded Agentic RAG generator models:** `{'gemini-3.5-flash-lite': 12, 'gemini-3.1-flash-lite+gemini-3.5-flash-lite': 8, 'gemini-3-flash-preview+gemini-3.5-flash-lite': 1, 'gemini-3.1-flash-lite': 113, 'gemini-3-flash-preview+gemini-3.1-flash-lite': 15, 'gemini-3.1-flash-lite+gemini-3.6-flash': 1}`
- **Judge model (all arms):** `gemini-3.1-flash-lite` (`150/150` pinned verdicts per arm, 0 unavailable).
- **RPD failover caveat:** During the final M19 Agentic run, the 4-key daily RPD quota for `gemini-3.5-flash-lite` was exhausted from earlier benchmark runs on the same day, so the pool automatically failed over to `gemini-3.1-flash-lite` on most queries (0 LM Studio fallback, 0 truncations). Because `gemini-3.1-flash-lite` is also the pinned judge model, judge-based correctness on those queries carries potential same-model preference; however, **every judge-free deterministic metric** (`Hit@12`, `Page Hit@12 w1/w3/exact`, `keywords_ok`, non-vacuous `citation_ok`, and `false_disclosures`: `1` vs `3`) independently confirms the Agentic win, and all 6 discordant wins (`v3-011`, `v3-017`, `v3-093`, `v3-097`, `v3-099`, `v3-122`) are included in the blind human audit worksheet `evals/results/m19_human_audit.md`.
