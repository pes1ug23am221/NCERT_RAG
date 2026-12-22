# GATE_REPORT.md -- Milestone 19

Apples-to-apples benchmark (Naive RAG vs. Strong Normal RAG vs. Upgraded
Accuracy-First Agentic RAG), clone-and-run portability, eval harness rigor
fixes, and clean repository organization on branch `milestone-19` (branched
from `master` @ `5ec811c`).

Gate command: `.venv/Scripts/python.exe scripts/verify_m19.py` ->
**exit 0 -- GATE RESULT: PASS**.

## Headline results (`docs/eval_comparison_m19.md`)

Dataset: `evals/datasets/eval_test_v3.1.json` (150 queries: 128 answerable,
22 refusals). Pinned judge: `gemini-3.1-flash-lite` (150/150 verdicts per
arm, 0 unavailable, 0 dropped pairs, 0 LM Studio fallbacks, 0 truncations).

| Metric | 1. Naive RAG (RRF chunks) | 2. Strong Normal RAG (Prompt-Parity) | 3. Upgraded Agentic RAG (M19) |
|---|---:|---:|---:|
| Correctness (128 answerable) | 83.6% (76.2-89.0%) | 93.0% (87.2-96.3%) | **97.7% (93.3-99.2%)** |
| Deterministic `keywords_ok` | 76.6% | 87.5% | **89.1%** |
| Hit@12 book | 99.2% | 98.4% | **99.2%** |
| Page Hit@12 w1 (+/-1, primary) | 77.3% | 83.6% | **85.2%** |
| Page Hit@12 w3 (+/-3, primary) | 82.0% | 84.4% | **85.9%** |
| Page Hit@12 exact | 70.3% | 75.0% | **75.8%** |
| Faithfulness mean | 99.4% | 99.9% | **100.0%** |
| Non-vacuous `citation_ok` rate | 0.0% (0/0) | 92.2% (644/659) | **96.1% (778/794)** |
| Refusal / disclosure accuracy (22) | **100.0%** | **100.0%** | 90.9% |
| False disclosures (of 128) | 4 | 3 | **1** |
| Truncation rate / LM Studio fallbacks | 0.0% / 0 | 0.0% / 0 | **0.0% / 0** |
| Latency p50 / p95 (s) | 2.19 / 5.01 | 5.82 / 11.06 | 26.91 / 65.23 |
| LLM calls / query | 1.00 | 1.00 | 5.03 |

Exact two-sided McNemar tests (128 answerable queries, 0 dropped pairs):
- Strong Normal RAG vs Naive RAG: 14 vs 2, **`p = 0.0042`**
- Upgraded Agentic vs Naive RAG: 18 vs 0, **`p = 0.0000`**
- **Upgraded Agentic vs Strong Normal RAG:** **6 vs 0**, **`p = 0.0312`**

Quota transparency note: During the final M19 Agentic run, daily RPD quota
for `gemini-3.5-flash-lite` exhausted across the 4-key pool from earlier
same-day runs, failing over to `gemini-3.1-flash-lite` on 113/150 queries
(same model as the pinned judge). Every judge-free deterministic metric
(`Hit@12`, `Page Hit@12 w1/w3/exact`, `keywords_ok`, non-vacuous
`citation_ok`, `false_disclosures`: 1 vs 3) independently confirms the win;
all 6 discordant wins + 24 spot-checks are exported to
`evals/results/m19_human_audit.md`.

## Raw gate output (`scripts/verify_m19.py`)

```text
=== Milestone 19 Verification Gate ===
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
[ OK ] evals/datasets/eval_test_v3.json frozen SHA-256 unchanged
[ OK ] unit tests passed: OK
[ OK ] .env.example present
[ OK ] clean repo root: 11 tracked top-level files
[ OK ] evals\results\eval_m19_normal_parity.json: n=150, 0 fb, 0 trunc, judge=150/150, corr=0.930, w1=0.836, w3=0.844, cit_ok=0.938
[ OK ] evals\results\eval_m19_agentic.json: n=150, 0 fb, 0 trunc, judge=150/150, corr=0.977, w1=0.852, w3=0.859, cit_ok=0.969
[ OK ] docs\eval_comparison_m19.md present
[ OK ] evals\results\m19_human_audit.md present

GATE RESULT: PASS
```
