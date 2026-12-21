# GATE_REPORT.md -- Milestone 18

Clean 4-way Gemini-only benchmark on `eval_test_v3.1.json` (150 queries:
128 answerable, 22 refusals) on branch `milestone-18` (branched from
`milestone-17` @ `9907aaa`).

Gate command: `.venv/Scripts/python.exe -u scripts/verify_m18.py` ->
**exit 0 -- GATE RESULT: PASS**.

## Headline results (`eval_comparison_v3_1.md`)

Generator: `gemini-3.5-flash-lite` | Pinned judge: `gemini-3.1-flash-lite`
(600/600 verdicts, 0 judge unavailable, 0 dropped pairs, 0 LM Studio
fallback, 0 truncations).

| Metric | baseline | E1: reranked+hist | E2: reranked+cleanup | E3: agentic (M17) |
|---|---:|---:|---:|---:|
| Correctness (non-refusal) | 83.6% (76.2-89.0%) | 84.4% (77.1-89.6%) | 87.5% (80.7-92.2%) | **93.8% (88.1-96.8%)** |
| Hit@12 book | 99.2% | 98.4% | 99.2% | 99.2% |
| Page Hit@12 w1 (+/-1, primary) | 77.3% | 83.6% | 83.6% | 82.0% |
| Page Hit@12 w3 (+/-3, primary) | 82.0% | 84.4% | 85.9% | 84.4% |
| Page Hit@12 exact | 70.3% | 75.0% | 75.8% | 71.9% |
| Faithfulness mean | 99.4% | 100.0% | 100.0% | 100.0% |
| Refusal / disclosure accuracy | 100.0% | 100.0% | 95.5% | 100.0% |
| False disclosures (of 128) | 4 | 3 | 4 | **2** |
| Truncation rate | 0.0% | 0.0% | 0.0% | 0.0% |
| LM Studio fallback queries | 0 | 0 | 0 | 0 |
| Latency p50 / p95 (s) | 2.19 / 5.01 | 2.47 / 5.13 | 4.95 / 8.65 | 6.49 / 12.28 |
| LLM calls / query | 1.00 | 1.00 | 2.00 | 2.40 |
| Total tokens / query | 3546 | 8048 | 8159 | 8534 |

Exact two-sided McNemar tests (correctness, 0 dropped pairs):
- E3 vs `baseline`: 18 vs 5, **`p = 0.0106`** (significant)
- E3 vs `reranked_history_E1`: 15 vs 3, **`p = 0.0075`** (significant)
- E3 vs `reranked_cleanup_E2`: 11 vs 3, **`p = 0.0574`** (borderline; E3 +6.3 pp, 100% vs 95.5% refusal, 2 vs 4 false disclosures)

Live M14/M17 mechanisms observed during Arm 4 (`agentic`):
- **4** in-band SSE 503 stream interruptions caught and recovered cleanly (`n_truncated=0`).
- **10** disclosure-guard re-checks triggered (false disclosures fell from 5 in M13 to **2**).

## Default-config note

Strictly under the pre-committed rule (`p < 0.05` vs *both* E1 and E2), `eval_comparison_v3_1.md` keeps `reranked + history` (E1) as the conservative default (`p = 0.0574` vs E2). Practically, `agentic` (E3) is the decisive quality winner (`93.8%` vs `84.4%` E1 and `87.5%` E2, `100%` faithfulness, `100%` refusal, only +6% more tokens than E1) if the ~4s higher p50 latency is acceptable.

## Raw gate output (`scripts/verify_m18.py`)

```text
=== Milestone 18 Verification Gate ===
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
[ OK ] eval_test_v3.json frozen SHA-256 unchanged
[ OK ] eval_v3_1_baseline.json: n=150, 0 fb, 0 trunc, judge=150/150, corr=0.836, w1=0.773, w3=0.820
[ OK ] eval_v3_1_reranked.json: n=150, 0 fb, 0 trunc, judge=150/150, corr=0.844, w1=0.836, w3=0.844
[ OK ] eval_v3_1_reranked_cleanup.json: n=150, 0 fb, 0 trunc, judge=150/150, corr=0.875, w1=0.836, w3=0.859
[ OK ] eval_v3_1_agentic.json: n=150, 0 fb, 0 trunc, judge=150/150, corr=0.938, w1=0.820, w3=0.844
[ OK ] eval_comparison_v3_1.md present and non-trivial

GATE RESULT: PASS
```
