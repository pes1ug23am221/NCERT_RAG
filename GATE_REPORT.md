# GATE_REPORT.md -- Milestone 17

Agentic quality fixes and dev-set retrieval ablations on branch
`milestone-17` (branched from `milestone-16` @ `5771672`). All tuning and
ablations ran on `eval_test_v2.json` (dev) only; `eval_test_v3.json` and
`eval_test_v3.1.json` were untouched.

Gate command: `.venv/Scripts/python.exe -u scripts/verify_m17.py` ->
**exit 0 -- GATE RESULT: PASS**.

## What was changed

1. **`agent/pipeline.py`**
   - Added M17 false-disclosure guard (`_should_recheck_disclosure` +
     `_maybe_recheck_disclosure`, `enable_disclosure_guard=True` default):
     re-asks once when strong retrieval evidence and query keyword overlap
     contradict a `"not covered"` disclosure.
   - Updated `_ANSWER_SYSTEM`: derive equivalent formula forms when
     constituent relations are present; precise bullet-level attribution;
     do not attach NCERT book citations to the disclosure sentence itself.
   - Confirmed `_router_triggers` has no `cleanup-changed` trigger.
2. **`config.py`**
   - Lowered `AGENT_RETRIEVAL_K` from `24` to `12` based on dev ablations
     below (higher Page Hit@12 and ~2x faster retrieval).
3. **`eval.py`**
   - Added live ASCII progress bar + elapsed/ETA meter per query.
4. **Tests & scripts**
   - `tests/test_m17_guard.py` (4 mocked tests; full mocked suite: 148/148 OK).
   - `scripts/m17_dev_ablations.py` -> `m17_dev_ablations.json`.
   - `scripts/verify_m17.py`.

## Dev retrieval ablations (`eval_test_v2.json`, 47 queries)

| Arm | Book@12 | Exact | w1 (+/-1) | w3 (+/-3) | Time |
|---|---:|---:|---:|---:|---:|
| `reranked_k12` | 1.0000 | 0.8049 | 0.8780 | 0.9268 | 30.9s |
| `agent_default_k24` | 1.0000 | 0.8537 | 0.9512 | 0.9512 | 34.5s |
| `agent_filters_off` | 1.0000 | 0.8780 | 0.9756 | 0.9756 | 34.2s |
| `agent_cleanup_off` | 1.0000 | 0.8537 | 0.9512 | 0.9512 | 26.3s |
| **`agent_k12` (adopted)** | **1.0000** | **0.8780** | **0.9756** | **0.9756** | **18.1s** |

## Honest note on false disclosures (dev)

The guard fired as designed on `v2-04`, `v2-16`, `v2-20`, and `v2-28`,
and M14 stream recovery caught an in-band SSE 503 on `v2-23` after 73
chars (`n_truncated=0`). Even after re-checking, `gemini-3.5-flash-lite`
still repeated the disclosure on `v2-16` (`false_disc=4` across 41
non-refusal dev items, `ref_acc=1.0`). M18 measures whether `reranked +
history` (E1/E2) avoids those false disclosures on `v3.1`.

## Raw gate output (`scripts/verify_m17.py`)

```text
=== Milestone 17 Verification Gate ===
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
[ OK ] unit tests passed: OK
[ OK ] dev ablations complete: ['reranked_k12', 'agent_default_k24', 'agent_filters_off', 'agent_cleanup_off', 'agent_k12']
[ OK ] eval_m17_dev_agent.json: n=47, corr=0.756, ref_acc=1.000, false_disc=4, 0 fallback, 0 truncated

GATE RESULT: PASS
```
