# GATE_REPORT.md -- Milestone 16

Eval data corrections (`eval_test_v3.1.json`) on branch `milestone-16`
(branched from `milestone-15` @ `c03a072`). `eval_test_v3.json` remains
frozen and untouched.

Gate command: `.venv/Scripts/python.exe scripts/verify_m16.py` ->
**exit 0 -- GATE RESULT: PASS**.

## Summary of changes

- **`scripts/audit_gold_v3.py`** -- reusable deterministic gold audit
  against `data/pages/*.jsonl` (book existence, multi-page `pdf_idx_set`
  +/-3 windows, cross-book keyword presence, tune/dev overlap).
- **`scripts/build_eval_v3_1.py`** -> `eval_test_v3.1.json` +
  `EVAL_V3_1_CHANGELOG.md` (8 evidence-backed updates):
  - `v3-045` (ecological succession) -> `refusal_near` (`0` corpus hits).
  - `v3-057` (radioactive decay law / half-life) -> `refusal_near` (`0` corpus hits in Physics).
  - `v3-040` (SEBI) -> `pdf_idx: 26` (was `13`).
  - `v3-047` (Kepler's 3rd law) -> `pdf_idx_set: [148, 152]`.
  - `v3-062` (escape velocity) -> `pdf_idx_set: [150, 151]` + equivalent formula note.
  - `v3-107` (Le Chatelier pressure) -> loosened phrasing.
  - `v3-126` (heart chambers) -> `pdf_idx_set: [103]` + clarified wording.
  - `v3-130` (stomach acid) -> `pdf_idx_set: [38, 96]` + loosened Ch.2/Ch.5 point.
- **`eval_test_v3.json` SHA-256:** `21619b86fd0f7728797af1f283d0eccf85b51c0494534f5fc2e29dae5edce66a` (unchanged).

## Raw gate output (`scripts/verify_m16.py`)

```text
=== Milestone 16 Verification Gate ===
[ OK ] SHA-256 unchanged: faiss_store/index.faiss (bc2574724cae...)
[ OK ] SHA-256 unchanged: bm25_search/bm25_index.json (0d50c74c6792...)
[ OK ] SHA-256 unchanged: data/embeddings.npy (b855082c1fac...)
{
  "eval_file": "eval_test_v3.1.json",
  "n_total": 150,
  "n_answerable": 128,
  "n_refusal": 22,
  "missing_expected_books": [],
  "unexpected_missing_keywords_all_books": [],
  "unexpected_missing_keywords_src_w3": [],
  "overlaps_with_tune_dev": []
}
[ OK ] counts match: 150 total (128 answerable, 22 refusal)
[ OK ] all expected books exist in data/pages/
[ OK ] 0 unexpected missing required_keywords across expected_books
[ OK ] 0 overlap with tune/dev sets

GATE RESULT: PASS
```
