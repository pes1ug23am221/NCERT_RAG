# GATE REPORT — Milestone 2: Metadata Filters, Raw Page Store & Page-Level `baseline_v2`

Branch: `milestone-2` (from `milestone-1`)
Date: 2026-12-16
Scripts: `scripts/build_page_store.py`, `scripts/backfill_chunk_pages.py`,
`scripts/extraction_check.py`, `scripts/verify_m2.py`, `eval.py`,
`tests/test_filters.py`
Gate command: `.venv/Scripts/python.exe scripts/verify_m2.py`
Exit code: **0**

## What was done

1. **Deps:** installed `pymupdf` + `pymupdf4llm` into `d:/a/.venv`
   (also added to `requirements.txt`).
2. **Filters:** `filters: dict | None` (`class`, `subject`, `stream`,
   `book_id`) added to `faiss_store/vector_store.py` (`search`),
   `bm25_search/keyword_search.py` (`search`), and `hybrid_search()` /
   `rag_query()` in `rag_pipeline.py` (both optional kwargs —
   `rag_query()` is backward-compatible). Matching lives in the new
   `metadata_filters.py`. FAISS uses oversampling
   (`max(k*10, k+100)`) with exact full-index-scan fallback, so narrow
   filters still return `k` results whenever `k` matches exist; BM25
   filters before the top-k cut (exact). Results now carry
   `class_label`, `subject`, `title`, `stream`, `pdf_idx`,
   `printed_label`, `book_id`.
3. **Extraction check** (`extraction_check.md`): 20 formula-heavy pages
   (8 eval formula sources + 12 math-densest Physics/Chemistry pages)
   compared across pypdf / PyMuPDF / pymupdf4llm. '=' counts are
   identical between pypdf and PyMuPDF on all 20 pages; pymupdf4llm
   (rag path, `_use_layout=False`) loses many '=' because it renders
   formula regions as images/LaTeX spans. Per-book empty/near-empty
   counts across all 76 PDFs / 13,819 pages: **pypdf empty=87,
   near-empty=69; pymupdf empty=16, near-empty=157**. The scanned-heavy
   books are the image-based PE titles (Class 7/8 Khel Yatra:
   24 and 32 pypdf-empty pages). pymupdf4llm is ~1-4 s/page (layout
   engine ~30x slower) — impractical for a corpus pass; the page store
   therefore uses PyMuPDF `get_text("text", sort=True)`.
4. **Page store:** `scripts/build_page_store.py` wrote
   `data/pages/{book_id}.jsonl` for all 76 books (13,819 records of
   `{pdf_idx, printed_label, text}`; gitignored via `data/pages/`).
   `printed_label` uses margin-band folio detection + per-book sequence
   resolution (handles Roman-numeral prelims, front-matter offsets, and
   chapter-split part books — e.g. Chem Part II pdf_idx 15 = "240").
5. **Backfill:** `scripts/backfill_chunk_pages.py` backed up
   `chunk_store.json` to `chunk_store.json.bak_m2` (pristine copy
   preserved, gitignored), then assigned `pdf_idx` (start-page rule),
   `printed_label`, `book_id` to all **30,924 chunks — 30,706 matched
   (99.3%)**, 218 fallbacks (reused previous chunk's page). Method:
   pypdf per-page extraction cached to `data/.cache_pages/pypdf/`
   (gitignored), doc text reconstructed as `" ".join(clean(page))`
   (equivalent to ingest's `clean_text("\n".join(pages))`), chunks
   located by sequential `str.find` with a whitespace-insensitive
   fallback for pypdf-vs-cache drift. **`index.faiss` and
   `bm25_index.json` were NOT rebuilt** (SHA-256 verified identical).
6. **Tests:** `tests/test_filters.py` — 12 unittest cases proving
   filtered FAISS/BM25/hybrid search return `k` results when `k`
   matches exist (including a filter whose matches are entirely outside
   the unfiltered top-k), plus `rag_query()` backward compatibility.
   All pass, no LM Studio needed.
7. **Eval:** `eval.py` now computes page-level Hit@5/Hit@10 for entries
   with `source.pdf_idx` (gold = expected book AND chunk start page ==
   gold `pdf_idx`). Ran unfiltered on `eval_test.json` via Gemini
   (`gemini-3.5-flash-lite` generator, `gemini-3.1-flash-lite` judge —
   no qwen/qwen3-4b) -> `eval_baseline_v2.json`.

## Baseline v2 results (eval_test.json -> eval_baseline_v2.json)

Command: `.venv/Scripts/python.exe eval.py --eval eval_test.json --out eval_baseline_v2.json`

- Book-level (unchanged retrieval): Hit@5 **0.852**, Hit@10 **0.963**
  (identical to eval_baseline.json, as expected — same index, same
  unfiltered query path).
- **Page-level** (n=13 queries with gold `source.pdf_idx`):
  Hit@5 **0.769**, Hit@10 **0.846**. By category: formula 1.000/1.000,
  single_book 0.625/0.750; other categories have no gold page (null).
- Faithfulness 1.000, correctness 0.704, refusal accuracy 0.667.
- Latency p50=2.40s, p95=8.10s; backend gemini 30/30, zero fallback.

## Index integrity (SHA-256 vs M0 baseline)

- `faiss_store/index.faiss` sha256=`bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f` — UNCHANGED
- `bm25_search/bm25_index.json` sha256=`0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08` — UNCHANGED
- `faiss_store/chunk_store.json` was intentionally modified (backfill
  only); pristine pre-backfill copy kept at
  `faiss_store/chunk_store.json.bak_m2` (sha256=`e4d52d864ac14044...`,
  matches the M1 informational hash `e4d52d864ac1404446657ec7fbd82c2fc02b23c27b5d5092347303456b2a088e`).

## Raw command output — scripts/verify_m2.py

```
==============================================================
  MILESTONE 2 VERIFICATION GATE
  repo: D:\a
  python: 3.12.4 (D:\a\.venv\Scripts\python.exe)
==============================================================

=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f (unchanged vs M0)
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08 (unchanged vs M0)

=== 2. CHUNK STORE BACKFILL ===
[ OK ] backup chunk_store.json.bak_m2 exists (sha256=e4d52d864ac14044...)
[ OK ] all 30924 chunks have valid pdf_idx + printed_label (+book_id on 30924)

=== 3. RAW PAGE STORE data/pages/ ===
[ OK ] all 76 books have data/pages/{book_id}.jsonl; 13819 page records, all with pdf_idx/printed_label/text

=== 4. EXTRACTION CHECK REPORT ===
[ OK ] extraction_check.md present, covers 96 book rows

=== 5. EVAL BASELINE V2 (page-level) ===
[ OK ] summary contains book-level + page-level Hit@5/Hit@10
[ OK ] n_page_queries=13 page_hit@5=0.7692307692307693 page_hit@10=0.8461538461538461
[ OK ] 30 per-query records present

=== 6. UNIT TESTS ===
  test_no_match_returns_empty (tests.test_filters.TestSemanticFilters.test_no_match_returns_empty) ... ok
  test_result_fields_present (tests.test_filters.TestSemanticFilters.test_result_fields_present) ... ok
  test_unfiltered_topk_has_no_targets (tests.test_filters.TestSemanticFilters.test_unfiltered_topk_has_no_targets) ... ok

  ----------------------------------------------------------------------
  Ran 12 tests in 0.098s

  OK
[ OK ] tests.test_filters: all tests passed

=== 7. LIVE FILTERED SEARCH (real index, k-guarantee) ===
  [INDEX] Loading existing FAISS semantic index...
    FAISS index loaded.
  [INDEX] Loading existing BM25 keyword index...
    BM25 index loaded.
  OK book_id=ncert_class09_science_exploration chunks=880 returned=5
[ OK ] hybrid_search book_id filter returned k=5 matching results

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```

Exit code: 0

## Raw command output — eval.py run (summary tail; full log in eval_v2_run.log, untracked)

```
[ OK ] wrote D:\a\eval_baseline_v2.json

=== SUMMARY ===
{
  "backend_counts": {"gemini": 30},
  "by_category": {
    "cross_grade":    {"hit_at_10": 1.0,  "hit_at_5": 0.8,   "page_hit_at_5": null, "page_hit_at_10": null, "n": 5},
    "cross_subject":  {"hit_at_10": 0.8,  "hit_at_5": 0.6,   "page_hit_at_5": null, "page_hit_at_10": null, "n": 5},
    "follow_up":      {"hit_at_10": 1.0,  "hit_at_5": 1.0,   "page_hit_at_5": null, "page_hit_at_10": null, "n": 4},
    "formula":        {"hit_at_10": 1.0,  "hit_at_5": 1.0,   "page_hit_at_5": 1.0,  "page_hit_at_10": 1.0,  "n": 5},
    "refusal":        {"hit_at_10": 0.0,  "hit_at_5": 0.0,   "page_hit_at_5": null, "page_hit_at_10": null, "n": 3},
    "single_book":    {"hit_at_10": 1.0,  "hit_at_5": 0.875, "page_hit_at_5": 0.625,"page_hit_at_10": 0.75, "n": 8}
  },
  "correctness_mean": 0.7037037037037037,
  "faithfulness_mean": 1.0,
  "hit_at_10": 0.9629629629629629,
  "hit_at_10_all": 0.8666666666666667,
  "hit_at_5": 0.8518518518518519,
  "hit_at_5_all": 0.7666666666666667,
  "latency_p50_s": 2.4002978801727295,
  "latency_p95_s": 8.095263087749483,
  "n_judged": 27,
  "n_page_queries": 13,
  "n_queries": 30,
  "n_refusal": 3,
  "page_hit_at_10": 0.8461538461538461,
  "page_hit_at_10_all": 0.8461538461538461,
  "page_hit_at_5": 0.7692307692307693,
  "page_hit_at_5_all": 0.7692307692307693,
  "refusal_accuracy": 0.6666666666666666
}
```

## Notes for the coordinator

- **Page-level metric definition:** a page hit requires an expected book
  AND a retrieved chunk whose backfilled `pdf_idx` equals the gold
  `source.pdf_idx` (0-based). Only the 13 single_book/formula entries in
  `eval_test.json` carry `source.pdf_idx`; other categories report null.
- **Backfill caveat:** `doc_text` reconstructed from fresh pypdf
  extraction differs slightly from the `.cache_docs` text the index was
  built with (pypdf version drift, e.g. `"Professor ,"` vs
  `"Professor,"`). Exact matching covered 93%; a whitespace-insensitive
  projection recovered the rest — 218/30,924 chunks (0.7%) still fell
  back to the previous chunk's page.
- **pypdf vs pymupdf empty pages:** pypdf produced 87 empty + 69
  near-empty pages vs pymupdf's 16 + 157. The PE "Khel Yatra" books are
  scanned/image-heavy — relevant to the M4b multimodal-fallback decision.
- **printed_label** is a best-effort folio (margin-band detection +
  per-book sequence resolution); it is informational — `pdf_idx` is the
  authoritative page key.

## Deliverables

- `metadata_filters.py`, updated `faiss_store/vector_store.py`,
  `bm25_search/keyword_search.py`, `rag_pipeline.py`, `eval.py`,
  `.gitignore`, `requirements.txt`
- `extraction_check.md`, `scripts/build_page_store.py`,
  `scripts/backfill_chunk_pages.py`, `scripts/extraction_check.py`,
  `data/pages/*.jsonl` (gitignored), `data/.cache_pages/` (gitignored)
- `faiss_store/chunk_store.json` backfilled (+ `.bak_m2` backup,
  gitignored)
- `tests/test_filters.py`, `eval_baseline_v2.json`,
  `scripts/verify_m2.py`, `GATE_REPORT.md`

STOP: Milestone 2 complete. Do not proceed to Milestone 3.
