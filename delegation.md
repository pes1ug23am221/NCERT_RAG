# Devin Delegation Playbook — Hybrid Agentic RAG

## Operating Model
- **Environment:** Devin runs **locally on this machine** with direct access to `d:/a` (repo), `d:/abc/gemini_harness.py`, `d:/abc/.gemini_keys`, LM Studio (`http://127.0.0.1:1234/v1`), `data/books/` (76 PDFs), `faiss_store/index.faiss`, and `bm25_search/bm25_index.json`.
- **Role Split:** **Devin** writes all code, tests, and verification scripts. **Coordinator (us)** writes **zero code** and only reviews diffs, `GATE_REPORT.md`, and test outputs at each **Milestone Gate**.
- **Branch & Stop Rule:** One branch + PR per milestone (`milestone-1`, `milestone-2`, ...). Devin **never merges** and **must stop** after each milestone—no starting the next milestone, no out-of-scope refactors, and no "while I'm here" edits. If a requirement conflicts with the repo, **ask instead of guessing**.

---

## Global Guardrails (Mirrored in `AGENTS.md` + Every Prompt)
1. **Index Integrity:** Do **not** rebuild `faiss_store/index.faiss`, `bm25_search/bm25_index.json`, or `data/embeddings.npy`. Record and compare **SHA-256 hashes** before and after each milestone.
2. **Embedding Convention:** `embeddings/embeddings.py` embeds raw text **without** `search_query:` / `search_document:` prefixes. Keep raw text in `embed_query()` and any chapter-title similarity so vectors match `index.faiss`.
3. **Backward Compatibility:** Keep `rag_query()` in `rag_pipeline.py` backward-compatible.
4. **Windows `cp1252` Safety:** All `print()` statements must be strictly **ASCII-only**.
5. **Secrets & Harness:** Reuse `d:/abc/gemini_harness.py` (`KeyPool`, `_get_pool()`, `MODELS`, 429 rotation, `get_daily_stats()`). Never hardcode keys, print `d:/abc/.gemini_keys`, or commit `.gitignore`d files (`data/pages/` must also be gitignored).
6. **Gate Evidence:** Every milestone must deliver `scripts/verify_m<N>.py` and `GATE_REPORT.md` with raw command outputs.

---

## Milestone 0: Environment & Resource Preflight Check

### Goal
Verify every local file, index, model endpoint, and harness dependency is reachable and healthy before starting M1. *(Read-only check—no changes to existing RAG code or indexes.)*

### Task Brief for Devin
- Create `scripts/verify_m0.py` (ASCII-only output) that checks and prints:
  1. **Data & Indexes:** Confirm `data/metadata.json` (76 books), `data/books/` PDFs, `faiss_store/index.faiss`, `faiss_store/chunk_store.json`, `bm25_search/bm25_index.json`, and `data/embeddings.npy` exist.
  2. **Baseline SHA-256 Hashes:** Compute and print SHA-256 hashes of `faiss_store/index.faiss` and `bm25_search/bm25_index.json`.
  3. **LM Studio (`http://127.0.0.1:1234/v1`):** Ping `text-embedding-nomic-embed-text-v1.5` (confirm 768d embedding) and `qwen/qwen3-4b` (confirm chat response).
  4. **Existing RAG Smoke Test:** Run `rag_query("What is Ohm's law?")` and confirm non-empty answer + sources without errors.
  5. **Gemini Harness:** Import `d:/abc/gemini_harness.py`, confirm `d:/abc/.gemini_keys` is detected, and print `get_daily_stats()` (never read or print key values).
  6. **Python Packages:** Report availability of `faiss`, `numpy`, `pypdf`, `rank_bm25`, `requests`, and whether `pymupdf`, `pymupdf4llm`, and `sentence-transformers` are installed (needed in M2/M3).
- Save raw outputs in `GATE_REPORT.md` and **stop**.

### Deliverables
- `scripts/verify_m0.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] `scripts/verify_m0.py` exits 0 with all required resources healthy.
- [ ] Baseline SHA-256 hashes recorded for M1–M5 integrity checks.
- [ ] Gemini `get_daily_stats()` and LM Studio endpoints confirmed working.

---

## Milestone 1: Eval Set & Book-Level Baseline

### Goal
Build a split tuning/held-out eval set (40–60 queries) and measure **book-level** baseline metrics on the existing RAG. *(Page-level metrics start in M2 after page backfill.)*

### Task Brief for Devin
- Create `eval_tune.json` (~20 queries) and `eval_test.json` (~25–40 frozen held-out queries) covering:
  - Single-book factual
  - Cross-grade (e.g., Grade 11 topic needing Grade 10 context)
  - Cross-subject
  - Formula/equation-heavy
  - Follow-up / conversational *(expected to fail on M1/M3 by design—state in report)*
  - Out-of-scope ("not in textbook" refusal)
- For single-book/formula queries, sample random pages from the PDFs and generate questions from those pages so gold page labels are accurate by construction. Leave cross-grade/follow-up/refusal queries flagged for **human verification (~15 queries)** at the gate.
- Implement `eval.py` measuring:
  - **Book-level** `Hit@5` and `Hit@10` (since chunks lack `page_no` until M2)
  - Answer faithfulness & correctness (using a **separate judge model** from the generator, kept identical across all milestones)
  - Refusal accuracy
  - Latency (`p50`, `p95`)
  - Backend used per query (`lm_studio` vs `gemini`, flagging any fallback)
- Run on `eval_test.json` → save `eval_baseline.json`.
- Do **not** modify `rag_pipeline.py`, `faiss_store/`, or `bm25_search/`.

### Deliverables
- `eval_tune.json`, `eval_test.json`
- `eval.py`, `eval_baseline.json`
- `scripts/verify_m1.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] **Human check:** Manually verify `expected_books` and `expected_pages` for the ~15 cross-grade, follow-up, and refusal queries in `eval_test.json`.
- [ ] Confirm `eval_tune.json` (~20) and `eval_test.json` (~25–40) have zero overlap and all filenames exist in `data/metadata.json`.
- [ ] Verify `GATE_REPORT.md` shows `scripts/verify_m1.py` exited 0 and SHA-256 hashes of `index.faiss` and `bm25_index.json` are unchanged.

---

## Milestone 2: Metadata Filters, Raw Page Store & Page-Level `baseline_v2`

### Goal
Add metadata filtering to `hybrid_search()`, build `data/pages/{book_id}.jsonl`, backfill page labels onto `chunk_store.json`, and record the **page-level** `eval_baseline_v2.json`.

### Task Brief for Devin
- **Filters:** Add optional `filters: dict | None` (`class`, `subject`, `stream`, `book_id`) to `faiss_store/vector_store.py`, `bm25_search/keyword_search.py`, and `hybrid_search()` in `rag_pipeline.py`. Use oversampling or `faiss.IDSelectorBatch` / BM25 mask so narrow filters still return full `k` results when `k` matching chunks exist. Return `class_label`, `subject`, `title`, `stream`, `pdf_idx`, `printed_label` in search results.
- **Formula Extraction Check:** Test `pypdf` vs `pymupdf4llm` / PyMuPDF on 20 formula-heavy NCERT pages. Report per-book counts of empty/near-empty (scanned) pages across all 76 PDFs (including chapter-split PDFs) in `extraction_check.md`.
- **Raw Page Store:** Extract all 76 PDFs into `data/pages/{book_id}.jsonl` (gitignored) with `{pdf_idx, printed_label, text}` per page (handling Roman numerals and chapter-split PDFs).
- **Backfill Page Labels:** Backup `faiss_store/chunk_store.json`, then backfill `pdf_idx` and `printed_label` onto every chunk. **Rule:** if a chunk spans two pages, assign the **page where it starts**. Do **not** rebuild `index.faiss` or `bm25_index.json`.
- **Tests + `baseline_v2`:** Add unit tests proving filtered search returns `k` results when `k` matches exist and `rag_query()` is unchanged. Re-run unfiltered `eval.py` on `eval_test.json` → save `eval_baseline_v2.json` (with **page-level** `Hit@5` and `Hit@10`).

### Deliverables
- Updated `faiss_store/vector_store.py`, `bm25_search/keyword_search.py`, `rag_pipeline.py`, `.gitignore`
- `extraction_check.md`, `scripts/build_page_store.py`, `data/pages/*.jsonl`
- Updated `faiss_store/chunk_store.json` (with `pdf_idx`, `printed_label`)
- `eval_baseline_v2.json`, `scripts/verify_m2.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] Verify SHA-256 hashes of `index.faiss` and `bm25_index.json` are **identical** to M1.
- [ ] Review `extraction_check.md`: check formula quality and scanned-page counts; decide whether M4b needs multimodal page-image fallback.
- [ ] Verify `scripts/verify_m2.py` checks chapter-split PDFs, confirms filtered search returns `k` results, and `eval_baseline_v2.json` reports page-level `Hit@5`.

---

## Milestone 3: Cross-Encoder Reranker & Parent-Window Expansion

### Goal
Add warm-loaded cross-encoder reranking and raw parent-window/page expansion, beating `eval_baseline_v2.json` **before** adding Gemini routing.

### Task Brief for Devin
- Create `reranker/` that warm-loads a lightweight cross-encoder (`bge-reranker-base` or `ms-marco-MiniLM`) **once per process** on CPU, scoring top-30 RRF candidates down to top-5.
- Tune reranker/expansion parameters **only on `eval_tune.json`** (never on `eval_test.json`).
- Add deterministic expansion using `position ± 1` in `chunk_store.json` or raw page text from `data/pages/{book_id}.jsonl`.
- Add an automated test verifying every expanded context string is an **exact substring** of `data/pages/{book_id}.jsonl` (verbatim guarantee—no LLM paraphrasing).
- Run `eval.py` on frozen `eval_test.json` → save `eval_m3.json`.

### Deliverables
- `reranker/` package + `config.py` flags
- Expansion helper + verbatim substring test
- `eval_m3.json`, `scripts/verify_m3.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] **Numeric Gate:** `eval_m3.json` must beat `eval_baseline_v2.json` page-level `Hit@5` by **>= +5 percentage points**, with **zero category regression** and `p95` total latency `< 10s`.
- [ ] Automated verbatim substring test passes (exit code 0).
- [ ] Confirm cross-encoder loads once per process.

---

## Milestone 4a: Gemini Client & Student Profile

### Goal
Build and unit-test the Gemini API client wrapper (on top of `d:/abc/gemini_harness.py`) and persistent student profile before writing any routing/pipeline logic.

### Task Brief for Devin
- **`agent/llm_client.py`:** Thin interface (`generate`, `generate_structured`, `stream`) wrapping `d:/abc/gemini_harness.py` (`_get_pool()`, `KeyPool`, `MODELS`, 429 rotation, `get_daily_stats()`). Send custom payloads via the pool's selected `(lim.key, model)` rather than calling the hardcoded `call_gemini()`. Enforce per-query token budget, request timeouts, and automatic fallback to local LM Studio (returning `backend_used` metadata on every call).
- **`agent/profile.py`:** Persistent JSON at `~/.ncert_rag/profile.json` (`grade`, `subject`, `stream`) with per-session overrides.
- Write unit tests with a mocked `llm_client` testing structured JSON parsing, 429 rotation handling, token-budget enforcement, local fallback flagging, and profile persistence.

### Deliverables
- `agent/llm_client.py`, `agent/profile.py`
- Unit tests, `scripts/verify_m4a.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] `scripts/verify_m4a.py` passes all mocked unit tests (exit code 0).
- [ ] Check `get_daily_stats()` quota report to confirm sufficient free-tier budget for M4b/M5 evals.
- [ ] Confirm `git diff` contains zero API keys or edits to `d:/abc/`.

---

## Milestone 4b: Gemini Router, Session Memory, Pipeline Loop & Refusal

### Goal
Build the Gemini-powered routing, session memory, single-retry sufficiency check, and grounded generation pipeline.

### Task Brief for Devin
- **`agent/router.py`:** Gemini structured JSON router (NOT rule-based) returning `{needs_retrieval, standalone_queries, grade_scope: "same"|"include_lower"|"any", subjects}`. Uses rolling conversation summary to resolve follow-up pronouns before retrieval.
- **Soft Profile Filtering:** Profile (`grade`, `subject`, `stream`) acts as default/soft boost; router `subjects` and `grade_scope` override it for cross-subject or look-ahead queries.
- **`agent/pipeline.py`:**
  1. Route query
  2. Run filtered `hybrid_search` + rerank + raw page expansion
  3. Sufficiency check (reranker threshold tuned on `eval_tune.json` + sub-query coverage); allow **at most 1 retry** (rewritten query or widened `grade_scope`)
  4. Stream grounded answer citing `[Book, p. N]` (flagging `"Fig. X.Y"` references; **only** include Gemini multimodal page-image fallback if `extraction_check.md` showed PyMuPDF fails on equations)
  5. Strict refusal when textbooks do not cover the question
- Write mocked unit tests for cross-subject override, retry cap = 1, follow-up pronoun resolution, and refusal.

### Deliverables
- `agent/router.py`, `agent/pipeline.py`
- Mocked unit tests, `scripts/verify_m4b.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] `scripts/verify_m4b.py` passes all mocked unit tests (exit code 0).
- [ ] Run 3 live smoke tests: cross-subject query from Science profile, follow-up query, and out-of-scope refusal.

---

## Milestone 5: CLI & Full A/B Benchmark

### Goal
Expose the Gemini Agentic RAG via `agent_cli.py` and run the clean 3-way A/B benchmark on frozen `eval_test.json`.

### Task Brief for Devin
- Create `agent_cli.py` supporting interactive chat (rolling memory), single-query mode, `--grade`/`--subject`/`--stream`/`--show-profile`, streaming output, and `--trace` (router JSON, filters, reranker scores, retry count, backend used, token cost).
- Update `eval.py` to log `backend_used`, LLM call count, and token cost per query, and **fail/flag any benchmark run contaminated by local fallback**.
- Run `eval_test.json` across `baseline_v2`, `m3_reranked`, and `m5_agentic` using the **same separate judge model** → save `eval_comparison.md`.
- Update `README.md` and `requirements.txt`.

### Deliverables
- `agent_cli.py`, `eval_comparison.md`, updated `README.md` & `requirements.txt`
- `scripts/verify_m5.py`, `GATE_REPORT.md`

### Verification Gate (Coordinator)
- [ ] **No fallback contamination:** Confirm 100% of `m5_agentic` eval queries were served by Gemini (zero silent fallbacks).
- [ ] **Numeric Gate:** `m5_agentic` beats `baseline_v2` and `m3_reranked` on cross-grade, follow-up, and refusal accuracy, with **zero regression** on single-book `Hit@5` vs `m3_reranked`.
- [ ] **Latency Gate:** `p50` TTFT `< 4s` and `p95` total `< 10s`.
- [ ] `git status` is clean of `.env`, keys, and large binaries.

---

## Milestone 6 (Conditional): Book Catalog (`book_catalog.json`)

### Trigger Condition
**Only execute Milestone 6 if Milestone 5 error analysis (`eval_comparison.md`) shows queries failing due to missing chapter-level routing.**

### Task Brief for Devin
- Extract chapter TOC and page ranges via PyMuPDF `get_toc()` + regex fallback.
- Use Gemini offline only for 1-line chapter summaries/tags; link cross-grade chapters via `nomic-embed-text-v1.5` (raw text, no prefixes) cosine similarity.
- Wire `book_catalog.json` into `agent/router.py` and re-run `eval.py` on `eval_test.json`.

### Verification Gate (Coordinator)
- [ ] Confirm `book_catalog.json` improves `Hit@5` on the previously failing queries in `eval_test.json`.
