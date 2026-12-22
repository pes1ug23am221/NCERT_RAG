# Hybrid Agentic RAG (Gemini API) — Engineering Plan

## 1. Goal & Architecture Style

Extend the existing **NCERT Hybrid RAG** into a **Gemini-powered Hybrid Pipeline** with a single, clear execution model:
- **Deterministic Pipeline with Constrained LLM Steps** (not an open-ended tool-calling loop). Gemini is used for **structured JSON routing**, **optional single-retry gap refinement**, and **grounded answer generation**—while Python code deterministically handles filtering, retrieval, reranking, and page expansion.
- **Retrieval Core:** Keep `faiss_store/`, `bm25_search/`, `embeddings/` intact, adding metadata filtering (`filters`) to `hybrid_search()`, a warm-loaded cross-encoder reranker, and a raw page store.
- **LLM Client Abstraction:** Wrap Gemini (`google-genai` SDK) behind a thin interface (`generate`, `generate_structured`, `stream`) so we can A/B test against local LM Studio and fall back to local RAG if the API is unreachable.

---

## 2. Verified Current State & Dependencies

- **Corpus:** 76 NCERT PDFs (Classes 6–12), 30,924 chunks (`200` tokens, `50` overlap).
- **Chunk Metadata (Verified in `chunking/chunking.py`):** Chunks currently store `doc_id`, `chunk_id`, `source_filename`, `chunk_text`, `position`, and book-level fields (`class`, `class_label`, `subject`, `title`, `stream`, `total_pages`). **Chunks do NOT currently store `page_no`.**
  - `position ± 1` parent-window expansion works **without** rebuilding `index.faiss`.
  - `[Book, p. N]` citations require backfilling `pdf_idx` / `printed_label` onto `chunk_store.json` (by aligning against the page store) without re-embedding, *unless* we switch PDF extractors and re-index.
- **Query Embeddings:** `index.faiss` uses local `text-embedding-nomic-embed-text-v1.5` (768d) via LM Studio. **All query embeddings (and any offline chapter-title similarity) must continue using this exact model** unless `index.faiss` is rebuilt.

---

## 3. Architecture

```mermaid
flowchart TD
    IN["User Query + Session History + Student Profile (grade, subject, stream)"] --> ROUTER

    ROUTER["1. Gemini Router (Structured JSON: needs_retrieval, standalone_queries, grade_scope, subjects)"]
    ROUTER --> |"needs_retrieval = false"| DIRECT["Direct Grounded Reply / Refusal"]
    ROUTER --> |"needs_retrieval = true"| EXEC["2. Filtered Hybrid Retrieval (FAISS + BM25 + RRF)"]

    EXEC --> RERANK["3. Cross-Encoder Reranker (Top 30 -> Top 5) + Expand Window / Raw Page"]
    PAGES["Raw Page Store (data/pages/{book_id}.jsonl)"] -. "Lookup by pdf_idx / chunk position" .-> RERANK

    RERANK --> SUFF{"4. Sufficiency Check (Reranker Score + Sub-Query Coverage)"}
    SUFF --> |"Below threshold & retries == 0"| RETRY["Gemini Query Rewrite / Broaden grade_scope (max 1 retry)"]
    RETRY --> EXEC

    SUFF --> |"Sufficient or retry used"| GEN["5. Gemini Streamed Answer (Grounded + [Book, p. N] Citations)"]
```

---

## 4. Core Engineering Decisions

### 4.1 Student Profile is App State (Soft Default, Router Overrides)
- Persist `grade`, `subject`, and `stream` in `~/.ncert_rag/profile.json` with per-session CLI overrides.
- **Never hard-lock cross-subject queries:** Profile provides the default `class` and soft boost. The Gemini router's `subjects` and `grade_scope` (`"same" | "include_lower" | "any"`) override the profile whenever the user asks across subjects (e.g., a Science student asking about History) or looks ahead (`"any"`).

### 4.2 Router Schema & Session Context
- Pass a short rolling conversation summary + user query + profile to the Gemini router.
- Constrained JSON output:
  - `needs_retrieval: bool`
  - `standalone_queries: list[str]` (pronouns resolved from session history; split if multi-part)
  - `grade_scope: "same" | "include_lower" | "any"`
  - `subjects: list[str]` (empty = no subject restriction)
- No native function calling needed—Python executes the plan deterministically.

### 4.3 Raw Page Store & Formula Handling
- **No LLM text extraction on pages:** Store `{pdf_idx, printed_label, text}` per page in `data/pages/{book_id}.jsonl` (handles Roman-numeral front matter and chapter-split PDFs accurately).
- **Formula & Layout Check:** Before committing to `pypdf`, test extraction quality on 20 formula/equation-heavy NCERT pages (Physics/Chemistry/Math). Use `pymupdf4llm` / PyMuPDF if cleaner, and use **Gemini multimodal (page image)** as a targeted fallback only when a retrieved page contains garbled equations or referenced figures (`"see Fig. X.Y"`).

### 4.4 Reranker & Sufficiency Check
- **Reranker:** Warm-load a lightweight cross-encoder (`bge-reranker-base` or `ms-marco-MiniLM`) once per process on CPU to score top-30 RRF candidates → top-5.
- **Sufficiency Check:** Check top reranker score against a calibrated threshold and verify every `standalone_query` has ≥1 hit above threshold. Allow **at most 1 retry** (rewrite query or widen `grade_scope`).

### 4.5 Grounding, Refusal & Operational Safeguards
- **Strict Grounding:** Generation prompt instructs Gemini to answer *only* from retrieved pages and explicitly state *"Not covered in the selected NCERT textbooks"* when evidence is absent.
- **API & Resilience:** Read `GEMINI_API_KEY` from env (never committed); implement retry with exponential backoff, per-query token budget, request timeouts, and automatic fallback to local LM Studio RAG if Gemini is unreachable.
- **Latency Budget:** Target **p50 < 4s**, **p95 < 10s**; stream the final Gemini response.

### 4.6 Defer Full Catalog (`book_catalog.json`) Until Eval Proves Need
- `data/metadata.json` + `grade_scope` filters already handle most routing.
- Only build `book_catalog.json` (PyMuPDF `get_toc()` + regex fallback + Gemini 1-line summaries + `nomic` chapter-title embeddings) if Phase 1–3 evals show queries failing due to missing chapter-level routing.

---

## 5. Evaluation & Phased Rollout

1. **Phase 1 — Eval Set & Baseline:** Create 40–60 labeled queries covering single-book, cross-grade, cross-subject, formula-heavy, follow-up, and "not in textbook" (refusal) cases. Measure baseline **Hit@k**, **citation page accuracy**, **answer faithfulness/correctness** (LLM-as-judge + manual spot-check), **refusal accuracy**, **latency (p50/p95)**, and **token/call cost**.
2. **Phase 2 — Metadata Filters & Raw Page Store:** Add `filters` to `hybrid_search()`, `faiss_store`, and `bm25_search`. Test PDF extraction on 20 formula-heavy pages, build `data/pages/{book_id}.jsonl` with `{pdf_idx, printed_label, text}`, and backfill page labels onto `chunk_store.json`.
3. **Phase 3 — Reranker & Parent-Window Expansion:** Warm-load cross-encoder reranker + `position ± 1` / raw-page expansion. **Benchmark against Phase 1 baseline before adding any LLM routing.**
4. **Phase 4 — Gemini Client, Router, Profile & Single Retry:** Implement `llm_client.py`, `~/.ncert_rag/profile.json`, rolling session memory, structured Gemini router, streamed grounded generation, and 1-retry fallback.
5. **Phase 5 — CLI & A/B Benchmark:** Add `agent_cli.py`, run the full eval suite, and keep only changes that measurably beat the Phase 3 baseline.
6. **Phase 6 — Optional Book Catalog:** Build `book_catalog.json` only if Phase 5 error analysis shows chapter-level routing gaps.
