# Hybrid Agentic RAG (Gemini API) — Engineering Plan

## 1. Goal & Scope

Extend the existing **NCERT Hybrid RAG** into a **Gemini-powered Hybrid Agentic RAG** with a clean boundary between the **retrieval engine** and the **agent layer**:
- **Retrieval Engine (existing packages):** Keep `pdf_processing/`, `chunking/`, `embeddings/`, `faiss_store/`, `bm25_search/` intact as the core search layer, adding only **metadata filtering** (`filters` param in `hybrid_search()`) and a **raw page store** (`pages/{book_id}.jsonl`). No FAISS/BM25 index rebuild required.
- **Agent & Generation Layer (new `agent/` package + Gemini API):** Uses **Gemini API** (native structured outputs & function calling) for intent routing, query decomposition, gap checking, and grade-tailored cited answers.

---

## 2. Architecture

```mermaid
flowchart TD
    IN["User Query + Student Profile (App State: grade, subject, stream)"] --> ROUTER

    subgraph AGENT["Agent Layer (Gemini API - Separate agent/ Package)"]
        ROUTER["1. Gemini Router (Structured JSON: needs_retrieval, sub_queries, grade_scope, subjects)"]
        ROUTER --> |"No Retrieval (Chat / Catalog)"| DIRECT["Direct Answer (from Gemini / book_catalog.json)"]
        ROUTER --> |"Needs Retrieval"| EXEC["2. Run Sub-Queries + Deterministic Profile Filters"]
    end

    EXEC --> RAG["Existing Hybrid RAG (Filtered FAISS + BM25 + RRF)"]
    RAG --> RERANK["3. Cross-Encoder Reranker (Top 30 -> Top 5) + Parent-Window / Raw Page Expansion"]
    RERANK --> PAGES["Raw Page Store (pages/{book_id}.jsonl)"]
    PAGES --> RERANK

    RERANK --> SUFF{"4. Sufficiency Check (Reranker Score + Sub-Query Coverage + Gemini Gap Check)"}
    SUFF --> |"Insufficient & Retries < 2"| RETRY["Rewrite Query / Widen Grade Scope (class <= profile.grade)"]
    RETRY --> EXEC

    SUFF --> |"Sufficient or Max Retries"| GEN["5. Gemini Final Answer (Grade-Tailored + [Book, p. N] Citations)"]
```

---

## 3. Core Engineering Decisions

### 3.1 Student Profile is App State (Not an LLM Tool)
- Store `grade`, `subject`, and `stream` in a persistent local config (e.g., `~/.ncert_rag/profile.json`) with per-session CLI overrides.
- Inject the profile deterministically into:
  1. Retrieval filters (`class`, `subject`, `stream`).
  2. The Gemini generation prompt (*"Explain at Class {grade} level"*).
- Do **not** waste tool calls asking the LLM to read/update its own config.

### 3.2 Filtered Hybrid Retrieval First
- Add `filters: dict | None` (`class`, `subject`, `stream`, `book_id`) to `hybrid_search()` in `rag_pipeline.py`, `faiss_store/vector_store.py`, and `bm25_search/keyword_search.py`.
- Cross-grade lookups (e.g., a Grade 11 student needing a Grade 10 concept) are handled by setting `grade_scope: "include_lower"` (`class <= profile.grade`) rather than guessing book titles.

### 3.3 Raw Page Store & Parent-Window Expansion (No LLM Page Extraction)
- Do **not** pass book pages through an LLM to "extract" text—that adds latency and risks corrupting formulas, equations, and exact wording.
- Maintain a pre-extracted raw page store (`data/pages/{book_id}.jsonl`) keyed by printed page number and PDF page index.
- On a retrieval hit, expand to a parent window (`±1` chunk or the full raw page text) deterministically.

### 3.4 Cross-Encoder Reranking
- Retrieve top-30 candidates from `hybrid_search()` and rerank to top-5 using a lightweight cross-encoder (e.g., `ms-marco-MiniLM` / `bge-reranker-base`) before checking sufficiency or generating.

### 3.5 Deterministic Book Catalog (`book_catalog.json`)
- **Structure & Page Numbers:** Extract chapters and page ranges using PyMuPDF `get_toc()` where available, with regex parsing on TOC pages as fallback.
- **Page Offsets:** Store the **printed-to-PDF page offset** per book so `[Book, p. N]` citations match printed NCERT page numbers.
- **Summaries & Cross-Grade Links:** Use Gemini offline only for 1-line chapter/book summaries and topic tags; compute cross-grade topic similarity via embeddings over chapter titles/summaries rather than a manually curated curriculum graph.

### 3.6 Bounded Agentic Loop & Sufficiency Check
- **Fast Check:** Check reranker score thresholds and ensure every sub-query has at least one hit above threshold.
- **Gemini Gap Check:** If scores are borderline or a multi-part query is partially unanswered, Gemini rewrites the query or widens the grade filter (hard-capped at **1–2 retries**).

---

## 4. Agent Toolset (Minimal & Deterministic)

| Tool / Action | Responsibility |
|---|---|
| `lookup_books(grade, subject, keyword)` | Queries `data/metadata.json` + `book_catalog.json` for matching books, chapters, and page ranges. |
| `search_rag(query, filters, k)` | Calls filtered `hybrid_search()` + cross-encoder reranker. |
| `get_page_text(book_id, page_start, page_end)` | Returns exact, unmodified raw text from `data/pages/{book_id}.jsonl`. |

---

## 5. Implementation Phases

1. **Phase 1 — Eval Set & Baseline:** Build a 40–60 query benchmark (single-book, cross-grade, formula-heavy, off-topic, conversational) with labeled expected books and printed page numbers. Measure baseline `Hit@k`, citation page accuracy, and latency on the current `rag_pipeline.py`.
2. **Phase 2 — Metadata Filters & Raw Page Store:** Add `filters` support to `hybrid_search()`, `faiss_store`, and `bm25_search`. Generate `data/pages/{book_id}.jsonl` with PDF-to-printed page offsets.
3. **Phase 3 — Reranker & Parent-Window Expansion:** Add cross-encoder reranking (top-30 → top-5) and `±1` chunk / full-page expansion.
4. **Phase 4 — Book Catalog:** Build `book_catalog.json` via PyMuPDF `get_toc()` + regex fallback + Gemini 1-line summaries + chapter embedding links.
5. **Phase 5 — Gemini `agent/` Package:** Implement `profile.py`, `catalog.py`, `tools.py`, `router.py`, and `loop.py` using the Gemini API (`google-genai` SDK) with structured output and bounded retries.
6. **Phase 6 — CLI & Benchmark Comparison:** Add `agent_cli.py` (with profile flags & trace logging) and run the Phase 1 eval set to verify improvements over baseline before finalizing.
