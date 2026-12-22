# NCERT Hybrid Agentic RAG

An **evaluation-driven, accuracy-first hybrid agentic RAG system** over **76 NCERT textbooks (Classes 6–12, ~30,924 chunks)** with page-level `[Book Title, p. N]` citations, Speculative Book Union retrieval, LLM listwise page selection, 2-pass Draft-and-Verify synthesis, grounded numerical derivations, and honest out-of-corpus disclosure.

> **Apples-to-apples benchmark (`evals/datasets/eval_test_v3.1.json`, 150 audited held-out queries, 0 fallbacks, 0 truncations, non-vacuous `citation_ok`):**
> **Naive RAG:** `83.6%` → **Strong Normal RAG (prompt-parity):** `93.0%` → **Upgraded Agentic RAG (M19):** **`97.7%` correctness (125/128)** · **`100.0%` faithfulness** · **`99.2%` Book Hit@12** · **`85.2%` Page Hit@12 (±1)** · **`96.1%` non-vacuous citation accuracy (778/794)** · **6–0 (`p = 0.0312`)** exact McNemar over Strong Normal RAG and **18–0 (`p < 0.0001`)** over Naive RAG. *(See transparent quota-failover note below.)*

---

## Architecture

```mermaid
flowchart LR
    Q["Student Query + History + Profile"] --> R["Gemini Catalog Router<br/>(76-book metadata.json -> sub-queries + target_books)"]
    Q --> C["LLM Query Cleanup<br/>(typos / Hinglish -> search terms)"]
    R --> U["Speculative Book Union (Additive, No Hard Filters)<br/>Global FAISS+BM25 + Targeted book_id Searches"]
    C --> U
    U --> RR["TinyBERT-L-2 Cross-Encoder Rescore<br/>+ Verbatim Page Expansion (top-28 slate)"]
    RR --> LS["LLM Listwise Page Selector<br/>(selects optimal 12 pages across all sub-parts)"]
    LS --> P1["Pass 1: Strict Textbook Draft<br/>(PDF-math aware, zero GK bailout)"]
    P1 --> P2["Pass 2: Verify & Refine<br/>(completeness, attribution, [Book, p. N] check)"]
    P2 --> NF{"Truly absent?"}
    NF -- "Yes" --> GK["Explicit Disclosure + Separate<br/>[General Knowledge] Call"]
    NF -- "No" --> A["Verified Cited Answer"]
```

- **Catalog-Guided Speculative Book Union (`agent/catalog.py`, `agent/router.py`):** Instead of brittle hard subject/class filters that drop relevant chapters, the router inspects a compact 76-book index built from `data/metadata.json` and speculates up to 4 `target_books`. Retrieval runs **additively**: unfiltered global hybrid search (`IndexFlatIP` FAISS cosine + `BM25Okapi` via RRF) **union** targeted `book_id` searches inside each speculated book, preserving multi-turn resolved intent.
- **Cross-Encoder + LLM Listwise Page Selection (`reranker/`, `agent/pipeline.py`):** Candidates are expanded to full verbatim textbook pages (`data/pages/*.jsonl`) to keep derivations and tables intact, re-scored on a single scale by `cross-encoder/ms-marco-TinyBERT-L-2-v2`, and filtered from a top-28 anchor-preserved slate down to the optimal 12 pages via structured-JSON listwise selection.
- **2-Pass Draft-and-Verify Generation (`agent/pipeline.py`):** Pass 1 synthesizes strictly from the 12 excerpts (explicitly handling broken `pypdf` fractions/Greek symbols and deriving equivalent forms) with **no General Knowledge escape hatch**. Pass 2 audits completeness, attribution, and `[Book, p. N]` citations against all excerpts. Only when both passes confirm absence does a separate fallback call emit the NCERT non-coverage disclosure + labeled `[General Knowledge]` answer.
- **Two Modes in One CLI:**
  - `--mode agentic` — full accuracy-first M19 loop (`97.7%` correctness, `85.2%` Page Hit@12 ±1, `5.0` LLM calls/query).
  - `--mode reranked` — strong single-call Normal RAG (`93.0%` correctness, `83.6%` Page Hit@12 ±1, `1.0` LLM call/query, `~5.8s` p50).
- **Clone-and-Run Portability (`agent/env_keys.py`, `.env.example`):** Reads standard `GEMINI_API_KEY` / `GEMINI_API_KEYS` from `.env` (or an optional external multi-key harness), rotates keys with thread-safe locking (`--workers N`), and falls back automatically from LM Studio to local HuggingFace `SentenceTransformer` embeddings when `EMBEDDING_PROVIDER=auto`.

---

## Apples-to-Apples Benchmark: Normal RAG vs. Agentic RAG (Milestone 19)

Evaluated on [`evals/datasets/eval_test_v3.1.json`](evals/datasets/eval_test_v3.1.json) — **150 audited held-out queries** (128 answerable across 9 categories + 22 out-of-corpus refusals, zero overlap with tune/dev sets). Pinned judge: `gemini-3.1-flash-lite` (**150/150 verdicts per arm**, 0 unavailable, 0 dropped pairs, **0 LM Studio fallbacks**, **0 truncations**).

Crucially, **Arm 2 (`Strong Normal RAG`) uses the exact same `_ANSWER_SYSTEM`, `[Book Title, p. N]` labels, `temperature=0.0`, history injection, TinyBERT reranker, and verbatim 12-page expansion as the agentic pipeline** — isolating the true value of the agentic retrieval + verification architecture without prompt-confounding. *(Prompt parity alone lifted Normal RAG from `84.4%` in M18 to `93.0%`, validating our confound audit!)*

| Metric | 1. Naive RAG (RRF chunks) | 2. Strong Normal RAG (Prompt-Parity) | **3. Upgraded Agentic RAG (M19)** |
|---|---:|---:|---:|
| **Correctness (128 answerable)** | 83.6% (76.2–89.0%) | 93.0% (87.2–96.3%) | **97.7% (93.3–99.2%)** |
| **Deterministic `keywords_ok` (judge-free)** | 76.6% | 87.5% | **89.1%** |
| **Hit@12 book (judge-free)** | 99.2% | 98.4% | **99.2%** |
| **Page Hit@12 (±1 page, judge-free)** | 77.3% | 83.6% | **85.2%** |
| **Page Hit@12 (±3 pages, judge-free)** | 82.0% | 84.4% | **85.9%** |
| **Page Hit@12 (exact page, judge-free)** | 70.3% | 75.0% | **75.8%** |
| **Faithfulness (claim-level)** | 99.4% | 99.9% | **100.0%** |
| **Non-vacuous `citation_ok` (≥1 valid cite)** | 0.0% (0/0) | 92.2% (644/659) | **96.1% (778/794)** |
| **Refusal / disclosure accuracy (22)** | **100.0%** | **100.0%** | 90.9% (20/22) |
| **False disclosures (of 128)** | 4 | 3 | **1** |
| **Truncation rate / LM Studio fallbacks** | 0.0% / 0 | 0.0% / 0 | **0.0% / 0** |
| **Latency p50 / p95 (s)** | 2.19 / 5.01 | 5.82 / 11.06 | 26.91 / 65.23 |
| **LLM calls / query** | 1.00 | 1.00 | 5.03 |

**Exact two-sided McNemar tests (128 answerable queries, 0 dropped pairs):**

| Comparison | A only | B only | Both | Exact p |
|---|---:|---:|---:|---:|
| Strong Normal RAG vs Naive RAG | 14 | 2 | 105 | **`0.0042`** |
| Upgraded Agentic vs Naive RAG | 18 | 0 | 107 | **`< 0.0001`** |
| **Upgraded Agentic vs Strong Normal RAG** | **6** | **0** | 119 | **`0.0312`** |

**Per-category perfection in Upgraded Agentic RAG:** `arithmetic` **5/5**, `casual_robust` **5/5**, `cross_grade` **8/8** (vs 6/8 Normal), `cross_subject` **8/8** (vs 7/8 Normal), `enumeration` **12/12**, `exception` **8/8**, `multi_turn` **15/15**, `single_book` **48/50** (vs 46/50 Normal), `formula` **16/17**.

> **Methodological & quota transparency:** During the final M19 Agentic run, our 4-key daily RPD cap on `gemini-3.5-flash-lite` was exhausted from earlier runs the same day, so the failover pool automatically routed 113/150 agentic queries to `gemini-3.1-flash-lite` (vs 148/150 on `3.5-flash-lite` for Strong Normal RAG). Because `gemini-3.1-flash-lite` is also the pinned judge model, judge-scored correctness on those queries carries potential same-model preference. However, **every judge-free deterministic metric** (`Hit@12`, `Page Hit@12 w1/w3/exact`, `keywords_ok`, non-vacuous `citation_ok`, and `false_disclosures`: `1` vs `3`) independently confirms the Agentic win, and all 6 discordant wins (`v3-011`, `v3-017`, `v3-093`, `v3-097`, `v3-099`, `v3-122`) plus 24 random spot-checks are exported to the blind human audit worksheet [`evals/results/m19_human_audit.md`](evals/results/m19_human_audit.md). Full report: [`docs/eval_comparison_m19.md`](docs/eval_comparison_m19.md).

---

## Key Engineering Highlights (Real Bugs Caught & Fixed)

1. **Eliminating the M18 prompt/temperature confound (M19):** An external audit flagged that M18's `agentic (93.8%)` vs `reranked (84.4%)` comparison used different system prompts (`_ANSWER_SYSTEM` @ `T=0.0` vs `PROMPT_TEMPLATE` @ `T=0.2`). Adding `--prompt-parity` lifted Strong Normal RAG to `93.0%` — proving why apples-to-apples controls matter before claiming agentic gains.
2. **Real bugs caught during M19 diagnostics:**
   - *Multi-turn pronoun leak in union reranking:* Scoring the pooled union against an unresolved follow-up (`"And what makes it stop?"`) ranked Class 8 Friction above Class 12 RNA Polymerase termination. Switching union search/reranking to resolved `standalone_queries` + conversation history restored `15/15` on `multi_turn` and boosted Page Hit@12 (±1) to `85.2%–86.7%`.
   - *Catalog-induced chitchat bypass:* Seeing the 76-book catalog, the router set `needs_retrieval=False` for out-of-corpus books (Sanskrit / Hindi Sparsh), bypassing disclosure. Fixed with both prompt rules and a pipeline conversational guard.
   - *Partial-answer regex collision & vacuous `citation_ok`:* Fixed both `eval.py` (where `all([]) == True` gave `citation_ok=True` on uncited answers) and `_generate_two_pass()` (where a partial-coverage note inside a cited cross-grade answer previously triggered full refusal).
   - *Thread safety for parallel evaluation:* Added `threading.Lock` guards around CPU `CrossEncoder.predict()`, lazy `page_store.load_book()`, and shared Gemini key-pool rotation to enable clean `--workers 4` evaluation (~3–4× faster).
3. **Silent in-band SSE `503` truncation (M14):** Gemini streams occasionally return HTTP 200, emit partial tokens, send an in-band `{"error": {"code": 503}}` chunk, and close without `finishReason`. In-band errors and missing `finishReason` now trigger `StreamInterrupted` + automatic buffered regeneration (`0%` truncation across all M18 & M19 runs).
4. **Per-query index reload bug (M15) & corpus-verified gold audit (M16):** Synced `faiss_store._index` in `rag_pipeline.load_index_if_exists()` (~10× speedup), verified judge negative controls (**5/5 fabricated claims caught**, **98.0%** cross-model agreement), and audited all 150 gold items against `data/pages/*.jsonl` ([`docs/EVAL_V3_1_CHANGELOG.md`](docs/EVAL_V3_1_CHANGELOG.md)).
5. **Milestone-gated reproducibility:** Every milestone (M0–M19) has its own verification gate (`scripts/verify_m<N>.py`), `GATE_REPORT.md` raw output, and SHA-256 index integrity verified unchanged against M0.

---

## Quickstart (Clone & Run)

### 1. Install dependencies & configure API keys

```bash
git clone https://github.com/pes1ug23am221/NCERT_RAG.git
cd NCERT_RAG
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here (or comma-separated GEMINI_API_KEYS)
```

*(Embeddings default to `EMBEDDING_PROVIDER=auto`: uses LM Studio at `http://127.0.0.1:1234/v1` if running, and automatically falls back to local HuggingFace `nomic-ai/nomic-embed-text-v1.5` via `sentence-transformers` otherwise.)*

### 2. Build the index (first run)

Place NCERT PDFs under `data/books/` (not tracked in git) and run:

```bash
python rag_pipeline.py --rebuild
```

### 3. Run the CLI

```bash
# Accuracy-first Agentic mode (Speculative Book Union + LLM Page Selector + 2-Pass Verify)
python agent_cli.py "What is Ohm's law?"
python agent_cli.py                                 # interactive chat w/ SessionMemory
python agent_cli.py -q "Snell's law?" --grade 12 --subject Physics --trace

# Fast Strong Normal RAG mode (1 Gemini call, ~5.8s p50, history-aware)
python agent_cli.py --mode reranked "Give the three sectors of the economy."

# Library call (backward-compatible 4-key dict by default)
python rag_pipeline.py "What is Newton's second law?"
```

Interactive commands: `/help`, `/profile`, `/new`, `/trace`, `/quit`.

### 4. Run tests & reproducible benchmarks

```bash
# Offline mocked unit tests (167 tests, no API keys or indices required)
python -m unittest discover -s tests -p "test_*.py"

# Parallel apples-to-apples M19 benchmark (Strong Normal vs Upgraded Agentic)
python scripts/run_eval_m19.py --workers 4
python scripts/make_eval_comparison_m19.py

# Single-arm evaluation harness
python eval.py --eval eval_test_v3.1.json --out out.json --mode agent --workers 4
python eval.py --eval eval_test_v3.1.json --out out_norm.json --mode rag --prompt-parity --workers 4

# Milestone 19 verification gate (SHA-256 index integrity + 167 tests + artifacts)
python scripts/verify_m19.py
```

---

## Project Structure

```text
.
├── agent/                      # Agentic pipeline, catalog router & portable Gemini client
│   ├── catalog.py              #   76-book catalog loader & hallucination filter (data/metadata.json)
│   ├── env_keys.py             #   Portable .env loader, StandaloneHarness fallback & POOL_LOCK
│   ├── llm_client.py           #   Multi-key Gemini pool, SSE stream recovery, no silent fallback
│   ├── pipeline.py             #   Speculative Book Union -> LLM Page Selector -> 2-Pass Verify
│   ├── profile.py              #   Per-student grade/subject/stream profile
│   └── router.py               #   Structured-JSON catalog router + query cleanup + SessionMemory
├── bm25_search/                # BM25Okapi keyword index
├── chunking/                   # Sentence-aware sliding-window chunker
├── embeddings/                 # Parallel embedder (LM Studio + HuggingFace auto fallback)
├── faiss_store/                # FAISS IndexFlatIP + metadata store
├── generation/                 # Prompt templates + legacy local chat wrapper
├── pdf_processing/             # Cached PDF text extraction (ProcessPoolExecutor)
├── reranker/                   # Thread-safe TinyBERT-L-2 reranker + verbatim page store
├── docs/                       # Benchmark reports, changelogs, and project status
│   ├── eval_comparison_m19.md  #   M19 apples-to-apples 3-rung benchmark report
│   ├── eval_comparison_v3_1.md #   M18 4-way benchmark report
│   ├── EVAL_V3_1_CHANGELOG.md  #   Corpus-backed gold corrections (v3 -> v3.1)
│   └── PROJECT_STATUS_REPORT.md#   Full M0–M19 engineering chronicle
├── evals/                      # Datasets, active benchmark results, and historical archive
│   ├── datasets/               #   eval_test_v3.1.json, frozen eval_test_v3.json, dev/tune sets
│   ├── results/                #   M18 & M19 JSON outputs + m19_human_audit.md (30-item blind audit)
│   └── archive/                #   Historical M1–M17 eval artifacts
├── scripts/                    # Milestone runners, gold audit, comparison builders, verify_m*.py
├── tests/                      # 167 mocked unit tests + live judge negative controls
├── agent_cli.py                # Interactive & single-query CLI (--mode agentic | reranked)
├── config.py                   # Tunable settings & env overrides
├── eval.py                     # Parallel evaluation harness (prompt-parity, pinned judge, McNemar)
├── gemini_client.py            # Non-streaming Gemini pool wrapper w/ pin_model + storm retry
├── metadata_filters.py         # Book/grade/subject filter predicates
├── rag_pipeline.py             # Orchestrator & backward-compatible rag_query()
├── .env.example                # Portable environment configuration template
└── GATE_REPORT.md              # Raw Milestone 19 verification gate output
```

---

## Configuration

All settings live in [`config.py`](config.py) (overridable via `.env` / environment variables):

| Setting | Default | Description |
|---|---|---|
| `AGENT_ACCURACY_FIRST` | `True` | Enables M19 Speculative Book Union + LLM Page Selector + 2-Pass Verify |
| `ALLOW_LOCAL_LLM_FALLBACK` | `False` | Gemini-only mode; raises instead of silently falling back to local chat |
| `EMBEDDING_PROVIDER` | `"auto"` | `"auto"` (LM Studio -> local HF fallback), `"local"`, or `"huggingface"` |
| `TOP_K` / `ANSWER_CONTEXT_K` | `12` | Verbatim pages retrieved and passed to generation |
| `AGENT_RETRIEVAL_K` | `12` | Per-channel retrieval depth in `AgentPipeline` |
| `RERANK_ENABLED` | `True` | Thread-safe TinyBERT-L-2 cross-encoder rerank + verbatim page expansion |
| `HYBRID_ALPHA` | `0.5` | Dense vs BM25 RRF fusion weight |

---

## Data & Reproducibility

Raw NCERT PDFs (`data/books/`), extracted pages (`data/pages/`), embeddings (`data/embeddings.npy`), and built indices (`faiss_store/index.faiss`, `faiss_store/chunk_store.json`, `bm25_search/bm25_index.json`) are `.gitignore`d.

Index integrity has been SHA-256 verified unchanged against the M0 baseline on **every milestone from M0 through M19**:
- `faiss_store/index.faiss`: `bc2574724cae...`
- `bm25_search/bm25_index.json`: `0d50c74c6792...`
- `data/embeddings.npy`: `b855082c1fac...`
- `evals/datasets/eval_test_v3.json`: `21619b86fd0f...` (frozen)
