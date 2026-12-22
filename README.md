# NCERT Hybrid Agentic RAG

I built an evaluation-driven RAG system over **76 NCERT textbooks (Classes 6-12, 30,924 chunks)** that answers school questions with page-level `[Book Title, p. N]` citations, worked numerical derivations, cross-grade synthesis, and honest disclosure when a topic is missing from the books.

The main thing that sets this project apart from a standard RAG demo is how it was built: **19 milestones of measurement, ablation, and bug hunting** against a frozen 150-query test set (`evals/datasets/eval_test_v3.1.json`), keeping the vector and BM25 indices SHA-256 identical across every milestone so comparisons actually mean something.

### Two Modes in One CLI

I ship two modes instead of forcing one tradeoff on every query:

- **Standard / Fast Mode (`--mode reranked`):** Hybrid FAISS + BM25, TinyBERT cross-encoder rerank, verbatim 12-page expansion, and conversation history in **1 LLM call (~5.8s p50)** -> **93.0% correctness (119/128)**, **100% refusal accuracy**.
- **Deep / High-Accuracy Mode (`--mode agentic`):** Adds catalog-guided Speculative Book Union (`data/metadata.json`), LLM listwise page selection (re-sorted by cross-encoder score), and 2-pass Draft-and-Verify in **~5 LLM calls (~26.9s p50)** -> **97.7% correctness (125/128)**, **85.2% Page Hit@12 (+/-1)**, **96.1% non-vacuous citation accuracy**, and only **1/128 false disclosure**.

---

## How It Works

```mermaid
flowchart LR
    Q["Student Query + History + Profile"] --> R["Catalog Router<br/>(76-book metadata.json -> sub-queries + target_books)"]
    Q --> C["Query Cleanup<br/>(typos / Hinglish -> search terms)"]
    R --> U["Speculative Book Union (Additive, No Hard Filters)<br/>Global FAISS+BM25 + Targeted book_id Searches"]
    C --> U
    U --> RR["TinyBERT-L-2 Rerank + Verbatim Page Expansion<br/>(top-28 anchor-preserved slate)"]
    RR --> LS["LLM Page Selector + Cross-Encoder Re-Sort<br/>(optimal 12 pages across all sub-parts)"]
    LS --> P1["Pass 1: Strict Textbook Draft<br/>(PDF-math aware, no GK bailout)"]
    P1 --> P2["Pass 2: Verify & Refine<br/>(completeness, attribution, [Book, p. N] check)"]
    P2 --> NF{"Truly absent?"}
    NF -- "Yes" --> GK["Explicit Disclosure + Separate<br/>[General Knowledge] Call"]
    NF -- "No" --> A["Cited Answer"]
```

---

## Apples-to-Apples Results (Normal RAG vs. Agentic RAG)

Evaluated on [`evals/datasets/eval_test_v3.1.json`](evals/datasets/eval_test_v3.1.json) (150 audited held-out queries: 128 answerable across 9 categories + 22 out-of-corpus refusals, zero overlap with dev/tune sets). Pinned judge: `gemini-3.1-flash-lite` (150/150 verdicts per arm, 0 unavailable, 0 LM Studio fallbacks, 0 truncations).

To avoid prompt confounding, **Arm 2 (Standard / Strong Normal RAG) uses the exact same system prompt, `[Book Title, p. N]` page labels, `temperature=0.0`, history injection, TinyBERT reranker, and 12-page expansion as the agentic pipeline.**

| Metric | 1. Naive RAG (RRF chunks) | 2. Standard / Strong Normal RAG (Prompt-Parity) | **3. Deep / Upgraded Agentic RAG (M19)** |
|---|---:|---:|---:|
| **Correctness (128 answerable)** | 83.6% (76.2-89.0%) | 93.0% (87.2-96.3%) | **97.7% (93.3-99.2%)** |
| **Deterministic `keywords_ok` (judge-free)** | 76.6% | 87.5% | **89.1%** |
| **Book Hit@12 (judge-free)** | 99.2% | 98.4% | **99.2%** |
| **Page Hit@12 +/-1 (judge-free)** | 77.3% | 83.6% | **85.2%** |
| **Page Hit@12 +/-3 (judge-free)** | 82.0% | 84.4% | **85.9%** |
| **Page Hit@12 exact (judge-free)** | 70.3% | 75.0% | **75.8%** |
| **Faithfulness (claim-level)** | 99.4% | 99.9% | **100.0%** |
| **Non-vacuous `citation_ok` (>=1 valid cite)** | 0.0% (0/0) | 92.2% (644/659) | **96.1% (778/794)** |
| **Refusal accuracy (22 out-of-corpus)** | **100.0%** | **100.0%** | 90.9% (20/22) |
| **False disclosures (of 128)** | 4 | 3 | **1** |
| **Truncations / LM Studio fallbacks** | 0 / 0 | 0 / 0 | **0 / 0** |
| **Latency p50 / p95 (s)** | 2.19 / 5.01 | 5.82 / 11.06 | 26.91 / 65.23 |
| **LLM calls / query** | 1.00 | 1.00 | 5.03 |

**Exact two-sided McNemar tests (128 answerable queries, 0 dropped pairs):**

| Comparison | A only | B only | Both | Exact p |
|---|---:|---:|---:|---:|
| Standard Normal RAG vs Naive RAG | 14 | 2 | 105 | `0.0042` |
| Deep Agentic RAG vs Naive RAG | 18 | 0 | 107 | `< 0.0001` |
| **Deep Agentic vs Standard Normal RAG** | **6** | **0** | 119 | **`0.0312`** |

Per-category highlights in Deep Agentic mode: `arithmetic` **5/5**, `casual_robust` **5/5**, `cross_grade` **8/8** (vs 6/8 Standard), `cross_subject` **8/8** (vs 7/8 Standard), `enumeration` **12/12**, `exception` **8/8**, `multi_turn` **15/15**, `single_book` **48/50** (vs 46/50 Standard), `formula` **16/17**.

Full tables and breakdown: [`docs/eval_comparison_m19.md`](docs/eval_comparison_m19.md).

---

## Engineering FAQ (Questions a Reviewer or Hiring Manager Might Ask)

### 1. Why did you build an agentic loop if Standard Normal RAG already hits 93.0% in 1 call?
Honestly, finding out that Standard Normal RAG hits **93.0%** was one of the best discoveries of this project. In Milestone 18, my agentic pipeline beat normal RAG `93.8%` vs `84.4%`, and I initially thought the router did most of the work. When I ran a strict prompt-parity control (giving single-call RAG the exact same `_ANSWER_SYSTEM`, `[Book, p. N]` page labels, and `T=0.0`), normal RAG jumped from `84.4%` to `93.0%` overnight.

Once that confound was removed, I had to make the agentic architecture actually earn its keep:
- **Where Standard Mode is better:** Straightforward textbook lookups where you want a ~5s response and 1 LLM call (`93.0%` is already strong for interactive chat).
- **Where Deep Agentic Mode genuinely wins:** Cross-grade synthesis (`8/8` vs `6/8`), cross-subject questions (`8/8` vs `7/8`), worked numerical derivations (`5/5` vs `4/5`), and eliminating false refusals (`1/128` vs `3/128`). All 6 of Agentic's McNemar wins over Standard RAG (`v3-011`, `v3-017`, `v3-093`, `v3-097`, `v3-099`, `v3-122`) were concrete fixes: 3 were blatant false refusals by Standard RAG and 3 were missing NCERT definitions that Pass 2 caught.

That is why `agent_cli.py` exposes both modes cleanly (`--mode reranked` vs `--mode agentic`).

### 2. Why hybrid FAISS + BM25 + TinyBERT instead of just vector search or a hosted vector DB?
- **Why BM25 + dense together:** NCERT questions constantly reference exact terms, constants, law names, and section phrasing ("Nernst equation", "Section 4.3", "Calvin cycle", "Article 356"). Pure dense search misses rare proper nouns and symbolic tokens; pure BM25 misses paraphrases and Hinglish/casual phrasing. Fusing both via RRF (`k=60`) gives much stronger recall than either alone.
- **Why local `IndexFlatIP` instead of Pinecone/Qdrant:** At 30,924 chunks (768-d float32), exact inner-product search in FAISS takes a few milliseconds in RAM with zero external infrastructure, zero Docker setup, and zero approximation error. Moving to Qdrant/pgvector only makes sense once the corpus grows by 10-100x.
- **Why TinyBERT-L-2 reranking:** Cross-encoding the top RRF hits on CPU is fast (~100ms) and immediately boosted Page Hit@12 w1 from `77.3%` to `83.6%`.

### 3. Why expand retrieved chunks to full verbatim textbook pages?
Fixed-size text chunks slice right through worked physics derivations, multi-row chemistry tables, and biological definitions. Storing verbatim page text in `data/pages/{book_id}.jsonl` and expanding the top-12 reranked hits to full pages preserves the entire derivation and page number context. That single change drove most of the jump from Naive RAG (`83.6%`) to Standard Normal RAG (`93.0%`).

### 4. Why Speculative Book Union instead of hard router metadata filters?
Earlier in Milestone 17, I ran a dev ablation turning the router's hard class/subject filters off, and Page Hit@12 actually went *up* (`97.6%` vs `95.1%`). Hard filters break whenever a student's question spans two books (for example, Class 10 Science + Class 12 Physics, or Computer Science + Informatics Practices) or when the router guesses the wrong subject.

In Milestone 19, I replaced hard filtering with **additive Speculative Book Union**: the router sees a compact ~900-token catalog of all 76 books from `data/metadata.json` and proposes up to 4 `target_books`. We run unfiltered global hybrid search *plus* targeted `book_id` searches inside those speculated books, deduplicate by `(book_id, pdf_idx)`, re-score the union on one scale with TinyBERT, and let Gemini pick the best 12 pages covering every sub-part (then re-sort those 12 pages by TinyBERT score so the strongest evidence sits at rank 1). That lifted Book Hit@12 to `99.2%` and Page Hit@12 (+/-1) from `82.0%` (M18) to `85.2%` (M19).

### 5. Why do 2-pass Draft-and-Verify instead of just prompting better in 1 pass?
I noticed a recurring failure mode I call the **over-disclosure paradox**: when you tell a single-pass LLM *"strictly use the excerpts, and if it's not covered, add a `[General Knowledge]` section"*, you give it a low-friction escape hatch. Whenever `pypdf` mangles a fraction (`1/v + 1/u = 1/f`) or a Greek symbol, the model finds it easier to bail out into `[General Knowledge]` than to work through the messy text. Even adding a retry guard in M17 failed to fix stubborn cases like `v2-16` and `v3-062`.

Splitting generation into two passes fixed it:
- **Pass 1** has *no* general-knowledge escape hatch and explicitly decodes broken PDF math.
- **Pass 2** verifies completeness, citations, and attribution against all 12 pages.
- A separate `[General Knowledge]` call only fires if both passes agree the topic is genuinely absent.

False disclosures dropped from `4` (Naive) and `3` (Standard) down to `1/128`.

### 6. How do I know your benchmark numbers aren't inflated or gamed?
Being skeptical of LLM-as-a-judge benchmarks is completely healthy. Here is both what makes these numbers solid and the honest caveats I still want to flag:

- **Judge sanity checks:** I ran 5 live fabricated negative controls (plausible fake claims injected into answers) and the judge caught **5/5 (`faithfulness=0.0`)**. I also ran a 50-query cross-model check between `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` (**49/50 = 98% agreement**).
- **Bugs I caught in my own harness:**
  - *History bug (M15):* Normal RAG wasn't receiving `entry["history"]` on multi-turn queries, which had falsely inflated an earlier agentic win. Fixed.
  - *Vacuous `citation_ok` bug (M19):* `all([]) == True` had scored `0/0` citations as `100%` passing on Naive RAG. Fixed so `>=1` valid citation is strictly required (`0.0%` on Naive, `92.2%` on Standard, `96.1%` on Agentic).
  - *Prompt confound (M19):* Added `--prompt-parity` so Standard RAG gets the exact same prompt, page labels, and `T=0.0`.
- **Two honest caveats you should know:**
  1. *RPD quota failover on the final Agentic run:* During the final 150-query M19 Agentic run, my 4-key daily RPD quota on `gemini-3.5-flash-lite` ran out from earlier runs the same day, so the pool automatically failed over to `gemini-3.1-flash-lite` on 113/150 queries (while Standard Normal ran 148/150 on `3.5-flash-lite`). Because `3.1-flash-lite` is also the pinned judge, judge-scored correctness on those queries has potential same-model preference. Every **judge-free deterministic metric** (`Hit@12`, `Page Hit@12 w1/w3/exact`, `keywords_ok`, `citation_ok`, and `false_disclosures`: `1` vs `3`) still independently confirms the Agentic win, and I plan to run a clean single-model pinned rerun once daily RPD resets.
  2. *No non-Google judge or human Cohen's kappa yet:* Both generator and judge are in the Gemini Flash-Lite family, and I haven't run a non-Google judge (e.g., Claude/GPT/Qwen) or completed a graded human Cohen's kappa check yet. That is the main remaining credibility gap before treating `97.7%` as paper-grade.

### 7. What were the gnarliest real-world bugs you hit and fixed?
1. **Silent HTTP 200 mid-stream `503` drops (M14):** Gemini SSE streams occasionally return HTTP 200, stream half a sentence, send an in-band JSON `{"error": {"code": 503}}` chunk, and close without `finishReason`. Previously those half-answers were returned as complete (one live run returned literally `"Based"`). Now in-band stream errors and missing `finishReason` raise `StreamInterrupted` and trigger automatic buffered regeneration (up to 2 attempts, doubling `max_output_tokens` on `MAX_TOKENS`), giving **0% truncation** across all M18 and M19 runs.
2. **Per-query index reload bug (M15):** `rag_pipeline.load_index_if_exists()` loaded FAISS on a submodule without syncing `faiss_store._index`, causing the eval harness to reload 95 MB of FAISS + BM25 from disk on every single query. Fixing that 2-line reference gave an instant ~10x speedup.
3. **Multi-turn pronoun leak in union reranking (M19):** On follow-ups like *"And what makes it stop?"* (about RNA polymerase transcription), the union reranker originally scored candidate pages against the raw unresolved follow-up string instead of the router's resolved `standalone_queries`, pulling Class 8 Friction pages to rank 1! Switching union search/rerank and the page selector to use resolved queries + history took `multi_turn` from `12/15` back to `15/15`.
4. **Partial-answer regex collision (M19):** When Pass 2 produced a grounded cross-grade answer that politely noted one bridge wasn't explicitly written in the text, the disclosure regex matched that single sentence and wiped out the whole cited answer into a full refusal. Guarding disclosure detection so cited answers are never overwritten cut false disclosures from `7` down to `1`.
5. **Catalog-induced chitchat bypass (M19):** Once the router saw the 76-book catalog, it noticed "Class 8 Sanskrit" and "Hindi Sparsh" weren't in the catalog, set `needs_retrieval=False`, and routed them to the chitchat prompt instead of the out-of-corpus refusal flow. Fixed with explicit router rules + a conversational guard.

### 8. Why didn't you rebuild the index with Docling/Marker or Nomic task prefixes?
Pure ROI and experimental discipline. `pypdf` definitely mangles some STEM fractions and Greek symbols, and `nomic-embed-text-v1.5` expects `search_document:` / `search_query:` prefixes. However, once Standard Normal hit `93.0%` and Agentic hit `97.7%` (with only 3 remaining answerable misses, 2 of which are rubric/corpus edges like `v3-008` and `v3-033`), rebuilding 76 PDFs and re-embedding 30,924 chunks wasn't the highest-leverage move yet. Keeping `index.faiss` SHA-256 frozen from M0 through M19 let me isolate every retrieval and generation improvement cleanly.

### 9. How would you take this to production / 10x scale?
- **Adaptive routing between the two modes:** Send clean, single-topic queries straight to **Standard Mode** (1 call, ~5s) and only escalate follow-ups, multi-part comparisons, cross-grade/cross-subject queries, or low-confidence hits to **Deep Agentic Mode**.
- **Retrieval & parsing upgrades (Stage 2):** Re-parse STEM PDFs with Docling or Marker to preserve LaTeX formulas/tables, and rebuild the dense index with proper Nomic `search_document:` / `search_query:` prefixes. At 300k+ chunks, swap `IndexFlatIP` for HNSW/IVF-PQ in Qdrant or `pgvector`.
- **Serving & cost control:** Wrap in async FastAPI with SSE streaming, semantic caching (Redis) for repeated student questions, per-key rate limiting, and structured telemetry.
- **Eval hardening:** Pin generator model during eval (no failover to judge model), run a 50-item cross-provider judge check (Claude/GPT/open-weight Qwen), and maintain a fresh blind holdout set.

### 10. Can I actually clone and run this without your local Windows setup?
Yes. Earlier milestones depended on my local `d:/abc/` key harness and a running LM Studio server. In Milestone 19 I removed those hard dependencies:
- Put `GEMINI_API_KEY=...` (or comma-separated `GEMINI_API_KEYS`) in `.env` (see `.env.example`).
- Embeddings default to `EMBEDDING_PROVIDER=auto`: if LM Studio is running at `http://127.0.0.1:1234/v1`, it uses it; otherwise it automatically falls back to local HuggingFace `nomic-ai/nomic-embed-text-v1.5` via `sentence-transformers`.
- All **161 offline mocked unit tests** run in seconds with no API keys or PDFs required (plus 8 judge negative-control tests in `tests/test_judge_neg_controls.py`).

---

## Quickstart

### 1. Install and configure keys

```bash
git clone https://github.com/pes1ug23am221/NCERT_RAG.git
cd NCERT_RAG
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```

### 2. Build the index (first run)

Place NCERT PDFs under `data/books/` (not tracked in git) and run:

```bash
python rag_pipeline.py --rebuild
```

### 3. Run the CLI

```bash
# Standard / Fast mode (1 Gemini call, ~5.8s p50, 93.0% accuracy)
python agent_cli.py --mode reranked "Give the three sectors of the economy."

# Deep / High-Accuracy mode (Speculative Book Union + LLM Page Selector + 2-Pass Verify, 97.7%)
python agent_cli.py "What is Ohm's law?"
python agent_cli.py                                 # interactive chat w/ SessionMemory
python agent_cli.py -q "Snell's law?" --grade 12 --subject Physics --trace

# Library call (backward-compatible 4-key dict by default)
python rag_pipeline.py "What is Newton's second law?"
```

Interactive commands: `/help`, `/profile`, `/new`, `/trace`, `/quit`.

### 4. Run tests and benchmarks

```bash
# Offline mocked unit tests (161 tests across 12 modules; 169 total with judge negative controls)
python -m unittest discover -s tests -p "test_*.py"

# Parallel apples-to-apples M19 benchmark (Standard Normal vs Deep Agentic)
python scripts/run_eval_m19.py --workers 4
python scripts/make_eval_comparison_m19.py

# Single-arm evaluation harness
python eval.py --eval eval_test_v3.1.json --out out_norm.json --mode rag --prompt-parity --workers 4
python eval.py --eval eval_test_v3.1.json --out out_ag.json --mode agent --workers 4

# Milestone 19 verification gate (SHA-256 index integrity + 161 offline tests + artifacts)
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
├── docs/                       # Benchmark reports, changelogs, and project history
│   ├── eval_comparison_m19.md  #   M19 apples-to-apples 3-rung benchmark report
│   ├── eval_comparison_v3_1.md #   M18 4-way benchmark report
│   ├── EVAL_V3_1_CHANGELOG.md  #   Corpus-backed gold corrections (v3 -> v3.1)
│   └── PROJECT_STATUS_REPORT.md#   Full M0-M19 engineering log
├── evals/                      # Datasets, active benchmark results, and historical archive
│   ├── datasets/               #   eval_test_v3.1.json, frozen eval_test_v3.json, dev/tune sets
│   ├── results/                #   M18 & M19 JSON outputs
│   └── archive/                #   Historical M1-M17 eval artifacts
├── scripts/                    # Milestone runners, gold audit, comparison builders, verify_m*.py
├── tests/                      # 161 offline mocked unit tests + 8 judge negative controls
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

## Configuration & Index Integrity

All settings live in [`config.py`](config.py) and can be overridden via `.env` / environment variables (`AGENT_ACCURACY_FIRST=True`, `ALLOW_LOCAL_LLM_FALLBACK=False`, `EMBEDDING_PROVIDER="auto"`, `TOP_K=12`, `ANSWER_CONTEXT_K=12`, `RERANK_ENABLED=True`, `HYBRID_ALPHA=0.5`).

Raw NCERT PDFs (`data/books/`), extracted pages (`data/pages/`), embeddings (`data/embeddings.npy`), and built indices (`faiss_store/index.faiss`, `faiss_store/chunk_store.json`, `bm25_search/bm25_index.json`) are `.gitignore`d. Index integrity has been SHA-256 verified unchanged against M0 on every milestone from M0 through M19:

- `faiss_store/index.faiss`: `bc2574724cae...`
- `bm25_search/bm25_index.json`: `0d50c74c6792...`
- `data/embeddings.npy`: `b855082c1fac...`
- `evals/datasets/eval_test_v3.json`: `21619b86fd0f...` (frozen)
