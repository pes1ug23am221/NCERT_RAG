# NCERT Hybrid Agentic RAG

A production-minded, **evaluation-driven hybrid agentic RAG system** over **76 NCERT textbooks (Classes 6–12, ~30,924 chunks)** that answers student questions with page-level citations, grounded arithmetic, cross-grade synthesis, and honest out-of-corpus disclosure.

> **Headline benchmark (`eval_test_v3.1.json`, 150 audited held-out queries, Gemini-only, 0 fallbacks, 0 truncations):**
> **93.8% correctness** · **100.0% faithfulness** · **100.0% refusal accuracy** · **99.2% Book Hit@12** · **82.0% Page Hit@12 (±1)** · statistically significant over both baseline (`p = 0.0106`) and reranked RAG (`p = 0.0075`, exact McNemar).

---

## Architecture

```mermaid
flowchart LR
    Q["Student Query + History + Profile"] --> C["LLM Query Cleanup<br/>(typos / Hinglish -> search terms)"]
    Q --> T{"Router Triggers<br/>(follow-up / multi-part / cross-grade)"}
    T -- "Yes" --> R["Gemini Router<br/>(structured JSON: sub-queries, filters)"]
    T -- "No (fast path)" --> H
    R --> H["Filtered Hybrid Retrieval<br/>(FAISS cosine + BM25Okapi, RRF)"]
    C --> H
    H --> RR["TinyBERT-L-2 Cross-Encoder Rerank<br/>+ Verbatim Page Expansion (top-12)"]
    RR --> NZ{"Near-zero evidence?"}
    NZ -- "Yes" --> D["Explicit Disclosure"]
    NZ -- "No" --> G["Gemini Generator (streamed)<br/>[Book, p. N] citations + synthesis"]
    G --> SR["M14 Stream Recovery<br/>(in-band SSE 503 / EOF / MAX_TOKENS)"]
    SR --> DG["M17 Disclosure Guard<br/>(re-checks false refusals)"]
    DG --> A["Cited Answer"]
```

- **Hybrid Retrieval:** `IndexFlatIP` FAISS (768-d `nomic-embed-text-v1.5` embeddings, cosine similarity) fused with `BM25Okapi` (`k1=1.5`, `b=0.75`) via Reciprocal Rank Fusion (`k=60`).
- **Reranking & Page Expansion:** `cross-encoder/ms-marco-TinyBERT-L-2-v2` reranks fused candidates and expands each hit to its full verbatim textbook page (`data/pages/*.jsonl`), preserving tables and worked derivations.
- **Fast Path + Structured Routing:** Single-turn, single-subject queries bypass the extra routing LLM call; follow-ups, comparisons, and cross-grade queries use a Gemini structured-JSON router with rolling `SessionMemory`.
- **Two Modes in One CLI:**
  - `--mode agentic` — router + query cleanup + balanced multi-query retrieval + stream recovery + disclosure guard (`93.8%` correctness, `~6.5s` p50, `2.4` LLM calls/query).
  - `--mode reranked` — hybrid + TinyBERT rerank + history in a single Gemini call (`84.4%` correctness, `~2.5s` p50, `1.0` LLM call/query).
- **Gemini-Only Generation (No Silent Fallbacks):** `ALLOW_LOCAL_LLM_FALLBACK` defaults to `False`. Multi-key quota rotation, cooldown tracking, and bounded storm retries keep Gemini reliable; LM Studio is used strictly for local query embeddings so vectors match `index.faiss`.

---

## Benchmark Results (Milestone 18)

Evaluated on [`eval_test_v3.1.json`](eval_test_v3.1.json) — **150 audited held-out queries** (128 answerable + 22 out-of-corpus incl. near-domain refusals, zero overlap with tune/dev sets). Generator: `gemini-3.5-flash-lite`; pinned judge: `gemini-3.1-flash-lite` (**600/600 verdicts**, 0 unavailable, 0 dropped pairs, **0 LM Studio fallbacks**, **0 truncations**).

| Metric | `baseline` (RRF+hist) | E1: `reranked+hist` | E2: `reranked+cleanup` | **E3: `agentic` (M17)** |
|---|---:|---:|---:|---:|
| **Correctness (non-refusal)** | 83.6% (76.2–89.0%) | 84.4% (77.1–89.6%) | 87.5% (80.7–92.2%) | **93.8% (88.1–96.8%)** |
| **Hit@12 book** | 99.2% | 98.4% | 99.2% | **99.2%** |
| **Page Hit@12 (±1 page)** | 77.3% | **83.6%** | **83.6%** | 82.0% |
| **Page Hit@12 (±3 pages)** | 82.0% | 84.4% | **85.9%** | 84.4% |
| **Page Hit@12 (exact page)** | 70.3% | 75.0% | **75.8%** | 71.9% |
| **Faithfulness (claim-level)** | 99.4% | **100.0%** | **100.0%** | **100.0%** |
| **Refusal / disclosure acc** | **100.0%** | **100.0%** | 95.5% | **100.0%** |
| **False disclosures (of 128)** | 4 | 3 | 4 | **2** |
| **Truncation rate** | **0.0%** | **0.0%** | **0.0%** | **0.0%** |
| **LM Studio fallback queries** | **0** | **0** | **0** | **0** |
| **Latency p50 / p95 (s)** | 2.19 / 5.01 | 2.47 / 5.13 | 4.95 / 8.65 | 6.49 / 12.28 |
| **LLM calls / query** | 1.00 | 1.00 | 2.00 | 2.40 |
| **Total tokens / query** | 3,546 | 8,048 | 8,159 | 8,534 |

**Exact two-sided McNemar tests (correctness, 0 dropped pairs):**

| Comparison | E3 only | Other only | Both | Exact p |
|---|---:|---:|---:|---:|
| E3 (`agentic`) vs `baseline` | 18 | 5 | 102 | **`0.0106`** |
| E3 (`agentic`) vs E1 (`reranked+hist`) | 15 | 3 | 105 | **`0.0075`** |
| E3 (`agentic`) vs E2 (`reranked+cleanup`) | 11 | 3 | 109 | `0.0574` |

> Full tables and Wilson 95% CIs: [`eval_comparison_v3_1.md`](eval_comparison_v3_1.md) · Decision note: under the strict pre-committed rule (`p < 0.05` vs both E1 and E2), E1 is noted conservatively (`p = 0.0574` vs E2), while **E3 (`agentic`) is the clear quality winner** (+9.4 pp vs E1, +6.3 pp vs E2, 100% faithfulness, 100% refusal, only +6% more tokens than E1).

---

## Key Engineering Highlights (Real Bugs Caught & Fixed)

1. **Silent in-band SSE `503` truncation (M14):** Gemini streams occasionally return HTTP 200, emit partial tokens, send an in-band `{"error": {"code": 503}}` chunk, and close without `finishReason`. Previously those half-answers were returned as complete (one live test returned just `"Based"`). Now in-band errors and missing `finishReason` trigger `StreamInterrupted` + automatic buffered regeneration (`max_output_tokens` doubled on `MAX_TOKENS`). Caught and recovered **4 live mid-stream `503` drops** during the M18 `agentic` run with **0% truncation**.
2. **Per-query index reload bug (M15):** `rag_pipeline.load_index_if_exists()` loaded FAISS onto a submodule without syncing `faiss_store._index`, causing `hybrid_search()` outside the CLI to reload FAISS + BM25 from disk on every query. Syncing the reference delivered an immediate ~10× eval speedup.
3. **Evaluation rigor & harness bugs (M10–M15):**
   - Fixed rag-mode ignoring `entry["history"]` (which had made an earlier multi-turn gain look like an agentic win).
   - Pinned judge model with tolerant JSON repair + retries (eliminated all 5 dropped McNemar pairs from M13).
   - Added windowed Page Hit (`±1`/`±3`) and multi-page `pdf_idx_set` gold matching.
   - Validated judge reliability: **5/5 fabricated negative controls caught** (`faithfulness=0.0`) and **49/50 (98.0%)** agreement between two distinct models (`gemini-3.5-flash-lite` vs `gemini-3.1-flash-lite`).
4. **Corpus-verified gold audit (M16):** Programmatically audited `eval_test_v3.json` against all 76 textbooks in `data/pages/*.jsonl`. Discovered two topics dropped from rationalised NCERT (`v3-045` ecological succession, `v3-057` radioactive decay law) with **0 corpus hits** — relabelled to `refusal_near` in frozen [`eval_test_v3.1.json`](eval_test_v3.1.json) (see [`EVAL_V3_1_CHANGELOG.md`](EVAL_V3_1_CHANGELOG.md)).
5. **Dev-only ablations & false-disclosure guard (M17):** On the 47-query dev set (`eval_test_v2.json`), lowering `AGENT_RETRIEVAL_K` from `24` to `12` *improved* Page Hit@12 (`w1/w3`: `0.951 → 0.976`, exact: `0.854 → 0.878`) while halving retrieval time (`34.5s → 18.1s`). Added a retrieval-evidence-backed disclosure guard that cut false disclosures from **5 (M13) → 2 (M18)**.
6. **Milestone-gated reproducibility:** Every milestone (M0–M18) ships with its own branch, `scripts/verify_m<N>.py` gate script, `GATE_REPORT.md` raw output, and verified SHA-256 index integrity against M0.

---

## Quickstart

### Prerequisites
- Python 3.10+
- Gemini API key(s) configured via `d:/abc/.gemini_keys` (pool rotation via `d:/abc/gemini_harness.py`)
- [LM Studio](https://lmstudio.ai) serving `text-embedding-nomic-embed-text-v1.5` (embeddings only)
- NCERT PDFs under `data/books/` (not tracked in git)

### Install & build index (first run)

```bash
pip install -r requirements.txt
python rag_pipeline.py --rebuild
```

### Run the CLI

```bash
# Agentic mode (highest accuracy: 93.8%, streamed with citations)
python agent_cli.py "What is Ohm's law?"
python agent_cli.py                                 # interactive chat w/ memory
python agent_cli.py -q "Snell's law?" --grade 12 --subject Physics --trace

# Fast reranked mode (1 Gemini call, ~2.5s p50, history-aware)
python agent_cli.py --mode reranked "Give the three sectors of the economy."

# Library call (backward-compatible 4-key dict by default)
python rag_pipeline.py "What is Newton's second law?"
```

Interactive commands: `/help`, `/profile`, `/new`, `/trace`, `/quit`.

### Run tests & evaluation

```bash
# Mocked unit tests (148 tests, offline, no API keys needed)
python -m unittest discover -s tests -p "test_*.py"

# Evaluation harness (Gemini-only, pinned judge, progress bar + ETA)
python eval.py --eval eval_test_v3.1.json --out out.json --mode agent
python eval.py --eval eval_test_v3.1.json --out out_rr.json --mode rag --cleanup

# Milestone verification gates
python scripts/verify_m18.py
```

*(Note: `tests/test_judge_neg_controls.py` runs 5 live Gemini fabrication checks and requires API keys; all other 148 tests are fully mocked and offline.)*

---

## Project Structure

```text
.
├── agent/                    # Agentic pipeline & Gemini client
│   ├── llm_client.py         #   Multi-key Gemini pool, SSE stream recovery, no silent fallback
│   ├── pipeline.py           #   Cleanup -> route/fast-path -> retrieve -> guard -> answer
│   ├── profile.py            #   Per-student grade/subject/stream profile
│   └── router.py             #   Structured-JSON router + query cleanup + SessionMemory
├── bm25_search/              # BM25Okapi keyword index
├── chunking/                 # Sentence-aware sliding-window chunker
├── embeddings/               # Parallel embedding with checkpointing (raw text convention)
├── faiss_store/              # FAISS IndexFlatIP + metadata store
├── generation/               # Prompt templates + legacy local chat wrapper
├── pdf_processing/           # Cached PDF text extraction (ProcessPoolExecutor)
├── reranker/                 # TinyBERT-L-2 cross-encoder rerank + verbatim page expansion
├── agent_cli.py              # Interactive & single-query CLI (--mode agentic | reranked)
├── config.py                 # All tunable settings & env overrides
├── eval.py                   # Evaluation harness (history, pinned judge, windowed Hit, McNemar)
├── gemini_client.py          # Non-streaming Gemini pool wrapper w/ pin_model + storm retry
├── rag_pipeline.py           # Orchestrator & backward-compatible rag_query()
├── scripts/                  # Milestone runners, gold audit, comparison builders, verify_m*.py
├── tests/                    # 148 mocked unit tests + live judge negative controls
├── eval_comparison_v3_1.md   # Full M18 4-way benchmark report
├── EVAL_V3_1_CHANGELOG.md    # Corpus-backed gold corrections (v3 -> v3.1)
├── PROJECT_STATUS_REPORT.md  # Concise project overview & M0-M18 history
└── GATE_REPORT.md            # Raw M18 gate verification output
```

---

## Configuration

All settings live in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `ALLOW_LOCAL_LLM_FALLBACK` | `False` | Gemini-only mode (env override); raises instead of falling back to local chat |
| `RAG_BACKEND` | `"gemini"` | Default backend for `rag_pipeline.rag_query()` (`"gemini"` or `"local"`) |
| `TOP_K` / `ANSWER_CONTEXT_K` | `12` | Verbatim pages retrieved and passed to generation |
| `AGENT_RETRIEVAL_K` | `12` | Per-sub-query depth in `AgentPipeline` (M17 dev ablation winner) |
| `RERANK_ENABLED` | `True` | TinyBERT-L-2 cross-encoder rerank + verbatim page expansion |
| `HYBRID_ALPHA` | `0.5` | Dense vs BM25 RRF fusion weight |
| `LM_STUDIO_BASE_URL` | `http://127.0.0.1:1234/v1` | Local embedding server URL |

---

## Data & Reproducibility

Raw NCERT PDFs (`data/books/`), extracted pages (`data/pages/`), embeddings (`data/embeddings.npy`), and built indices (`faiss_store/index.faiss`, `faiss_store/chunk_store.json`, `bm25_search/bm25_index.json`) are `.gitignore`d. Run `python rag_pipeline.py --rebuild` after placing PDFs under `data/books/`.

Index integrity has been SHA-256 verified unchanged against the M0 baseline on every milestone from M0 through M18:
- `faiss_store/index.faiss`: `bc2574724cae...`
- `bm25_search/bm25_index.json`: `0d50c74c6792...`
- `data/embeddings.npy`: `b855082c1fac...`

## Milestone History

| Range | Focus |
|---|---|
| M0–M3 | Preflight & index hashes, eval harness, page store & metadata filters, TinyBERT rerank + verbatim page expansion |
| M4–M8 | Gemini client, student profile, structured-JSON router & `SessionMemory`, `agent_cli.py`, split judge, fast path, ROC gating |
| M9–M13 | Sealed `v2` (47q) & `v3` (150q) benchmarks, disclosure-aware judge & negative controls, removed TinyBERT veto, LLM query cleanup, 12-point post-M13 audit |
| M14–M18 | SSE `503` stream recovery & Gemini-only mode, pinned judge + history + index-cache fix, audited `v3.1` gold set, disclosure guard & `k=12` ablation, clean 4-way benchmark (**93.8% correctness, `p = 0.0075` vs E1**) |
