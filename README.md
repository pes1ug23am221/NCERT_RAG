# NCERT RAG Pipeline

A hybrid RAG (Retrieval-Augmented Generation) system built over NCERT textbooks. Given a question, it retrieves relevant passages using both semantic search (FAISS) and keyword search (BM25), fuses the results, and generates an answer via a local LLM running in LM Studio.

---

## How it works

```
Query
  │
  ├─► BM25 keyword search  ──┐
  │                           ├─► Reciprocal Rank Fusion ─► Top-K chunks ─► LLM ─► Answer
  └─► FAISS semantic search ─┘
```

1. **PDF processing** — raw NCERT PDFs are extracted to plain text using `pypdf`, cleaned, and cached to disk.
2. **Chunking** — text is split into 200-token windows with 50-token overlap using a sentence-aware splitter.
3. **Embeddings** — chunks are embedded in parallel (4 workers) via the `nomic-embed-text-v1.5` model served by LM Studio.
4. **FAISS index** — 768-dimensional vectors stored in a `IndexFlatIP` (cosine similarity via inner product on normalised vectors).
5. **BM25 index** — tokenised chunks indexed with BM25Okapi (`k1=1.5`, `b=0.75`) for keyword recall.
6. **Hybrid retrieval** — both indexes are queried and their ranked lists are fused with Reciprocal Rank Fusion (RRF, `k=60`).
7. **Generation** — top chunks are packed into a prompt and sent to a local LLM (`qwen/qwen3-4b`) via LM Studio.

---

## Project structure

```
.
├── config.py               # All settings: paths, model names, chunk size, retrieval params
├── rag_pipeline.py          # Entry point — runs a query end to end
├── requirements.txt
│
├── pdf_processing/          # PDF extraction (ProcessPoolExecutor, disk-cached)
├── chunking/                # Sentence-aware sliding window chunker
├── embeddings/              # Parallel embedding with checkpointing
├── faiss_store/             # FAISS index + chunk metadata store
├── bm25_search/             # BM25 keyword index
├── generation/              # Prompt builder + LM Studio LLM call
├── reranker/                # Milestone 3: cross-encoder rerank + page expansion
├── agent/                   # Milestones 4-5: Gemini router, pipeline, CLI backend
│   ├── llm_client.py        #   Gemini client w/ LM Studio fallback + streaming
│   ├── profile.py           #   student profile (~/.ncert_rag/profile.json)
│   ├── router.py            #   Gemini structured-JSON router + SessionMemory
│   └── pipeline.py          #   route -> retrieve -> sufficiency -> answer
├── agent_cli.py             # Milestone 5: interactive/single-query CLI
├── eval.py                  # Eval harness (--mode rag|agent)
└── scripts/                 # verify_m*.py milestone gate scripts
```

---

## Setup

### Prerequisites

- Python 3.10+
- [LM Studio](https://lmstudio.ai) running locally with:
  - An embedding model loaded: `text-embedding-nomic-embed-text-v1.5`
  - A chat model loaded: `qwen/qwen3-4b` (or any compatible model)
- NCERT PDFs placed under `data/books/`

### Install

```bash
pip install -r requirements.txt
```

### Build the indexes (first run only)

```bash
python rag_pipeline.py --rebuild
```

This extracts text from all PDFs, chunks them, embeds and indexes them. It resumes safely if interrupted.

### Query

```bash
python rag_pipeline.py "What is Newton's second law?"
```

### Agentic RAG CLI (Milestone 5+)

`agent_cli.py` exposes the Gemini-powered agentic pipeline: a structured-JSON
router resolves follow-ups and decides retrieval scope, filtered hybrid
search + cross-encoder reranking + verbatim page expansion feed a streamed,
grounded answer.

Milestone 7 added a **fast path**: single-turn, single-subject queries with a
strong pooled retrieval score are answered directly by the M3 pipeline without
extra Gemini routing calls, cutting latency for the common case.

Milestone 11 finalized the pipeline behaviour:

- **No TinyBERT hard veto** — the M8 ACCEPT/REJECT gate was removed; the only
  pre-LLM skip fires when *both* dense cosine and BM25 scores are near zero.
- **LLM query cleanup** — conversational/profile chatter is stripped and
  typos/Hinglish normalized into clean search terms for FAISS+BM25, while the
  original query + student profile still drive answer generation.
- **Generous context** — `TOP_K = ANSWER_CONTEXT_K = 12` verbatim pages with
  balanced slots across sub-queries.
- **Disclose-and-answer** — out-of-corpus questions get an explicit
  *"not covered in the NCERT textbooks"* disclosure, optionally followed by a
  clearly labeled `[General Knowledge - Not from NCERT Textbooks]` answer.
- **Grounded arithmetic & synthesis** — Gemini may apply retrieved formulas to
  user-given numbers (steps + `[Book, p. N]` citations) and may add a labeled
  `[Synthesis / Connecting Note]` bridging cross-book facts.
- The A/B winner on the dev set was kept: **TinyBERT-L-2 top-12 rerank +
  verbatim page expansion** (`RERANK_ENABLED=True`).

```bash
python agent_cli.py "What is Ohm's law?"        # single query (streamed)
python agent_cli.py                             # interactive chat (rolling memory)
python agent_cli.py -q "Snell's law?" --grade 12 --subject Physics
python agent_cli.py --trace                     # print router/filters/scores/tokens
python agent_cli.py --show-profile              # show effective student profile
```

- `--grade` / `--subject` / `--stream` are **session-only** profile overrides;
  the persisted profile lives at `~/.ncert_rag/profile.json`.
- Interactive commands: `/help`, `/profile`, `/new` (reset memory),
  `/trace` (toggle traces), `/quit`.
- `--trace` prints the router JSON, retrieval filters, reranker scores,
  retry count, `backend_used` per LLM call, and token cost.
- All LLM calls go through Gemini (`agent/llm_client.py`) with automatic
  LM Studio fallback; any fallback is flagged loudly in the output and in
  `--trace` (`backend_used=lm_studio`).

### Evaluation

```bash
python eval.py --eval eval_test.json --out eval_m5.json --mode agent
```

`--mode rag` (default) reproduces the M1-M3 benchmark; `--mode agent` runs
the Milestone-5+ pipeline and additionally logs `llm_calls`, token cost,
TTFT and total latency per query. A run that used LM Studio fallback is
flagged `fallback_contaminated` in the output JSON.

#### Milestone 13 sealed benchmark (`eval_test_v3.json`, 150 queries)

Final 3-way comparison on the sealed held-out set (130 answerable +
20 out-of-corpus incl. 10 near-domain refusals; zero overlap with the
tune/dev v2 sets), all with **0 LM Studio fallback contamination**,
generator `gemini-3.5-flash-lite`, judge `gemini-3.1-flash-lite`
(425/450 judge calls; remainder failed over to other Gemini models,
recorded per query):

| Metric | `baseline` | `reranked` | `v3_agentic` |
|---|---:|---:|---:|
| Correctness (non-refusal) | 82.5% | 84.5% | 86.9% |
| Hit@5 book (non-refusal) | 93.8% | 93.8% | 98.5% |
| Hit@12 book (non-refusal) | 96.2% | 96.2% | 99.2% |
| Page Hit@12 (non-refusal) | 68.5% | 73.1% | 69.2% |
| Faithfulness (all non-disclosing) | 99.8% | 100.0% | 99.8% |
| Disclosure accuracy (far + near) | 100% | 100% | 100% |
| p50 / p95 total latency (s) | 1.4 / 2.7 | 2.1 / 3.2 | 3.7 / 7.0 |
| p50 TTFT (s, streamed answer) | n/a | n/a | 1.0 |
| LLM calls / query | 1.0 | 1.0 | 2.4 |

Exact McNemar two-sided p-values on per-query correctness:
`v3_agentic` vs `baseline` p=0.327, vs `reranked` p=0.557 — the
agentic pipeline's correctness gain is **not statistically significant**
on this set, though it roughly doubles retrieval depth quality
(Hit@12 99.2% vs 96.2%) at ~2.4x LLM calls and ~2.5x p50 latency.
Full tables with Wilson 95% CIs:
[`eval_comparison_v3.md`](eval_comparison_v3.md).

**Post-M13 review follow-up** (uncommitted-analysis artifacts now tracked:
`scripts/m13_*.py`, `eval_v3_mt_history.json`, `gate_sim.json`,
`m13_pagehit_probe.json`, `m13_rejudge.json`, `q7_*.txt`): a 12-point audit
of the sealed runs found the agentic multi-turn edge was a **history
artifact** (rag configs ignored `entry["history"]`; with history all
configs hit 15/15 on the 15 multi-turn items), 5 McNemar pairs were lost
to judge JSON parse errors, 2 enumeration misses were mid-sentence
truncations, agentic over-disclosed on 5/130 answerable queries, and its
Page Hit@12 gap traces to retrieval misses upstream of slot balancing.
Review decision: **`reranked` + history is the intended default**;
`v3_agentic` stays behind a flag pending an over-disclosure guard,
output-budget/truncation fixes, and retrieval ablations. Re-judging a
50-query sample showed 94% correctness agreement (same-family judges
only — a cross-family check is still pending).

#### Milestone 9 sealed benchmark (`eval_test_v2.json`, 47 queries)

Three runs on the sealed held-out set (zero overlap with
`eval_tune_v2.json`, zero Maths answerable queries, 6 refusals), all with
**0 LM Studio fallback contamination**:

| Metric | `baseline_v2` | `m3_reranked` | `v2_agentic` |
|---|---:|---:|---:|
| Hit@5 (non-refusal) | 97.6% | 87.8% | 90.2% |
| Hit@10 (non-refusal) | 100.0% | 97.6% | 95.1% |
| Page Hit@5 | 58.5% | 63.4% | 61.0% |
| Faithfulness (mean) | 100.0% | 100.0% | 100.0% |
| Correctness (mean) | 70.7% | 70.7% | 61.0% |
| Refusal accuracy | 100.0% | 100.0% | 100.0% |
| p50 TTFT (s) | n/a | n/a | 1.6 |
| p95 total latency (s) | 4.0 | 5.4 | 7.6 |
| LLM calls / query | 1.0 | 1.0 | 1.5 |

Per-category correctness was **tied** between `v2_agentic` and the best
baseline on `higher_from_lower_profile` (50%), `cross_grade` (0%),
`cross_subject` (75%) and `multi_turn` (78%) - the agentic pipeline's
partial-answer synthesis improves coverage but did not strictly beat the
baselines on the sealed set; `refusal` stayed perfect (100%) and
`single_book` Hit@5 showed no regression vs `m3_reranked` (100%). Full
tables with Wilson 95% CIs: [`eval_comparison_v2.md`](eval_comparison_v2.md).

Note: the requested judge `gemini-3.5-flash` hit its daily quota during
the runs, so most judge calls were served by `gemini-3.5-flash-lite`
(recorded per query in the run JSONs); a second agentic attempt scored
worse on `multi_turn` and was discarded.

---

## Configuration

All tunable parameters live in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `LM_STUDIO_BASE_URL` | `http://127.0.0.1:1234/v1` | LM Studio server URL |
| `CHUNK_SIZE_TOKENS` | `200` | Tokens per chunk |
| `CHUNK_OVERLAP_TOKENS` | `50` | Overlap between chunks |
| `EMBED_WORKERS` | `4` | Parallel embedding threads |
| `TOP_K` | `12` | Chunks/pages retrieved & fed to the LLM (M11) |
| `HYBRID_ALPHA` | `0.5` | Semantic vs keyword weight |
| `RERANK_ENABLED` | `True` | TinyBERT cross-encoder rerank + page expansion (M3/M11 winner) |
| `LLM_MODEL_NAME` | `qwen/qwen3-4b` | Chat model name in LM Studio (fallback only) |

---

## Data

The `data/books/` folder and built indexes (`faiss_store/index.faiss`, `bm25_search/bm25_index.json`, `faiss_store/chunk_store.json`) are not tracked in git. Run `--rebuild` after adding your PDFs.
