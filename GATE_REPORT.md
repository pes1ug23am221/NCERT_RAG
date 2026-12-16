# GATE REPORT — Milestone 0: Environment & Resource Preflight

Branch: `milestone-0` (from `master`)
Date: 2026-12-16
Script: `scripts/verify_m0.py` (read-only; no RAG code or index changes)
Command: `.venv/Scripts/python.exe scripts/verify_m0.py`
Exit code: **0**

## Baseline SHA-256 hashes (for M1-M5 integrity checks)

- `faiss_store/index.faiss` sha256=`bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f`
- `bm25_search/bm25_index.json` sha256=`0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08`

## Environment notes

- `pypdf`, `rank-bm25`, and `requests` were listed in `requirements.txt` but missing from `.venv`; they were installed via `pip install pypdf rank-bm25 requests` (pypdf 7.4.0, rank-bm25 0.2.2, requests 2.34.2). No repo files were changed.
- `pymupdf`, `pymupdf4llm`, and `sentence-transformers` are NOT installed (needed for M2/M3).
- `qwen/qwen3-4b` is a thinking model: `reasoning_content` consumes part of `MAX_TOKENS_RESPONSE` (512). `rag_query()` intermittently returns an empty answer or exceeds the 120 s HTTP timeout; `verify_m0.py` retries up to 3 attempts. Consider raising `MAX_TOKENS_RESPONSE` or disabling thinking in a later milestone if flakiness persists.

## Raw command output

```
==============================================================
  MILESTONE 0 PRE-FLIGHT CHECK  (read-only)
  repo: D:\a
  python: 3.12.4 (D:\a\.venv\Scripts\python.exe)
==============================================================

=== 1. DATA & INDEX FILES ===
[ OK ] exists: data/metadata.json (38,038 bytes)
[ OK ] exists: faiss_store/index.faiss (94,998,573 bytes)
[ OK ] exists: faiss_store/chunk_store.json (50,963,927 bytes)
[ OK ] exists: bm25_search/bm25_index.json (43,310,189 bytes)
[ OK ] exists: data/embeddings.npy (94,998,656 bytes)
[ OK ] exists: data/books/ (76 PDFs)
[ OK ] data/metadata.json contains 76 books (expected 76)

=== 2. BASELINE SHA-256 HASHES ===
[ OK ] faiss_store/index.faiss sha256=bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f
[ OK ] bm25_search/bm25_index.json sha256=0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08

=== 3. LM STUDIO ENDPOINTS ===
[ OK ] embedding model OK: text-embedding-nomic-embed-text-v1.5 (768d)
[ OK ] LLM model OK: qwen/qwen3-4b (reply: 'OK')

=== 4. RAG QUERY SMOKE TEST ===
[INDEX] Loading existing FAISS semantic index...
  FAISS index loaded.
[INDEX] Loading existing BM25 keyword index...
  BM25 index loaded.
[INFO] rag_query attempt 1 raised: timed out
[INFO] rag_query attempt 1 unusable; retrying...
[INDEX] Loading existing FAISS semantic index...
  FAISS index loaded.
[INDEX] Loading existing BM25 keyword index...
  BM25 index loaded.
[ OK ] rag_query returned non-empty answer (439 chars) and 5 sources in 257.9s
[INFO] answer preview: 'Ohm?s law states that the potential difference $ V $ across a conductor is directly proportional to the current $ I $ fl'
[INFO] top source: Class_12_Physics_Physics Part-I.pdf (score=0.01626123744050767)

=== 5. GEMINI HARNESS ===
[ OK ] harness exists: d:\abc\gemini_harness.py
[ OK ] .gemini_keys detected (4 key(s))
[ OK ] get_daily_stats() returned:
{
  "date": "2026-12-16",
  "exhausted": [],
  "per_key": [
    {
      "key_idx": 0,
      "rpd_remaining": 29280,
      "rpd_used": 0,
      "suffix": "9QCKVg"
    },
    {
      "key_idx": 1,
      "rpd_remaining": 29280,
      "rpd_used": 0,
      "suffix": "kej8fA"
    },
    {
      "key_idx": 2,
      "rpd_remaining": 29280,
      "rpd_used": 0,
      "suffix": "qVINDA"
    },
    {
      "key_idx": 3,
      "rpd_remaining": 29280,
      "rpd_used": 0,
      "suffix": "VYYlsA"
    }
  ],
  "per_model": {
    "gemini-3-flash-preview": {
      "rpd_limit": 76,
      "rpd_used": 0
    },
    "gemini-3.1-flash-lite": {
      "rpd_limit": 1960,
      "rpd_used": 0
    },
    "gemini-3.5-flash": {
      "rpd_limit": 76,
      "rpd_used": 0
    },
    "gemini-3.5-flash-lite": {
      "rpd_limit": 1960,
      "rpd_used": 0
    },
    "gemini-3.6-flash": {
      "rpd_limit": 76,
      "rpd_used": 0
    },
    "gemini-3.8-flash": {
      "rpd_limit": 76,
      "rpd_used": 0
    },
    "gemma-4-26b-a4b-it": {
      "rpd_limit": 56448,
      "rpd_used": 0
    },
    "gemma-4-31b-it": {
      "rpd_limit": 56448,
      "rpd_used": 0
    }
  },
  "timezone": "America/Los_Angeles",
  "total_remaining": 117120,
  "total_rpd_limit": 117120,
  "total_rpd_used": 0
}

=== 6. PYTHON PACKAGES ===
[ OK ] faiss: installed (version 1.15.0)
[ OK ] numpy: installed (version 2.5.2)
[ OK ] pypdf: installed (version 7.4.0)
[ OK ] rank_bm25: installed (version unknown)
[ OK ] requests: installed (version 2.34.2)
[INFO] pymupdf: NOT INSTALLED (needed for later milestones)
[INFO] pymupdf4llm: NOT INSTALLED (needed for later milestones)
[INFO] sentence_transformers: NOT INSTALLED (needed for later milestones)

==============================================================
  RESULT: ALL CHECKS PASSED
==============================================================
```
