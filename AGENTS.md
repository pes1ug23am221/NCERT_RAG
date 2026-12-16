# AGENTS.md — Repository Guardrails for Devin

1. **Execution Environment:** You are running **locally** on this machine with access to `d:/a` (repo), `d:/abc/gemini_harness.py`, `d:/abc/.gemini_keys`, LM Studio (`http://127.0.0.1:1234/v1`), `data/books/`, `faiss_store/index.faiss`, and `bm25_search/bm25_index.json`.
2. **Branch & Scope Discipline:**
   - Work on **one branch and PR per milestone** (`milestone-1`, `milestone-2`, etc.). **Never merge** your own PR.
   - **Stop immediately** at the end of the assigned milestone. Do not start the next milestone, refactor unrelated code, or make "while I'm here" edits.
   - If a requirement conflicts with what you observe in the repo, **stop and ask** instead of guessing.
3. **Index Integrity:** Do **not** rebuild `faiss_store/index.faiss`, `bm25_search/bm25_index.json`, or `data/embeddings.npy` unless explicitly instructed. Verify SHA-256 hashes before and after each milestone.
4. **Embedding Convention:** `embeddings/embeddings.py` embeds **raw text without `search_query:` or `search_document:` prefixes**. Keep raw text in `embed_query()` and any chapter-title similarity so vectors match `index.faiss`.
5. **Backward Compatibility:** Keep `rag_query()` in `rag_pipeline.py` backward-compatible.
6. **Windows `cp1252` Console Safety:** All `print()` output must be **ASCII-only** (no Unicode arrows, checkmarks, or box-drawing characters).
7. **Secrets & `.gitignore`:** Never hardcode API keys, read/print `d:/abc/.gemini_keys` contents, or commit large binaries (`data/books/`, `*.faiss`, `*.npy`, `chunk_store.json`, `bm25_index.json`, `data/pages/`).
8. **Gate Evidence:** End every milestone with `scripts/verify_m<N>.py` and `GATE_REPORT.md` containing the raw command outputs for every gate check.
