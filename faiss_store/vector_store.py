# vector_store.py
"""FAISS index management and metadata storage for the RAG pipeline.
The module maintains two module‑level globals:
- ``_index`` – the FAISS index instance.
- ``_chunk_store`` – a list of metadata dicts, where the list position matches the
  internal ID used by FAISS.
All helper functions operate on these globals.
"""

import os
import json
from typing import List, Dict

import numpy as np
import faiss

import config
import metadata_filters

# Module‑level state (initialized lazily).
_index = None  # type: ignore
_chunk_store: List[Dict] = []


def create_index(dimension: int):
    """Create a FAISS index according to ``config.FAISS_INDEX_TYPE``.

    Supported types:
    - ``IndexFlatIP`` – inner product (used with normalized vectors for cosine).
    - ``IndexFlatL2`` – Euclidean distance.
    """
    global _index
    if config.FAISS_INDEX_TYPE == "IndexFlatIP":
        _index = faiss.IndexFlatIP(dimension)
    elif config.FAISS_INDEX_TYPE == "IndexFlatL2":
        _index = faiss.IndexFlatL2(dimension)
    else:
        raise ValueError(f"Unsupported FAISS_INDEX_TYPE: {config.FAISS_INDEX_TYPE}")
    # If we want to enable ID mapping later, we could wrap with IndexIDMap, but for
    # a flat index the internal integer IDs are sufficient.


def add_chunks(chunks: List[Dict], embeddings: np.ndarray):
    """Add *embeddings* to the FAISS index and store corresponding *chunks*.

    ``chunks`` must be in the same order as the rows of ``embeddings``.
    ``embeddings`` is expected to be a NumPy ``float32`` array of shape
    ``(n_chunks, dim)``.
    """
    global _index, _chunk_store
    if _index is None:
        raise RuntimeError("FAISS index has not been created. Call create_index first.")
    if config.NORMALIZE_EMBEDDINGS:
        faiss.normalize_L2(embeddings)
    # Add vectors to index.
    _index.add(embeddings)
    # Extend metadata store – FAISS IDs are 0‑based sequential, matching list order.
    _chunk_store.extend(chunks)


_META_FIELDS = ("class_label", "subject", "title", "stream",
                "pdf_idx", "printed_label", "book_id")


def _result_from_meta(meta: Dict, idx: int, score: float) -> Dict:
    res = {
        "chunk_text": meta["chunk_text"],
        "source_filename": meta["source_filename"],
        "chunk_id": meta["chunk_id"],
        "doc_idx": int(idx),
        "score": float(score),
        "search_type": "semantic",
    }
    for field in _META_FIELDS:
        if field == "book_id" and "book_id" not in meta:
            res[field] = metadata_filters.book_id_for_doc(meta.get("doc_id", ""))
        elif field in meta:
            res[field] = meta[field]
        else:
            res[field] = "" if field != "pdf_idx" else None
    return res


def _filtered_search(query_embedding: np.ndarray, k: int,
                     predicate) -> List[Dict]:
    """Search with oversampling so narrow filters still return k hits.

    First pass fetches ``max(k*10, k+100)`` candidates; if fewer than k
    survive the filter, falls back to a full-index scan (exact).
    """
    n_total = _index.ntotal
    first_k = min(n_total, max(k * 10, k + 100))
    for attempt_k in (first_k, n_total):
        if attempt_k <= 0:
            return []
        distances, indices = _index.search(query_embedding, attempt_k)
        results: List[Dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(_chunk_store):
                continue
            meta = _chunk_store[idx]
            if predicate is not None and not predicate(meta):
                continue
            results.append(_result_from_meta(meta, idx, dist))
            if len(results) >= k:
                break
        if len(results) >= k or attempt_k >= n_total:
            return results
    return results


def search(query_embedding: np.ndarray, k: int = config.TOP_K,
           filters: dict = None) -> List[Dict]:
    """Search the index with *query_embedding* and return the top‑k chunks.

    The result dict contains ``chunk_text``, ``source_filename``, ``chunk_id``,
    ``score`` (higher is better for inner‑product similarity) plus metadata
    fields ``class_label``, ``subject``, ``title``, ``stream``, ``pdf_idx``
    and ``printed_label``.

    ``filters`` (optional): dict with any of ``class``, ``subject``,
    ``stream``, ``book_id``. When supplied, oversampling/full-scan
    guarantees up to ``k`` matching chunks are returned whenever ``k``
    matches exist.
    """
    if _index is None:
        raise RuntimeError("FAISS index not loaded or created.")
    # Ensure query is 2‑D (FAISS expects shape (1, dim)).
    if query_embedding.ndim == 1:
        query_embedding = query_embedding[np.newaxis, :]
    if config.NORMALIZE_EMBEDDINGS:
        faiss.normalize_L2(query_embedding)

    predicate = metadata_filters.compile_filter(filters)
    if predicate is None:
        distances, indices = _index.search(query_embedding, k)
        results: List[Dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(_chunk_store):
                continue
            results.append(_result_from_meta(_chunk_store[idx], idx, dist))
        return results

    return _filtered_search(query_embedding, k, predicate)


def get_chunks() -> List[Dict]:
    """Return all stored chunk metadata dictionaries."""
    return _chunk_store


def save(index_path: str = config.INDEX_PATH, metadata_path: str = config.METADATA_PATH):
    """Persist the FAISS index and the metadata store to disk.
    """
    if _index is None:
        raise RuntimeError("No FAISS index to save.")
    # Write the index binary.
    faiss.write_index(_index, index_path)
    # Store metadata as JSON (ensuring UTF‑8 safe).
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(_chunk_store, f, ensure_ascii=False, indent=2)


def load(index_path: str = config.INDEX_PATH, metadata_path: str = config.METADATA_PATH):
    """Load a previously saved FAISS index and its metadata.
    """
    global _index, _chunk_store
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        raise RuntimeError("FAISS index or metadata file not found.")
    _index = faiss.read_index(index_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        _chunk_store = json.load(f)


def index_exists(index_path: str = config.INDEX_PATH, metadata_path: str = config.METADATA_PATH) -> bool:
    """Return ``True`` if both the index and its metadata files exist.
    """
    return os.path.exists(index_path) and os.path.exists(metadata_path)


if __name__ == "__main__":  # pragma: no cover
    # Tiny manual test – create a dummy index, add two fake chunks, search.
    dim = config.EMBEDDING_DIM
    create_index(dim)
    dummy_chunks = [
        {"doc_id": "doc1", "chunk_id": "doc1_0", "source_filename": "a.txt", "chunk_text": "Hello world", "position": 0},
        {"doc_id": "doc2", "chunk_id": "doc2_0", "source_filename": "b.txt", "chunk_text": "Goodbye world", "position": 0},
    ]
    dummy_emb = np.random.rand(2, dim).astype(np.float32)
    add_chunks(dummy_chunks, dummy_emb)
    q = np.random.rand(1, dim).astype(np.float32)
    print("Search results:", search(q, k=2))
