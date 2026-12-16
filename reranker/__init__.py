# reranker/__init__.py
"""Milestone 3: cross-encoder reranking + verbatim page expansion.

Public API:
    get_reranker()      -> warm-loaded CrossEncoder singleton (once/process)
    warmup()            -> touch the model so first query is not slow
    score_pairs()       -> score (query, text) pairs on CPU
    PageStore           -> lazy reader for data/pages/{book_id}.jsonl
    get_page_for_book() -> fetch one raw page record by book_id/pdf_idx
    book_id_for_chunk() -> resolve a chunk dict to its metadata book_id
    rerank_and_expand() -> full post-retrieval pipeline used by rag_pipeline
"""

from .cross_encoder import get_reranker, warmup, score_pairs  # noqa: F401
from .page_store import (  # noqa: F401
    load_book, get_page, get_page_for_book, page_count, book_id_for_chunk,
)
from .expander import rerank_and_expand  # noqa: F401
