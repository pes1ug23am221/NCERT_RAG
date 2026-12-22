# reranker/page_store.py
"""Lazy reader for the raw page store ``data/pages/{book_id}.jsonl``.

Each line is ``{"pdf_idx": int, "printed_label": str, "text": str}`` where
``text`` is the verbatim PyMuPDF extraction of that page -- unmodified raw
text, suitable for deterministic parent-window expansion.

Files are loaded once per book_id per process and cached in memory.
"""

import json
import os
import threading
from typing import Dict, Optional

import config
import metadata_filters

PAGES_DIR = os.path.join(config.BASE_DIR, "data", "pages")

_BOOK_PAGES: Dict[str, Dict[int, dict]] = {}
_BOOK_COUNTS: Dict[str, int] = {}
_LOCK = threading.Lock()


def _resolve_book_id(chunk: dict) -> str:
    bid = chunk.get("book_id") or ""
    if bid:
        return bid
    return metadata_filters.book_id_for_doc(chunk.get("doc_id", ""))


def load_book(book_id: str) -> Dict[int, dict]:
    """Return ``{pdf_idx: record}`` for a book, loading + caching once."""
    cached = _BOOK_PAGES.get(book_id)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _BOOK_PAGES.get(book_id)
        if cached is not None:
            return cached
        pages: Dict[int, dict] = {}
        path = os.path.join(PAGES_DIR, f"{book_id}.jsonl")
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        pi = rec.get("pdf_idx")
                        if isinstance(pi, int):
                            pages[pi] = rec
            except OSError:
                pages = {}
        _BOOK_PAGES[book_id] = pages
        _BOOK_COUNTS[book_id] = len(pages)
        return pages


def get_page(chunk_or_book: dict, pdf_idx) -> Optional[dict]:
    """Fetch a page record.

    Accepts either a chunk dict (book resolved via ``book_id``/``doc_id``)
    or a bare ``book_id`` string plus explicit pdf_idx handled by caller --
    for string input use ``get_page_for_book``.
    """
    if isinstance(chunk_or_book, str):
        return load_book(chunk_or_book).get(int(pdf_idx))
    book_id = _resolve_book_id(chunk_or_book)
    if not book_id:
        return None
    if pdf_idx is None:
        return None
    return load_book(book_id).get(int(pdf_idx))


def get_page_for_book(book_id: str, pdf_idx) -> Optional[dict]:
    if not book_id:
        return None
    return load_book(book_id).get(int(pdf_idx))


def page_count(book_id: str) -> int:
    load_book(book_id)
    return _BOOK_COUNTS.get(book_id, 0)


def book_id_for_chunk(chunk: dict) -> str:
    return _resolve_book_id(chunk)
