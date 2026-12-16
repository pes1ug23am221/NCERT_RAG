# metadata_filters.py
"""Shared metadata filtering for retrieval (Milestone 2).

``filters`` is an optional dict with any of the keys:
    class, subject, stream, book_id

``class`` accepts an int (6), a digit string ("6") or a label ("Class 6").
``book_id`` is matched against data/metadata.json ``book_id`` values via the
chunk's ``doc_id`` (which stores the PDF ``relative_path``).

All matching is case-insensitive on string fields. An empty/None filters
dict matches everything.
"""

import json
import os
from typing import Dict, Optional

import config

_BOOK_MAP = None  # relative_path -> book_id


def _load_book_map() -> Dict[str, str]:
    global _BOOK_MAP
    if _BOOK_MAP is None:
        meta_path = os.path.join(config.BASE_DIR, "data", "metadata.json")
        _BOOK_MAP = {}
        try:
            with open(meta_path, encoding="utf-8") as f:
                for b in json.load(f):
                    _BOOK_MAP[b["relative_path"]] = b["book_id"]
        except Exception:
            _BOOK_MAP = {}
    return _BOOK_MAP


def book_id_for_doc(doc_id: str) -> str:
    """Resolve a chunk ``doc_id`` (PDF relative_path) to a metadata book_id."""
    return _load_book_map().get(doc_id, "")


def _norm_class(value) -> str:
    """Normalise a class filter/chunk value to a comparable string."""
    s = str(value).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits or s.lower()


def _norm_text(value) -> str:
    return str(value).strip().lower()


def compile_filter(filters: Optional[Dict]):
    """Return a predicate ``meta -> bool`` for the given filters.

    Returns None when no effective filters are supplied.
    """
    if not filters:
        return None
    book_map = _load_book_map()

    want_class = None
    if filters.get("class") is not None:
        want_class = _norm_class(filters["class"])
    want_subject = _norm_text(filters["subject"]) \
        if filters.get("subject") is not None else None
    want_stream = _norm_text(filters["stream"]) \
        if filters.get("stream") is not None else None
    want_book = _norm_text(filters["book_id"]) \
        if filters.get("book_id") is not None else None

    if want_class is None and want_subject is None \
            and want_stream is None and want_book is None:
        return None

    def predicate(meta: Dict) -> bool:
        if want_class is not None:
            got = _norm_class(meta.get("class", "")) or \
                _norm_class(meta.get("class_label", ""))
            # class_label like "Class 6" -> digits "6"; chunk["class"] is int
            if got != want_class:
                # also try matching raw class_label text
                if _norm_text(meta.get("class_label", "")) != \
                        _norm_text(filters.get("class")):
                    return False
        if want_subject is not None and \
                _norm_text(meta.get("subject", "")) != want_subject:
            return False
        if want_stream is not None and \
                _norm_text(meta.get("stream", "")) != want_stream:
            return False
        if want_book is not None:
            doc_id = meta.get("doc_id", "")
            bid = book_map.get(doc_id, "")
            if _norm_text(bid) != want_book:
                # allow matching on title/filename as a convenience
                if _norm_text(meta.get("title", "")) != want_book and \
                        _norm_text(meta.get("source_filename", "")) != want_book:
                    return False
        return True

    return predicate
