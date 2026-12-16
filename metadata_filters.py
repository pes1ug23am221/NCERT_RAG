# metadata_filters.py
"""Shared metadata filtering for retrieval (Milestone 2).

``filters`` is an optional dict with any of the keys:
    class, subject, stream, book_id

``class`` accepts an int (6), a digit string ("6"), a label ("Class 6") or a
list of any of those (Milestone 4b grade_scope="include_lower"/"any" support).
``subject`` and ``stream`` accept a string or a list of strings.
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


def _as_set(value, norm):
    """Normalise a filter value (scalar or list) to a set of norm() strings."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        out = {norm(v) for v in value
               if v is not None and str(v).strip()}
        return out or None
    out = norm(value)
    return {out} if out else None


def compile_filter(filters: Optional[Dict]):
    """Return a predicate ``meta -> bool`` for the given filters.

    Returns None when no effective filters are supplied.
    """
    if not filters:
        return None
    book_map = _load_book_map()

    want_class = _as_set(filters.get("class"), _norm_class)
    want_subject = _as_set(filters.get("subject"), _norm_text)
    want_stream = _as_set(filters.get("stream"), _norm_text)
    want_book = _norm_text(filters["book_id"]) \
        if filters.get("book_id") is not None else None

    # Raw (un-normalised-digit) class values for the class_label text fallback.
    raw_class = filters.get("class")
    if isinstance(raw_class, (list, tuple, set)):
        raw_class_set = {_norm_text(v) for v in raw_class}
    elif raw_class is not None:
        raw_class_set = {_norm_text(raw_class)}
    else:
        raw_class_set = set()

    if want_class is None and want_subject is None \
            and want_stream is None and want_book is None:
        return None

    def predicate(meta: Dict) -> bool:
        if want_class is not None:
            got = _norm_class(meta.get("class", "")) or \
                _norm_class(meta.get("class_label", ""))
            # class_label like "Class 6" -> digits "6"; chunk["class"] is int
            if got not in want_class:
                # also try matching raw class_label text
                if _norm_text(meta.get("class_label", "")) not in \
                        raw_class_set:
                    return False
        if want_subject is not None and \
                _norm_text(meta.get("subject", "")) not in want_subject:
            return False
        if want_stream is not None and \
                _norm_text(meta.get("stream", "")) not in want_stream:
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
