# agent/catalog.py
"""Compact 76-book NCERT catalog built from data/metadata.json (Milestone 19).

Feeds the router a ~900-token table of every book in the collection
(``book_id | Class N | Subject | Title``) so the agent can speculate exact
``target_books`` for additive targeted retrieval (Speculative Book Union).
All functions degrade cleanly to empty collections when metadata.json is
absent (e.g. isolated unit tests).
"""

from __future__ import annotations

import json
import os
from typing import Any

import config

_CATALOG_CACHE: list[dict[str, Any]] | None = None
_RENDERED_CACHE: str | None = None


def load_catalog(meta_path: str | None = None) -> list[dict[str, Any]]:
    """Load and cache book metadata entries from data/metadata.json."""
    global _CATALOG_CACHE
    if meta_path is None and _CATALOG_CACHE is not None:
        return _CATALOG_CACHE
    path = meta_path or os.path.join(config.BASE_DIR, "data", "metadata.json")
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        out = [
            {
                "book_id": str(b.get("book_id", "")).strip(),
                "class": b.get("class"),
                "subject": str(b.get("subject", "")).strip(),
                "title": str(b.get("title", "")).strip(),
            }
            for b in rows
            if isinstance(b, dict) and b.get("book_id")
        ]
    except Exception:
        out = []
    if meta_path is None:
        _CATALOG_CACHE = out
    return out


def valid_book_ids(meta_path: str | None = None) -> set[str]:
    """Return the set of valid ``book_id`` strings in the corpus."""
    return {b["book_id"] for b in load_catalog(meta_path)}


def filter_valid_books(book_ids: list[str] | None,
                       max_books: int = 4,
                       meta_path: str | None = None) -> list[str]:
    """Keep only exact valid ``book_id`` values (deduped, capped)."""
    if not book_ids:
        return []
    valid = valid_book_ids(meta_path)
    if not valid:
        return []
    valid_low = {v.lower(): v for v in valid}
    out: list[str] = []
    for raw in book_ids:
        key = str(raw or "").strip().lower()
        match = valid_low.get(key)
        if match and match not in out:
            out.append(match)
            if len(out) >= max_books:
                break
    return out


def render_catalog_prompt(meta_path: str | None = None) -> str:
    """Render a compact one-line-per-book table (~900 tokens for 76 books)."""
    global _RENDERED_CACHE
    if meta_path is None and _RENDERED_CACHE is not None:
        return _RENDERED_CACHE
    rows = load_catalog(meta_path)
    if not rows:
        return ""
    lines = ["Available NCERT textbook catalog (book_id | Class | Subject | Title):"]
    for b in rows:
        lines.append(
            f"- {b['book_id']} | Class {b['class']} | {b['subject']} | {b['title']}"
        )
    text = "\n".join(lines)
    if meta_path is None:
        _RENDERED_CACHE = text
    return text
