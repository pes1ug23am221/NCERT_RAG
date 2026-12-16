# reranker/expander.py
"""Milestone 3 post-retrieval pipeline: cross-encoder rerank + verbatim
parent-window / raw-page expansion.

Flow (all deterministic except the cross-encoder scores):

  1. Take the top ``RERANK_CANDIDATES`` RRF-fused chunk candidates.
  2. Stage-1: score each (query, chunk_text) pair with the cross-encoder
     and keep the top ``RERANK_KEEP_CHUNKS``.
  3. Expand each kept chunk into a deterministic page window
     ``pdf_idx +/- EXPANSION_PAGE_WINDOW`` using the RAW page text from
     ``data/pages/{book_id}.jsonl`` -- verbatim, unmodified.
  4. Stage-2: score each (query, page_text) pair and return the top
     ``max(k, RERANK_TOP_K)`` page-level results.

Graceful degradation:
  * cross-encoder unavailable -> pure RRF top-k (M2 behaviour)
  * page store has no records for the candidates -> stage-1 reranked
    chunk-level top-k (chunk_text untouched)
"""

import config

from . import cross_encoder, page_store


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _warn(msg):
    print(f"[WARN] {_ascii(msg)}", flush=True)


def _page_offsets(window: int):
    offs = [0]
    for w in range(1, window + 1):
        offs.extend((-w, w))
    return offs


def _expand_chunk_to_pages(chunk: dict, window: int):
    """Yield ``(pdf_idx, page_record, offset)`` for a chunk's page window."""
    book_id = page_store.book_id_for_chunk(chunk)
    if not book_id:
        return
    center = chunk.get("pdf_idx")
    if not isinstance(center, int):
        return
    for off in _page_offsets(window):
        p = center + off
        if p < 0:
            continue
        rec = page_store.get_page_for_book(book_id, p)
        if rec is None:
            continue
        text = rec.get("text") or ""
        if not text.strip():
            continue
        yield p, rec, off


def _page_entry(parent: dict, rec: dict, pdf_idx: int, offset: int,
                parent_rank: int) -> dict:
    """Build a page-level result dict. ``chunk_text`` is the verbatim raw
    page text -- byte-identical to the ``text`` field in the page store."""
    entry = dict(parent)
    entry.update({
        "chunk_text": rec.get("text", ""),
        "pdf_idx": int(pdf_idx),
        "printed_label": rec.get("printed_label",
                                 parent.get("printed_label", "")),
        "expanded_page": True,
        "parent_chunk_id": parent.get("chunk_id"),
        "parent_rank": parent_rank,
        "page_offset": offset,
        "rrf_score": parent.get("score"),
        "search_type": "hybrid",
    })
    return entry


def rerank_and_expand(query: str, fused_results: list, k: int) -> list:
    """Rerank RRF candidates and expand to verbatim page-level context.

    ``fused_results`` must be RRF-ordered (best first) with at least
    ``RERANK_CANDIDATES`` entries when available. Returns a list of result
    dicts of length ``max(k, RERANK_TOP_K)`` (capped by available data).
    """
    n_out = max(int(k), int(getattr(config, "RERANK_TOP_K", 5)))
    n_out = min(n_out, int(getattr(config, "EXPANSION_MAX_RESULTS", 40)))

    candidates = list(fused_results)
    if not candidates:
        return []

    # ── Stage 1: cross-encoder rerank of chunk candidates ──────────────────
    n_cand = int(getattr(config, "RERANK_CANDIDATES", 30))
    stage1_pool = candidates[:n_cand]
    try:
        texts = [c.get("chunk_text", "") for c in stage1_pool]
        scores = cross_encoder.score_pairs(query, texts)
    except Exception as exc:  # noqa: BLE001 - degrade to RRF order
        _warn(f"stage-1 rerank failed ({exc}); using RRF order")
        return candidates[:k]

    # stable deterministic order: score desc, then original RRF rank
    order = {id(c): i for i, c in enumerate(candidates)}
    ranked = sorted(zip(stage1_pool, scores),
                    key=lambda t: (-t[1], order[id(t[0])]))
    keep = int(getattr(config, "RERANK_KEEP_CHUNKS",
                       max(5, n_out)))
    kept = [c for c, _ in ranked[:keep]]
    kept_scores = {id(c): s for c, s in ranked[:keep]}

    if not getattr(config, "EXPANSION_ENABLED", True):
        out = []
        for c in kept:
            item = dict(c)
            item["rerank_score"] = kept_scores.get(id(c))
            item["search_type"] = "hybrid"
            out.append(item)
        return out[:n_out]

    # ── Stage 2: deterministic page-window expansion + page rerank ─────────
    window = int(getattr(config, "EXPANSION_PAGE_WINDOW", 1))
    page_candidates = []   # (entry, offset, parent_rank)
    seen = set()
    for parent_rank, chunk in enumerate(kept):
        for pdf_idx, rec, off in _expand_chunk_to_pages(chunk, window):
            book_id = page_store.book_id_for_chunk(chunk)
            key = (book_id, pdf_idx)
            if key in seen:
                continue
            seen.add(key)
            entry = _page_entry(chunk, rec, pdf_idx, off, parent_rank)
            entry["chunk_rerank_score"] = kept_scores.get(id(chunk))
            page_candidates.append(entry)

    if not page_candidates:
        # No page-store coverage: fall back to reranked chunk-level results.
        out = []
        for c in kept:
            item = dict(c)
            item["rerank_score"] = kept_scores.get(id(c))
            item["search_type"] = "hybrid"
            out.append(item)
        # pad with remaining fused candidates if needed
        for c in candidates[keep:]:
            if len(out) >= n_out:
                break
            item = dict(c)
            item["search_type"] = "hybrid"
            out.append(item)
        return out[:n_out]

    try:
        page_texts = [c.get("chunk_text", "") for c in page_candidates]
        page_scores = cross_encoder.score_pairs(query, page_texts)
    except Exception as exc:  # noqa: BLE001
        _warn(f"stage-2 page rerank failed ({exc}); using stage-1 order")
        page_scores = [c.get("chunk_rerank_score") or 0.0
                       for c in page_candidates]

    order = {id(c): i for i, c in enumerate(page_candidates)}
    ranked_pages = sorted(
        zip(page_candidates, page_scores),
        key=lambda t: (-t[1],
                       t[0].get("parent_rank", 0),
                       abs(t[0].get("page_offset", 0)),
                       t[0].get("page_offset", 0),
                       order[id(t[0])]))

    out = []
    for entry, pscore in ranked_pages:
        item = dict(entry)
        item["score"] = float(pscore)
        item["rerank_score"] = float(pscore)
        out.append(item)
        if len(out) >= n_out:
            break

    # Pad with reranked chunks if page expansion yielded too few results.
    if len(out) < n_out:
        have = {(page_store.book_id_for_chunk(c), c.get("pdf_idx"))
                for c in out}
        for c, s in ranked:
            if len(out) >= n_out:
                break
            book_id = page_store.book_id_for_chunk(c)
            if (book_id, c.get("pdf_idx")) in have:
                continue
            item = dict(c)
            item["score"] = float(s)
            item["rerank_score"] = float(s)
            item["search_type"] = "hybrid"
            out.append(item)
            have.add((book_id, c.get("pdf_idx")))

    return out[:n_out]
