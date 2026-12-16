# backfill_chunk_pages.py
"""Milestone 2: backfill pdf_idx / printed_label onto chunk_store.json.

For every chunk in ``faiss_store/chunk_store.json`` we locate the PDF page on
which the chunk's text STARTS (chunks that span a page boundary are assigned
to the start page) using the same pypdf extraction the original index was
built from (``pdf_processing.ingest.load_pdf`` joins per-page text and
``clean_text`` collapses whitespace).

Steps per book (parallel workers):
  1. Extract per-page text with pypdf; cache to
     ``data/.cache_pages/pypdf/{book_id}.jsonl`` (gitignored).
  2. Reconstruct the document text as ``" ".join(clean_text(page))`` --
     equivalent to ``clean_text("\\n".join(pages))`` used at ingest -- and
     verify it matches ``data/.cache_docs/{filename}.json`` when present.
  3. Walk the book's chunks in ``position`` order, ``str.find`` each
     ``chunk_text`` sequentially, and map the found offset to a page via
     cumulative page boundaries.
  4. ``printed_label`` is read from ``data/pages/{book_id}.jsonl``
     (produced by scripts/build_page_store.py).

A timestamped backup of chunk_store.json is written to
``faiss_store/chunk_store.json.bak_m2`` before any modification.
``index.faiss`` and ``bm25_index.json`` are NOT touched.

All print() output is ASCII-only.
"""

import bisect
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import pdf_processing.ingest as ingest  # noqa: E402

CHUNK_STORE = os.path.join(config.BASE_DIR, "faiss_store", "chunk_store.json")
BACKUP_PATH = CHUNK_STORE + ".bak_m2"
METADATA_PATH = os.path.join(config.BASE_DIR, "data", "metadata.json")
BOOKS_DIR = os.path.join(config.BASE_DIR, "data", "books")
CACHE_PAGES_DIR = os.path.join(config.BASE_DIR, "data", ".cache_pages", "pypdf")
PAGES_DIR = os.path.join(config.BASE_DIR, "data", "pages")
CACHE_DOCS_DIR = os.path.join(config.BASE_DIR, "data", ".cache_docs")

NEAR_EMPTY_CHARS = 40


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _load_labels(book_id: str):
    """Return {pdf_idx: printed_label} from the pymupdf page store."""
    path = os.path.join(PAGES_DIR, f"{book_id}.jsonl")
    labels = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                labels[rec.get("pdf_idx")] = rec.get("printed_label", "")
    return labels


def extract_book_pages(book: dict) -> dict:
    """Worker: pypdf per-page extraction, cached to .cache_pages/pypdf/.

    Returns status dict with per-book empty/near-empty stats.
    """
    book_id = book["book_id"]
    rel = book["relative_path"]
    pdf_path = os.path.join(BOOKS_DIR, rel.replace("/", os.sep))
    out_path = os.path.join(CACHE_PAGES_DIR, f"{book_id}.jsonl")
    stats = {"book_id": book_id, "pages": 0, "empty": 0,
             "near_empty": 0, "ok": False, "error": "", "cached": False}
    try:
        if os.path.exists(out_path):
            stats["cached"] = True
            with open(out_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    t = rec.get("text", "").strip()
                    stats["pages"] += 1
                    if not t:
                        stats["empty"] += 1
                    elif len(t) < NEAR_EMPTY_CHARS:
                        stats["near_empty"] += 1
            stats["ok"] = True
            return stats

        reader = ingest.PdfReader(pdf_path)
        os.makedirs(CACHE_PAGES_DIR, exist_ok=True)
        tmp = out_path + f".tmp_{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            for idx, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                stripped = text.strip()
                if not stripped:
                    stats["empty"] += 1
                elif len(stripped) < NEAR_EMPTY_CHARS:
                    stats["near_empty"] += 1
                f.write(json.dumps({"pdf_idx": idx, "text": text},
                                   ensure_ascii=False) + "\n")
                stats["pages"] += 1
        os.replace(tmp, out_path)
        stats["ok"] = True
    except Exception as exc:  # noqa: BLE001
        stats["error"] = str(exc)
    return stats


def _page_starts(cleaned_pages):
    """Cumulative char offsets where each cleaned page begins in doc text."""
    starts = []
    off = 0
    for p in cleaned_pages:
        starts.append(off)
        off += len(p) + 1  # single joining space
    return starts


def _ns_index(text: str):
    """Whitespace-stripped text + map back to original offsets.

    pypdf extraction drift (e.g. a space before a comma) makes exact
    ``str.find`` fail for some chunks; matching on the whitespace-free
    projection recovers them. Returns (ns_text, pos_map) where pos_map[j]
    is the original offset of the j-th non-whitespace char.
    """
    ns_chars = []
    pos_map = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            ns_chars.append(ch)
            pos_map.append(i)
    return "".join(ns_chars), pos_map


def _ns_of(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def locate_chunk(doc_text: str, chunk_text: str, start_hint: int,
                 ns_doc=None, ns_map=None):
    """Find chunk_text in doc_text; returns char offset or -1.

    Tries exact match first, then whitespace-insensitive match (for
    pypdf-vs-cache extraction drift), then progressive prefix fallbacks.
    """
    pos = doc_text.find(chunk_text, start_hint)
    if pos >= 0:
        return pos
    if ns_doc is not None:
        ns_chunk = _ns_of(chunk_text)
        if len(ns_chunk) >= 40:
            ns_pos = ns_doc.find(ns_chunk)
            if ns_pos >= 0:
                return ns_map[ns_pos]
    # progressive prefix fallback for chunks with minor whitespace drift
    for n in (200, 120, 80, 50):
        if len(chunk_text) > n:
            pos = doc_text.find(chunk_text[:n], start_hint)
            if pos >= 0:
                return pos
    return -1


def process_book(book: dict, chunks: list) -> dict:
    """Assign pdf_idx/printed_label to all chunks of one book."""
    book_id = book["book_id"]
    rel = book["relative_path"]
    filename = book["filename"]
    res = {"book_id": book_id, "chunks": len(chunks), "matched": 0,
           "fallback": 0, "ok": False, "error": ""}
    try:
        pages_path = os.path.join(CACHE_PAGES_DIR, f"{book_id}.jsonl")
        if not os.path.exists(pages_path):
            raise RuntimeError(f"missing page cache {pages_path}")
        raw_pages = []
        with open(pages_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_pages.append(json.loads(line)["text"])
        cleaned = [_clean(t) for t in raw_pages]
        doc_text = " ".join(cleaned)

        # sanity check vs the ingest cache used to build the index
        cache_file = os.path.join(CACHE_DOCS_DIR, f"{filename}.json")
        cache_text = None
        if os.path.exists(cache_file):
            with open(cache_file, encoding="utf-8") as f:
                cache_text = json.load(f).get("text", "")
        if cache_text is not None and cache_text != doc_text:
            res["warn"] = "doc_text mismatch vs .cache_docs"

        starts = _page_starts(cleaned)
        ns_doc, ns_map = _ns_index(doc_text)
        labels = _load_labels(book_id)
        n_pages = len(cleaned)

        ordered = sorted(chunks, key=lambda c: c.get("position", 0))
        assignments = []
        ptr = 0
        last_page = 0
        for chunk in ordered:
            pos = locate_chunk(doc_text, chunk.get("chunk_text", ""), ptr,
                               ns_doc=ns_doc, ns_map=ns_map)
            if pos < 0:
                # fallback: reuse previous chunk's page
                page_idx = last_page
                res["fallback"] += 1
            else:
                page_idx = bisect.bisect_right(starts, pos) - 1
                page_idx = max(0, min(page_idx, n_pages - 1))
                ptr = pos
                last_page = page_idx
                res["matched"] += 1
            assignments.append({
                "chunk_id": chunk.get("chunk_id"),
                "pdf_idx": int(page_idx),
                "printed_label": labels.get(page_idx) or str(page_idx + 1),
            })
        res["assignments"] = assignments
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001
        res["error"] = str(exc)
    return res


def main():
    max_workers = int(sys.argv[sys.argv.index("--workers") + 1]) \
        if "--workers" in sys.argv else min(os.cpu_count() or 4, 6)

    with open(CHUNK_STORE, encoding="utf-8") as f:
        chunks = json.load(f)
    with open(METADATA_PATH, encoding="utf-8") as f:
        books = json.load(f)

    # group chunk indices by doc_id -> book
    by_book = defaultdict(list)
    for chunk in chunks:
        by_book[chunk["doc_id"]].append(chunk)

    print(f"[BACKFILL] {len(chunks)} chunks across {len(by_book)} docs", flush=True)

    # 1. pypdf per-page extraction (cached)
    t0 = time.time()
    print("[BACKFILL] stage 1/2: pypdf per-page extraction...", flush=True)
    ext_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(extract_book_pages, b): b for b in books}
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            ext_results.append(r)
            done += 1
            if done % 10 == 0 or done == len(books):
                print(f"  [{done}/{len(books)}] pages extracted", flush=True)
    failed_ext = [r for r in ext_results if not r["ok"]]
    if failed_ext:
        for r in failed_ext[:10]:
            print(f"  [FAIL] {r['book_id']}: {r['error']}", flush=True)
        sys.exit(1)
    print(f"[BACKFILL] stage 1 done in {time.time()-t0:.1f}s", flush=True)

    # 2. assign page labels per book (parallel over books)
    print("[BACKFILL] stage 2/2: locating chunk start pages...", flush=True)
    t1 = time.time()
    book_by_rel = {b["relative_path"]: b for b in books}
    book_jobs = []
    for doc_id, book_chunks in by_book.items():
        book = book_by_rel.get(doc_id)
        if book is None:
            print(f"  [WARN] no metadata for doc_id {doc_id}", flush=True)
            continue
        book_jobs.append((book, book_chunks))

    proc_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(process_book, b, c): b for b, c in book_jobs}
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            proc_results.append(r)
            done += 1
            if r["ok"]:
                print(f"  [{done}/{len(book_jobs)}] {r['book_id']}: "
                      f"{r['matched']}/{r['chunks']} matched"
                      + (f" ({r['fallback']} fallback)" if r["fallback"] else "")
                      + (f" WARN {r.get('warn')}" if r.get("warn") else ""),
                      flush=True)
            else:
                print(f"  [{done}/{len(book_jobs)}] {r['book_id']}: FAILED {r['error']}",
                      flush=True)

    failed_proc = [r for r in proc_results if not r["ok"]]
    if failed_proc:
        for r in failed_proc[:10]:
            print(f"  [FAIL] {r['book_id']}: {r['error']}", flush=True)
        sys.exit(1)

    # apply assignments in the parent process
    by_chunk_id = {c["chunk_id"]: c for c in chunks}
    applied = 0
    for r in proc_results:
        book_id = r["book_id"]
        for a in r.get("assignments", []):
            chunk = by_chunk_id.get(a["chunk_id"])
            if chunk is None:
                continue
            chunk["pdf_idx"] = a["pdf_idx"]
            chunk["printed_label"] = a["printed_label"]
            chunk["book_id"] = book_id
            applied += 1
    print(f"[BACKFILL] applied {applied} chunk assignments", flush=True)

    total_fb = sum(r["fallback"] for r in proc_results)
    print(f"[BACKFILL] stage 2 done in {time.time()-t1:.1f}s | "
          f"fallback chunks={total_fb}", flush=True)

    # 3. backup + write (never overwrite an existing pristine backup)
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(CHUNK_STORE, BACKUP_PATH)
        print(f"[BACKFILL] backup -> {BACKUP_PATH}", flush=True)
    else:
        print(f"[BACKFILL] backup already exists -> {BACKUP_PATH}", flush=True)
    tmp_out = CHUNK_STORE + f".tmp_{os.getpid()}"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    os.replace(tmp_out, CHUNK_STORE)
    print(f"[BACKFILL] wrote {CHUNK_STORE} "
          f"({len(chunks)} chunks, {sum(r['matched'] for r in proc_results)} matched)",
          flush=True)


if __name__ == "__main__":
    main()
