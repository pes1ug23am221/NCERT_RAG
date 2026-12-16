# build_page_store.py
"""Milestone 2: extract every NCERT PDF into a raw per-page JSONL store.

For each book in data/metadata.json, writes
``data/pages/{book_id}.jsonl`` with one JSON object per PDF page:

    {"pdf_idx": <0-based page index>, "printed_label": <str>, "text": <str>}

``printed_label`` is the folio printed on the page. Because NCERT PDFs mix
numbering regimes (Roman-numeral prelims, a short arabic front section, then
a body whose printed numbers are offset from pdf_idx -- e.g. Chemistry Part
II pdf_idx 15 prints "240"), labels are resolved in two passes per book:

  1. collect candidate folios per page: pure-digit or Roman-numeral words in
     the top ~12% / bottom ~10% margin bands;
  2. pick the dominant offset ``d = printed - pdf_idx`` across the book
     (the body numbering), locate the first "body" page, then assign each
     page the candidate closest to its expected value; front-matter pages
     use their own offset or Roman numerals; pages with no usable candidate
     fall back to the expected sequence value, then ``pdf_idx + 1``.

Extraction uses PyMuPDF ``page.get_text("text", sort=True)`` -- fast enough
for the full corpus (~14k pages). pymupdf4llm was benchmarked for the
formula-heavy comparison in extraction_check.md but is ~1-4 s/page, which
is impractical for a full-corpus pass.

Also writes ``data/pages/_stats.json`` with per-book page counts and
empty / near-empty (scanned) page counts used by extraction_check.md.

Modes:
  (default)        full extraction of text + labels
  --relabel-only   keep existing jsonl text, recompute printed_label only

All print() output is ASCII-only. Safe to re-run (overwrites outputs).
"""

import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402

PAGES_DIR = os.path.join(config.BASE_DIR, "data", "pages")
METADATA_PATH = os.path.join(config.BASE_DIR, "data", "metadata.json")
BOOKS_DIR = os.path.join(config.BASE_DIR, "data", "books")

# A page is "near-empty" when its extracted text has fewer than this many
# non-whitespace characters (typical of scanned/image-only pages).
NEAR_EMPTY_CHARS = 40

# How far a detected candidate may sit from the expected sequence value
# before we distrust it (allows small numbering gaps).
LABEL_TOLERANCE = 8

_DIGIT_RE = re.compile(r"^\d{1,4}$")
_ROMAN_RE = re.compile(r"^[ivxlcdmIVXLCDM]{2,8}$|^[ivIV]$")


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def label_candidates(page):
    """Return (digit_candidates:set[int], roman_candidates:set[str]) for a
    PyMuPDF page, scanning margin bands for standalone folio-like words."""
    try:
        words = page.get_text("words")
    except Exception:
        return set(), set()
    h = page.rect.height
    digits, romans = set(), set()
    for w in words:
        text = str(w[4]).strip()
        y0, y1 = w[1], w[3]
        in_band = y0 < 0.12 * h or y1 > 0.90 * h
        if not in_band:
            continue
        if _DIGIT_RE.match(text):
            digits.add(int(text))
        elif _ROMAN_RE.match(text):
            romans.add(text.lower())
    return digits, romans


def resolve_labels(candidates):
    """Resolve printed labels for one book.

    ``candidates``: list of (digit_set, roman_set) per pdf_idx.
    Returns list[str] of printed_label, same length.
    """
    n = len(candidates)
    if n == 0:
        return []

    # dominant body offset d = printed - pdf_idx (mode over all digit votes)
    votes = Counter()
    for i, (ds, _rs) in enumerate(candidates):
        for v in ds:
            votes[v - i] += 1
    d_star = votes.most_common(1)[0][0] if votes else None

    # front-matter offset (pages before the first body page)
    b0 = n
    if d_star is not None:
        for i, (ds, _rs) in enumerate(candidates):
            if any(abs(v - (i + d_star)) <= 1 for v in ds):
                b0 = i
                break
        else:
            b0 = 0  # every page votes for d_star somewhere; treat all as body
    front_votes = Counter()
    for i in range(b0):
        for v in candidates[i][0]:
            front_votes[v - i] += 1
    d_front = front_votes.most_common(1)[0][0] if front_votes else 1

    labels = []
    for i, (ds, rs) in enumerate(candidates):
        if i >= b0 and d_star is not None:
            exp, off = i + d_star, d_star
        else:
            exp, off = i + d_front, d_front

        label = None
        if ds:
            v = min(ds, key=lambda x: (abs(x - exp), x))
            if abs(v - exp) <= LABEL_TOLERANCE:
                label = str(v)
        if label is None and rs:
            # only trust roman candidates on front-matter pages or when no
            # numeric sequence exists at all
            if i < b0 or d_star is None:
                label = Counter(rs).most_common(1)[0][0]
        if label is None:
            if exp > 0:
                label = str(exp)
            elif rs:
                label = Counter(rs).most_common(1)[0][0]
            else:
                label = str(i + 1)
        labels.append(label)
    return labels


def _open_doc(pdf_path):
    import pymupdf
    return pymupdf.open(pdf_path)


def extract_book(book: dict, relabel_only: bool = False) -> dict:
    """Worker: extract one book's pages to data/pages/{book_id}.jsonl."""
    book_id = book["book_id"]
    rel = book["relative_path"]
    pdf_path = os.path.join(BOOKS_DIR, rel.replace("/", os.sep))
    out_path = os.path.join(PAGES_DIR, f"{book_id}.jsonl")
    stats = {
        "book_id": book_id,
        "relative_path": rel,
        "pages": 0,
        "empty": 0,
        "near_empty": 0,
        "ok": False,
        "error": "",
        "relabel_only": relabel_only,
    }
    try:
        doc = _open_doc(pdf_path)
        records = []
        if relabel_only:
            # reuse existing text; recompute labels only
            old = []
            with open(out_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        old.append(json.loads(line))
            if len(old) != doc.page_count:
                raise RuntimeError(
                    f"page count mismatch: jsonl={len(old)} "
                    f"pdf={doc.page_count}")
            records = [{"pdf_idx": r["pdf_idx"], "text": r["text"]}
                       for r in old]
        os.makedirs(PAGES_DIR, exist_ok=True)
        tmp_path = out_path + f".tmp_{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            if not relabel_only:
                for idx in range(doc.page_count):
                    page = doc[idx]
                    try:
                        text = page.get_text("text", sort=True) or ""
                    except Exception:
                        text = ""
                    stripped = text.strip()
                    if not stripped:
                        stats["empty"] += 1
                    elif len(stripped) < NEAR_EMPTY_CHARS:
                        stats["near_empty"] += 1
                    records.append({"pdf_idx": idx, "text": text,
                                    "_cands": label_candidates(page)})
                    stats["pages"] += 1
            # resolve labels for the whole book at once
            cands = [r.pop("_cands") for r in records] \
                if not relabel_only else None
            if relabel_only:
                cands = [label_candidates(doc[r["pdf_idx"]]) for r in records]
            labels = resolve_labels(cands)
            for rec, label in zip(records, labels):
                f.write(json.dumps(
                    {"pdf_idx": rec["pdf_idx"],
                     "printed_label": label,
                     "text": rec["text"]},
                    ensure_ascii=False,
                ) + "\n")
                if relabel_only:
                    stats["pages"] += 1
                    t = rec["text"].strip()
                    if not t:
                        stats["empty"] += 1
                    elif len(t) < NEAR_EMPTY_CHARS:
                        stats["near_empty"] += 1
        doc.close()
        os.replace(tmp_path, out_path)
        stats["ok"] = True
    except Exception as exc:  # noqa: BLE001 - report and continue
        stats["error"] = str(exc)
        try:
            os.remove(out_path + f".tmp_{os.getpid()}")
        except OSError:
            pass
    return stats


def main():
    relabel_only = "--relabel-only" in sys.argv
    max_workers = int(sys.argv[sys.argv.index("--workers") + 1]) \
        if "--workers" in sys.argv else min(os.cpu_count() or 4, 6)

    with open(METADATA_PATH, encoding="utf-8") as f:
        books = json.load(f)
    print(f"[PAGESTORE] {len(books)} books -> {PAGES_DIR} "
          f"({'relabel-only' if relabel_only else 'full extract'})",
          flush=True)
    os.makedirs(PAGES_DIR, exist_ok=True)

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(extract_book, b, relabel_only): b for b in books}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if res["ok"]:
                flag = ""
                if res["empty"] or res["near_empty"]:
                    flag = f"  [scan? empty={res['empty']} near={res['near_empty']}]"
                print(f"  [{done}/{len(books)}] {res['book_id']}: "
                      f"{res['pages']} pages{flag}", flush=True)
            else:
                print(f"  [{done}/{len(books)}] {res['book_id']}: FAILED "
                      f"{res['error']}", flush=True)

    results.sort(key=lambda r: r["book_id"])
    stats_path = os.path.join(PAGES_DIR, "_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({
            "engine": "pymupdf get_text(sort=True)",
            "near_empty_threshold_chars": NEAR_EMPTY_CHARS,
            "relabel_only": relabel_only,
            "books": results,
        }, f, ensure_ascii=False, indent=2)

    failed = [r for r in results if not r["ok"]]
    total_pages = sum(r["pages"] for r in results)
    total_empty = sum(r["empty"] for r in results)
    total_near = sum(r["near_empty"] for r in results)
    print(f"[PAGESTORE] done in {time.time()-t0:.1f}s | "
          f"{len(results)} books, {total_pages} pages, "
          f"empty={total_empty} near_empty={total_near} failed={len(failed)}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
