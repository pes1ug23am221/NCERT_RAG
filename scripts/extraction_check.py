# extraction_check.py
"""Milestone 2: PDF text-extraction quality check -> extraction_check.md.

Two parts:

1. Formula-heavy sample (20 pages): compares pypdf vs PyMuPDF
   (``page.get_text``) vs pymupdf4llm markdown on pages selected from
   formula-dense regions of the corpus (eval formula sources + pages with
   the highest density of math symbols in the page store).

2. Per-book empty / near-empty (scanned) page counts across all 76 PDFs:
   - PyMuPDF stats from ``data/pages/_stats.json``
     (scripts/build_page_store.py).
   - pypdf stats recomputed from ``data/.cache_pages/pypdf/{book_id}.jsonl``
     (written by scripts/backfill_chunk_pages.py; same extractor the index
     was built with).

All print() output is ASCII-only.
"""

import json
import os
import re
import sys
from collections import Counter

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402

PAGES_DIR = os.path.join(config.BASE_DIR, "data", "pages")
PYPDF_CACHE = os.path.join(config.BASE_DIR, "data", ".cache_pages", "pypdf")
BOOKS_DIR = os.path.join(config.BASE_DIR, "data", "books")
METADATA_PATH = os.path.join(config.BASE_DIR, "data", "metadata.json")
OUT_MD = os.path.join(config.BASE_DIR, "extraction_check.md")

NEAR_EMPTY_CHARS = 40
N_SAMPLE = 20

# characters that typically indicate printed math/formulae
MATH_RE = re.compile(r"[=≈∑∫∂Δ±×÷^{}\\→←↑↓α-ωΑ-Ω]")


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _math_score(text: str) -> int:
    return len(MATH_RE.findall(text or ""))


def _pick_sample_pages(books, page_store):
    """Pick up to N_SAMPLE formula-heavy pages.

    Sources: every eval entry with category 'formula' that has a source
    pdf_idx, then top math-score pages from Physics/Chemistry books.
    """
    picks = []  # (book_id, pdf_idx, why)
    seen = set()
    for eval_fn in ("eval_test.json", "eval_tune.json"):
        path = os.path.join(BASE_DIR, eval_fn)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for e in json.load(f):
                if e.get("category") == "formula" and e.get("source"):
                    src = e["source"]
                    key = (src["book_id"], int(src["pdf_idx"]))
                    if key not in seen:
                        seen.add(key)
                        picks.append((src["book_id"], int(src["pdf_idx"]),
                                      f"eval {e['id']}"))
    # fill remaining slots with math-densest pages from page store
    if len(picks) < N_SAMPLE:
        candidates = []
        for book in books:
            bid = book["book_id"]
            subj = (book.get("subject") or "").lower()
            if not any(s in subj for s in ("physics", "chemistry", "math")):
                continue
            jl = os.path.join(PAGES_DIR, f"{bid}.jsonl")
            if not os.path.exists(jl):
                continue
            best = []
            with open(jl, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    t = rec.get("text", "")
                    if len(t.strip()) < 200:
                        continue
                    best.append((_math_score(t), rec["pdf_idx"]))
            best.sort(reverse=True)
            for score, idx in best[:3]:
                if score > 0:
                    candidates.append((score, bid, idx))
        candidates.sort(reverse=True)
        for score, bid, idx in candidates:
            if len(picks) >= N_SAMPLE:
                break
            if (bid, idx) not in seen:
                seen.add((bid, idx))
                picks.append((bid, idx, f"math-dense score={score}"))
    return picks[:N_SAMPLE]


def _extract_three(book, pdf_idx):
    """Return (pypdf_text, pymupdf_text, pymupdf4llm_text) for one page."""
    import pymupdf
    import pymupdf4llm
    pymupdf4llm._use_layout = False  # rag path; layout engine is ~30x slower

    rel = book["relative_path"]
    pdf_path = os.path.join(BOOKS_DIR, rel.replace("/", os.sep))
    book_id = book["book_id"]

    # pypdf: prefer the backfill cache, else extract directly
    pypdf_text = ""
    cache = os.path.join(PYPDF_CACHE, f"{book_id}.jsonl")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("pdf_idx") == pdf_idx:
                    pypdf_text = rec.get("text", "")
                    break
    if not pypdf_text:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        if pdf_idx < len(reader.pages):
            pypdf_text = reader.pages[pdf_idx].extract_text() or ""

    doc = pymupdf.open(pdf_path)
    page = doc[pdf_idx]
    pymupdf_text = page.get_text("text", sort=True) or ""
    try:
        md = pymupdf4llm.to_markdown(doc, pages=[pdf_idx])
    except Exception as exc:  # noqa: BLE001
        md = f"<pymupdf4llm error: {exc}>"
    doc.close()
    return pypdf_text, pymupdf_text, md


def _stats_from_pypdf_cache(books):
    """Per-book empty/near-empty counts from the pypdf page cache."""
    rows = []
    for book in books:
        bid = book["book_id"]
        path = os.path.join(PYPDF_CACHE, f"{bid}.jsonl")
        pages = empty = near = 0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    t = json.loads(line).get("text", "").strip()
                    pages += 1
                    if not t:
                        empty += 1
                    elif len(t) < NEAR_EMPTY_CHARS:
                        near += 1
        rows.append({"book_id": bid, "pages": pages,
                     "empty": empty, "near_empty": near})
    return rows


def main():
    with open(METADATA_PATH, encoding="utf-8") as f:
        books = json.load(f)
    book_by_id = {b["book_id"]: b for b in books}

    stats_path = os.path.join(PAGES_DIR, "_stats.json")
    with open(stats_path, encoding="utf-8") as f:
        mupdf_stats = {b["book_id"]: b for b in json.load(f)["books"]}
    pypdf_stats = {r["book_id"]: r for r in _stats_from_pypdf_cache(books)}

    picks = _pick_sample_pages(books, PAGES_DIR)
    print(f"[CHECK] {len(picks)} sample pages selected", flush=True)

    lines = []
    lines.append("# Extraction Check — pypdf vs PyMuPDF vs pymupdf4llm")
    lines.append("")
    lines.append("Milestone 2 gate artifact. Compares text extraction on "
                 "formula-heavy NCERT pages and reports per-book "
                 "empty/near-empty (scanned) page counts across all 76 PDFs "
                 "(13,819 pages total; the corpus contains whole-book PDFs "
                 "only — multi-part books such as 'Chemistry Part I/II' are "
                 "separate metadata entries, i.e. the chapter-split cases).")
    lines.append("")
    lines.append("Definitions: **empty** = 0 non-whitespace chars; "
                 f"**near-empty** = <{NEAR_EMPTY_CHARS} non-whitespace chars "
                 "(typical of scanned/image-only pages).")
    lines.append("")

    # ── part 1: formula sample ──
    lines.append("## 1. Formula-heavy page sample (20 pages)")
    lines.append("")
    lines.append("| # | book_id | pdf_idx | why | pypdf chars | pymupdf chars "
                 "| 4llm chars | '=' count pypdf/pymupdf/4llm |")
    lines.append("|---|---------|---------|-----|-------------|----------------|"
                 "------------|--------------------------------|")
    details = []
    for i, (bid, idx, why) in enumerate(picks, start=1):
        book = book_by_id[bid]
        pypdf_t, mupdf_t, llm_t = _extract_three(book, idx)
        eq = tuple(t.count("=") for t in (pypdf_t, mupdf_t, llm_t))
        lines.append(
            f"| {i} | {bid} | {idx} | {_ascii(why)} | {len(pypdf_t)} | "
            f"{len(mupdf_t)} | {len(llm_t)} | {eq[0]}/{eq[1]}/{eq[2]} |")
        details.append((bid, idx, why, pypdf_t, mupdf_t, llm_t))
        print(f"[CHECK] sample {i}/{len(picks)} {bid} p{idx}", flush=True)
    lines.append("")

    # qualitative snippet: worst '=' retention case
    worst = None
    for d in details:
        bid, idx, why, pt, mt, lt = d
        if pt.count("=") and mt.count("=") < pt.count("=") * 0.5:
            if worst is None or mt.count("=") < worst[5].count("="):
                worst = d
    lines.append("### Notes")
    lines.append("")
    lines.append("- pymupdf4llm was run with `_use_layout=False` (rag path); "
                 "the layout engine costs ~1-4 s/page and is impractical for "
                 "a 13.8k-page corpus pass.")
    lines.append("- pypdf is the extractor the existing index was built with; "
                 "PyMuPDF `get_text(sort=True)` is the page-store extractor; "
                 "pymupdf4llm emits markdown (headings, tables, LaTeX-ish "
                 "formula spans).")
    if worst:
        bid, idx, why, pt, mt, lt = worst
        lines.append(f"- Largest relative '=' loss pymupdf-vs-pypdf on "
                     f"{bid} pdf_idx={idx}: pypdf={pt.count('=')}, "
                     f"pymupdf={mt.count('=')}, 4llm={lt.count('=')}.")
    lines.append("")

    # ── part 2: per-book empty/near-empty ──
    lines.append("## 2. Per-book empty / near-empty page counts (all 76 PDFs)")
    lines.append("")
    lines.append("| book_id | pages | pypdf empty | pypdf near | pymupdf empty "
                 "| pymupdf near |")
    lines.append("|---------|-------|-------------|------------|----------------|"
                 "----------------|")
    tp = te = tn = me = mn = 0
    for book in sorted(books, key=lambda b: b["book_id"]):
        bid = book["book_id"]
        p = pypdf_stats.get(bid, {})
        m = mupdf_stats.get(bid, {})
        tp += p.get("pages", 0); te += p.get("empty", 0); tn += p.get("near_empty", 0)
        me += m.get("empty", 0); mn += m.get("near_empty", 0)
        flag = " **(scanned-heavy)**" if (p.get("empty", 0) + p.get("near_empty", 0)) > 10 else ""
        lines.append(
            f"| {bid} | {p.get('pages', m.get('pages', 0))} | "
            f"{p.get('empty', '-')} | {p.get('near_empty', '-')} | "
            f"{m.get('empty', '-')} | {m.get('near_empty', '-')} |{flag}")
    lines.append(f"| **TOTAL** | **{tp}** | **{te}** | **{tn}** | "
                 f"**{me}** | **{mn}** | |")
    lines.append("")
    lines.append(f"Corpus totals: pypdf empty={te}, near-empty={tn} "
                 f"({te+tn} problem pages); pymupdf empty={me}, "
                 f"near-empty={mn} ({me+mn} problem pages).")
    lines.append("")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[CHECK] wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
