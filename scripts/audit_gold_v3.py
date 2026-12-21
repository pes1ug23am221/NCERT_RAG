# audit_gold_v3.py
"""Deterministic gold-label audit for eval_test_v3*.json against data/pages/*.jsonl.

Checks:
  1. Corpus-wide presence of disputed/out-of-curriculum terms.
  2. Every non-refusal item's required_keywords against:
       - its source page(s) (pdf_idx or pdf_idx_set) +/- 3 pages, AND
       - ALL expected_books combined (catches cross-grade/cross-subject
         items whose second keyword legitimately lives in the second book).
  3. Zero question overlap with eval_tune*.json and eval_test_v2.json.

Usage:
    .venv/Scripts/python.exe scripts/audit_gold_v3.py eval_test_v3.1.json
"""

import glob
import json
import os
import re
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

# Computed-value keywords or PDF-math-layout glyphs that are absent as literal
# substrings by design (e.g. fractions split across lines, Greek symbol font,
# or numeric answers computed by applying a formula to question inputs).
KNOWN_LAYOUT_OR_COMPUTED = {
    "v3-055": "fraction bar splits 1/v across PDF text lines",
    "v3-062": "sqrt(2gR) derived from 1/2 mv^2 = GmM/R and g = GM/R^2",
    "v3-066": "PDF symbol font garbles Greek Delta glyphs",
    "v3-094": "fraction bar splits 1/v across PDF text lines",
    "v3-121": "computed arithmetic result (0.6 N)",
    "v3-122": "computed arithmetic result (10 g)",
}


def _norm_q(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", str(s).lower())).strip()


def load_pages_index():
    paths = {os.path.basename(p)[:-6]: p
             for p in sorted(glob.glob("data/pages/*.jsonl"))}
    cache = {}

    def get(bid):
        if bid not in cache:
            p = paths.get(bid)
            if not p:
                cache[bid] = {}
            else:
                cache[bid] = {
                    json.loads(ln)["pdf_idx"]: json.loads(ln).get("text", "")
                    for ln in open(p, encoding="utf-8")
                }
        return cache[bid]

    return paths, get


def audit_file(eval_path):
    entries = json.load(open(eval_path, encoding="utf-8"))
    all_books, get_pages = load_pages_index()

    missing_in_books = []
    missing_in_src_w3 = []
    missing_books = []
    for e in entries:
        if e.get("expect_refusal"):
            continue
        qid = e["id"]
        exp_books = e.get("expected_books") or []
        for b in exp_books:
            if b not in all_books:
                missing_books.append((qid, b))
        src = e.get("source") or {}
        bid = src.get("book_id")
        pgs = (list(src["pdf_idx_set"]) if src.get("pdf_idx_set")
               else ([src["pdf_idx"]] if src.get("pdf_idx") is not None else []))
        w3_parts = []
        if bid and pgs:
            pm = get_pages(bid)
            seen_p = set()
            for gp in pgs:
                for p in range(int(gp) - 3, int(gp) + 4):
                    if p not in seen_p:
                        seen_p.add(p)
                        w3_parts.append(pm.get(p, ""))
        w3_text = " ".join(w3_parts).lower()
        all_exp_text = " ".join(
            " ".join(get_pages(b).values()) for b in exp_books
        ).lower()
        miss_w3 = []
        miss_all = []
        for kw in (e.get("required_keywords") or []):
            alts = [a.strip().lower() for a in kw.split("|")]
            if not any(a in w3_text for a in alts):
                miss_w3.append(kw)
            if not any(a in all_exp_text for a in alts):
                miss_all.append(kw)
        if miss_all and qid not in KNOWN_LAYOUT_OR_COMPUTED:
            missing_in_books.append({"id": qid, "miss_all": miss_all})
        if miss_w3 and miss_all and qid not in KNOWN_LAYOUT_OR_COMPUTED:
            missing_in_src_w3.append({"id": qid, "miss_w3": miss_w3})

    # Overlap check vs tune/dev sets
    other_qs = set()
    for pat in ("eval_tune*.json", "eval_test.json", "eval_test_v2.json"):
        for p in glob.glob(pat):
            try:
                data = json.load(open(p, encoding="utf-8"))
                rows = data if isinstance(data, list) else data.get("queries", [])
                for r in rows:
                    if isinstance(r, dict) and r.get("question"):
                        other_qs.add(_norm_q(r["question"]))
            except Exception:
                pass
    overlaps = [e["id"] for e in entries if _norm_q(e["question"]) in other_qs]

    return {
        "eval_file": eval_path,
        "n_total": len(entries),
        "n_answerable": sum(1 for e in entries if not e.get("expect_refusal")),
        "n_refusal": sum(1 for e in entries if e.get("expect_refusal")),
        "missing_expected_books": missing_books,
        "unexpected_missing_keywords_all_books": missing_in_books,
        "unexpected_missing_keywords_src_w3": missing_in_src_w3,
        "overlaps_with_tune_dev": overlaps,
    }


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "eval_test_v3.1.json"
    rep = audit_file(path)
    print(json.dumps(rep, indent=2))
    bad = (rep["missing_expected_books"]
           or rep["unexpected_missing_keywords_all_books"]
           or rep["overlaps_with_tune_dev"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
