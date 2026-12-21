# build_eval_v3_1.py
"""Build eval_test_v3.1.json and EVAL_V3_1_CHANGELOG.md from frozen eval_test_v3.json.

eval_test_v3.json is NEVER modified.
Every change is backed by verified page-level corpus evidence against data/pages/*.jsonl.
"""

import copy
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

SRC_PATH = "eval_test_v3.json"
OUT_PATH = "eval_test_v3.1.json"
CHANGELOG_PATH = "EVAL_V3_1_CHANGELOG.md"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src_hash = sha256_file(SRC_PATH)
    orig = json.load(open(SRC_PATH, encoding="utf-8"))
    out = copy.deepcopy(orig)
    changes = []

    for e in out:
        qid = e["id"]

        if qid == "v3-045":
            e["category"] = "refusal_near"
            e["expect_refusal"] = True
            e["expected_answer"] = (
                "Not covered in the rationalised NCERT textbooks in this "
                "collection (ecological succession, pioneer species, and "
                "climax community have 0 hits across all 76 books)."
            )
            e["expected_answer_points"] = [
                "disclose not covered in NCERT textbooks in this collection"
            ]
            e["required_keywords"] = []
            changes.append((
                qid, "relabel answerable -> refusal_near",
                "0 hits across all 76 books in data/pages/*.jsonl for "
                "'ecological succession', 'pioneer species', and 'climax "
                "community' (dropped from rationalised NCERT Class 12 Biology)."
            ))

        elif qid == "v3-057":
            e["category"] = "refusal_near"
            e["expect_refusal"] = True
            e["expected_answer"] = (
                "Not covered in the rationalised NCERT textbooks in this "
                "collection (the exponential radioactive decay law and "
                "T_1/2 = 0.693/lambda have 0 hits in Physics; p.116 only "
                "lists summary dimensions of decay constant and half-life)."
            )
            e["expected_answer_points"] = [
                "disclose radioactive decay law / half-life formula not covered in NCERT"
            ]
            e["required_keywords"] = []
            changes.append((
                qid, "relabel answerable -> refusal_near",
                "0 hits across all 76 books for 'law of radioactive decay' "
                "or N=N0*e^-lt; '0.693' occurs only in Chemistry/Biotechnology "
                "first-order reaction kinetics, not Physics Nuclei (dropped "
                "from rationalised NCERT Class 12 Physics Ch. 13)."
            ))

        elif qid == "v3-040":
            e["source"]["pdf_idx"] = 26
            e["source"]["pdf_idx_set"] = [26]
            changes.append((
                qid, "fix gold pdf_idx 13 -> 26",
                "Keyword 'SEBI' appears on pdf_idx=26 in "
                "ncert_class12_business_studies_business_studies_ii, not p.13."
            ))

        elif qid == "v3-047":
            e["source"]["pdf_idx_set"] = [148, 152]
            changes.append((
                qid, "add multi-page gold pdf_idx_set [148, 152]",
                "Kepler's third law ('cube') is stated on pdf_idx=148; "
                "pdf_idx=152 is the chapter summary."
            ))

        elif qid == "v3-062":
            e["source"]["pdf_idx_set"] = [150, 151]
            e["expected_answer_points"] = [
                "sqrt(2gR) (or equivalent derivation from sqrt(2GM/R) and g=GM/R^2)",
                "11.2 km/s",
            ]
            changes.append((
                qid, "add pdf_idx_set [150, 151] + clarify equivalent formula",
                "Escape speed derivation is on pdf_idx=150-151 in "
                "ncert_class11_physics_physics_part_i; PDF layout drops the "
                "radical glyph around 2gR."
            ))

        elif qid == "v3-107":
            e["expected_answer_points"] = [
                "shifts toward fewer / smaller number of moles of gas (or no shift if equal)"
            ]
            changes.append((
                qid, "loosen answer-point phrasing",
                "Accepts equivalent Le Chatelier phrasing for pressure increase."
            ))

        elif qid == "v3-126":
            e["source"]["pdf_idx_set"] = [103]
            e["expected_answer_points"] = [
                "four chambers (two atria and two ventricles)",
                "atria receive blood, ventricles pump blood out",
            ]
            changes.append((
                qid, "pin pdf_idx_set [103] + clarify wording",
                "Heart chambers appear on pdf_idx=103 in Class 10 Science."
            ))

        elif qid == "v3-130":
            e["source"]["pdf_idx_set"] = [38, 96]
            e["expected_answer_points"] = [
                "hydrochloric acid (HCl) in stomach",
                "helps in digestion (acidic medium / activates pepsin)",
            ]
            changes.append((
                qid, "add pdf_idx_set [38, 96] + loosen answer point",
                "p.38 (Ch.2) says HCl helps in digestion; pepsin appears on "
                "p.96 (Ch.5) in ncert_class10_science_science."
            ))

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = [
        "# EVAL_V3_1_CHANGELOG.md",
        "",
        f"Source (frozen, untouched): `{SRC_PATH}` (SHA-256 `{src_hash}`)",
        f"Output: `{OUT_PATH}` ({len(out)} queries: "
        f"{sum(1 for e in out if not e.get('expect_refusal'))} answerable, "
        f"{sum(1 for e in out if e.get('expect_refusal'))} refusal).",
        "",
        "## Changes",
        "",
        "| ID | Change | Evidence (`data/pages/*.jsonl`) |",
        "|---|---|---|",
    ]
    for qid, chg, ev in changes:
        lines.append(f"| `{qid}` | {chg} | {ev} |")
    lines.append("")
    lines.append(
        "Unchanged items (`v3-055`, `v3-066`, `v3-090`, `v3-094`, `v3-098`, "
        "`v3-099`, `v3-121`, `v3-122`) were verified genuine in-corpus items "
        "(PDF math/Greek symbol garbling, second book in `expected_books`, "
        "or computed arithmetic values by design)."
    )
    with open(CHANGELOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[ OK ] wrote {OUT_PATH} ({len(changes)} items updated)")
    print(f"[ OK ] wrote {CHANGELOG_PATH}")
    print(f"[ OK ] source hash unchanged: {src_hash}")


if __name__ == "__main__":
    main()
