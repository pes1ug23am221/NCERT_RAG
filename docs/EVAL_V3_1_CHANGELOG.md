# EVAL_V3_1_CHANGELOG.md

Source (frozen, untouched): `eval_test_v3.json` (SHA-256 `21619b86fd0f7728797af1f283d0eccf85b51c0494534f5fc2e29dae5edce66a`)
Output: `eval_test_v3.1.json` (150 queries: 128 answerable, 22 refusal).

## Changes

| ID | Change | Evidence (`data/pages/*.jsonl`) |
|---|---|---|
| `v3-040` | fix gold pdf_idx 13 -> 26 | Keyword 'SEBI' appears on pdf_idx=26 in ncert_class12_business_studies_business_studies_ii, not p.13. |
| `v3-045` | relabel answerable -> refusal_near | 0 hits across all 76 books in data/pages/*.jsonl for 'ecological succession', 'pioneer species', and 'climax community' (dropped from rationalised NCERT Class 12 Biology). |
| `v3-047` | add multi-page gold pdf_idx_set [148, 152] | Kepler's third law ('cube') is stated on pdf_idx=148; pdf_idx=152 is the chapter summary. |
| `v3-057` | relabel answerable -> refusal_near | 0 hits across all 76 books for 'law of radioactive decay' or N=N0*e^-lt; '0.693' occurs only in Chemistry/Biotechnology first-order reaction kinetics, not Physics Nuclei (dropped from rationalised NCERT Class 12 Physics Ch. 13). |
| `v3-062` | add pdf_idx_set [150, 151] + clarify equivalent formula | Escape speed derivation is on pdf_idx=150-151 in ncert_class11_physics_physics_part_i; PDF layout drops the radical glyph around 2gR. |
| `v3-107` | loosen answer-point phrasing | Accepts equivalent Le Chatelier phrasing for pressure increase. |
| `v3-126` | pin pdf_idx_set [103] + clarify wording | Heart chambers appear on pdf_idx=103 in Class 10 Science. |
| `v3-130` | add pdf_idx_set [38, 96] + loosen answer point | p.38 (Ch.2) says HCl helps in digestion; pepsin appears on p.96 (Ch.5) in ncert_class10_science_science. |

Unchanged items (`v3-055`, `v3-066`, `v3-090`, `v3-094`, `v3-098`, `v3-099`, `v3-121`, `v3-122`) were verified genuine in-corpus items (PDF math/Greek symbol garbling, second book in `expected_books`, or computed arithmetic values by design).
