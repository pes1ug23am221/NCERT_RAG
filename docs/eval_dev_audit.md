# eval_dev_audit.md — Milestone 10 Dev-Set Audit

Hand audit of every `0/0/0` query in `eval_test_v2.json` (queries that
scored correctness=0 with no credit in all three M9 runs:
`baseline_v2`, `m3_reranked`, `v2_agentic`). Gold pages were verified
against `data/pages/<book_id>.jsonl`. `eval_test_v2.json` is now frozen
as the dev set; `eval_test_v3.json` (M12 sealed set) is untouched.

## Changes made

### v2-01 (higher_from_lower_profile) — salt bridge
- **Finding:** gold `expected_books` listed only
  `ncert_class11_chemistry_chemistry_part_ii` (pdf_idx 25, printed 250 —
  Daniell cell + salt bridge construction). The *role/necessity*
  discussion (half-cells, charge separation, internal connection) lives
  in `ncert_class12_chemistry_chemistry_i` pp. 33–34 (pdf_idx 46–47),
  which all three runs actually retrieved. Gold was too narrow on book
  coverage.
- **Fix:** added `ncert_class12_chemistry_chemistry_i` to
  `expected_books`; rewrote `expected_answer_points` to match what NCERT
  states (internal connection of the two electrolytes, electric contact
  without mixing, prevention of charge build-up). Source page unchanged
  (pdf_idx 25 is a valid salt-bridge page).

### v2-03 (cross_grade) — photosynthesis Class 10 vs Class 11
- **Finding:** gold is substantively correct (Class 10 Science pdf_idx
  93 covers the basic process; Class 11 Biology covers chloroplasts /
  light-dark reactions / Calvin cycle). Judge failed answers that could
  not retrieve the Class 10 book — a pipeline/retrieval gap, not a gold
  defect. Points reworded slightly to be level-explicit so partial
  answers naming both levels are not penalised for phrasing.
- **Fix:** clarified `expected_answer_points` wording only;
  `required_keywords` unchanged.

### v2-04 (cross_grade) — thumb rule -> Biot-Savart
- **Finding:** gold correct (Class 10 right-hand thumb rule; Class 12
  Biot-Savart law, B = mu0 I/(2 pi r) on pdf_idx 129). Judge required an
  explicit *derivation linking* the two levels; NCERT never makes that
  link, so demanding it was overly narrow.
- **Fix:** added a third expected point stating that describing the two
  levels separately is acceptable and an explicit linking derivation is
  not required.

### v2-05 (cross_grade) — aldehyde/ketone nomenclature
- **Finding:** same pattern as v2-04 — gold correct (Class 10
  functional groups; Class 12 Chemistry-II pdf_idx 83 IUPAC naming),
  judge penalised answers that gave correct nomenclature without an
  explicit Class-10-to-Class-12 derivation NCERT does not contain.
- **Fix:** clarified points; explicitly allows common names
  (e.g. acetone) alongside IUPAC suffixes.

### v2-10 (multi_turn) — Haber process conditions
- **Finding:** gold verified against pdf_idx 198–199 (printed 187–188):
  NCERT states low temperature favours NH3 yield (exothermic),
  increasing pressure improves yield (fewer gas moles), and the iron
  catalyst speeds attainment without shifting equilibrium. Gold was
  correct but phrased as one compound point; the agentic answer cited
  only the "mild temperature/pressure, economic" sentence and was
  genuinely incomplete — partially a real miss.
- **Fix:** split into three atomic points matching the three NCERT
  statements so each is independently creditable.

### v2-13 (multi_turn) — Lenz's law direction
- **Finding:** gold correct (pdf_idx 175, section "6.5 LENZ'S LAW AND
  CONSERVATION OF ENERGY"), but `expected_answer_points` required
  "conservation of energy" coverage that the section title implies but
  the body does not belabour; every run's answer explained the
  direction rule correctly and was scored 0.
- **Fix:** replaced the conservation-of-energy point with the
  operational rule (Lenz's law + right-hand rule sense, negative sign
  in Faraday's law). `required_keywords` unchanged (`Lenz`, `oppose`).

### v2-32 (figure_dependent) — concave mirror, object between F and P
- **Finding:** Table 9.1 (pdf_idx 149) row "Between P and F" gives
  position "Behind the mirror" and nature "Virtual and erect" (image
  Enlarged). The question asks *where* the image is formed; gold
  required all of virtual/erect/enlarged as hard `required_keywords`,
  which was overly narrow for a position question.
- **Fix:** `expected_answer_points` now mirrors the table row
  ("behind the mirror" + "virtual and erect (enlarged)");
  `required_keywords` relaxed to `["behind the mirror", "virtual"]`.

### v2-33 (arithmetic) — mirror formula computation
- **Finding:** gold correct — the mirror formula and Cartesian sign
  convention are on pdf_idx 154 and the computation u=-20, f=-10 ->
  v=-20 is derivable. The 0/0/0 here is a **pipeline false-refusal**
  (all runs declined, claiming the numerical example is absent), not a
  gold-label problem. This is exactly the failure mode M11's
  grounded-arithmetic fix targets.
- **Fix:** none to gold labels; documented as pipeline issue.

### v2-38 (cross_subject) — WHERE / GROUP BY / HAVING
- **Finding:** gold content correct, but `expected_books` listed only
  `ncert_class12_informatics_practices_informatics_practices` while the
  Class 12 Computer Science book covers the same SQL clauses
  (pdf_idx ~160–179). Retrieval legitimately surfaced the CS book and
  was scored Hit@5=0 — overly narrow book coverage.
- **Fix:** added `ncert_class12_computer_science_computer_science` to
  `expected_books`; clarified the three clause points (WHERE filters
  rows pre-grouping, GROUP BY enables aggregates per group, HAVING
  filters groups post-aggregation).

## Faraday's-law note (v2-12 / v2-40)

Both entries already accept either phrasing — "emf equals negative rate
of change of magnetic flux" (v2-12) and "emf proportional to rate of
change of magnetic flux" (v2-40, Hinglish) — and `required_keywords`
are minimal (`Faraday`/`flux`). No change needed; the audit confirms
both induction formulations and electrolysis-adjacent wording are not
forced by the gold labels.

## Post-audit status

- `eval_test_v2.json`: 47 entries, ids/categories/`expect_refusal`
  unchanged; only `expected_books`, `expected_answer_points` and (for
  v2-32) `required_keywords` edited. Frozen as the dev set.
- `eval_test_v3.json`: present but **untracked** (M12 deliverable);
  not read, modified, or committed in this milestone.
