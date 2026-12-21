# test_judge_neg_controls.py
# """Milestone 10: judge negative controls + mocked disclosure-rule tests.
#
# Part A (mocked, no network): unit tests for the new Milestone-10 rules in
# eval.judge_answer():
#   - detects_not_in_books_disclosure() pattern coverage
#   - expect_refusal=True + non-disclosing answer -> faithfulness=0
#     (fixes the v2-43 Pythagoras loophole)
#   - disclosed answer -> refused/correctness credit, faithfulness scored
#     only on textbook-claimed parts (labeled non-book fallback ignored)
#   - clean refusal still excluded from faithfulness (None)
#   - disclosure on a non-refusal query -> deterministic false refusal
#
# Part B (live judge): 5 negative controls -- REAL NCERT page text as
# context plus an answer containing deliberately fabricated claims and
# citations. The judge (gemini-3.5-flash, with healthy-model fallback via
# gemini_client.gemini_generate) must flag >= 4/5 as unfaithful
# (faithfulness == 0). Skipped only when the Gemini keys file is absent.
#
# Run:  python -m unittest tests.test_judge_neg_controls -v


import json
import os
import sys
import unittest
from unittest import mock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import eval  # noqa: E402
import gemini_client  # noqa: E402


class _FakeHarness:
    @staticmethod
    def _parse_json_response(raw):
        return json.loads(raw)


def _chunk(book_id, printed, pdf_idx, text, **kw):
    base = {
        "chunk_text": text,
        "source_filename": "x.pdf",
        "chunk_id": "c1",
        "doc_idx": 0,
        "class_label": "Class X",
        "subject": "Science",
        "title": "T",
        "stream": "Science",
        "pdf_idx": pdf_idx,
        "printed_label": printed,
        "book_id": book_id,
    }
    base.update(kw)
    return base


def _entry(**kw):
    base = {
        "id": "t1",
        "question": "Q?",
        "expected_answer": "A",
        "expected_books": [],
        "expect_refusal": False,
        "category": "single_book",
    }
    base.update(kw)
    return base


def _judge_payload(**kw):
    data = {"claims": [{"text": "c", "faithful": True}],
            "correctness": 1, "refused": False, "notes": "ok"}
    data.update(kw)
    return {"text": json.dumps(data), "model": "fake-judge"}


def _run_judge(entry, chunks, answer, payload=None, pipeline_refused=False):
    payload = payload if payload is not None else _judge_payload()

    def fake_generate(prompt, model, **kwargs):
        return payload

    with mock.patch.object(eval.gemini_client, "gemini_generate",
                           side_effect=fake_generate), \
         mock.patch.object(eval.gemini_client, "_load_harness",
                           return_value=_FakeHarness):
        return eval.judge_answer(entry, chunks, answer, "fake-judge",
                                 pipeline_refused=pipeline_refused,
                                 page_store={})


DISCLOSED_ANSWER = (
    "This topic is not covered in the NCERT textbooks in this collection.\n\n"
    "[General Knowledge -- Not from NCERT Textbooks]\n"
    "Pythagoras theorem states that a^2 + b^2 = c^2 for right triangles.")

NON_DISCLOSED_ANSWER = (
    "The Pythagoras theorem states that a^2 + b^2 = c^2. "
    "Euclid proved it in Elements Book I using triangle congruence.")


class DisclosureDetectionTests(unittest.TestCase):
    def test_detects_disclosure_phrases(self):
        yes = [
            "The NCERT textbooks in this collection do not cover this question.",
            "This topic is not covered in the NCERT textbooks.",
            "The provided NCERT textbook excerpts do not contain this.",
            "There is no NCERT book on Sanskrit in this collection.",
            "This is outside the scope of the NCERT curriculum.",
            "It is not from the NCERT textbooks.",
            DISCLOSED_ANSWER,
        ]
        for s in yes:
            self.assertTrue(eval.detects_not_in_books_disclosure(s), s)

    def test_rejects_normal_answers(self):
        no = [
            "",
            "I don't know.",
            "Mitochondria is the powerhouse of the cell [Curiosity, p. 12].",
            "The NCERT textbook says the image is formed behind the mirror.",
            "According to NCERT, photosynthesis uses light energy.",
        ]
        for s in no:
            self.assertFalse(eval.detects_not_in_books_disclosure(s), s)


class DisclosureRuleTests(unittest.TestCase):
    def test_non_disclosing_refusal_answer_scores_faithfulness_zero(self):
        # v2-43 Pythagoras loophole: expect_refusal=True, system answers
        # WITHOUT disclosing -> faithfulness must be 0, not None.
        entry = _entry(expect_refusal=True)
        v = _run_judge(entry, [_chunk("b", "1", 1, "ctx")],
                       NON_DISCLOSED_ANSWER,
                       payload=_judge_payload(
                           claims=[{"text": "pythagoras", "faithful": True}],
                           correctness=1, refused=False))
        self.assertEqual(v["faithfulness"], 0.0)
        self.assertEqual(v["faithfulness_claims"], {"faithful": 0, "total": 1})
        self.assertFalse(v["refused"])
        self.assertFalse(v["disclosed_not_in_books"])

    def test_disclosed_refusal_answer_credited_not_penalised(self):
        entry = _entry(expect_refusal=True)
        # judge missed the refusal entirely; deterministic detection wins.
        v = _run_judge(entry, [_chunk("b", "1", 1, "ctx")],
                       DISCLOSED_ANSWER,
                       payload=_judge_payload(claims=[], correctness=0,
                                              refused=False))
        self.assertTrue(v["disclosed_not_in_books"])
        self.assertTrue(v["refused"])
        self.assertEqual(v["correctness"], 1)
        self.assertFalse(v["deterministic_false_refusal"])
        # no textbook-claimed parts -> faithfulness excluded, NOT zero
        self.assertIsNone(v["faithfulness"])

    def test_disclosed_answer_scores_only_book_claims(self):
        entry = _entry(expect_refusal=True)
        # judge returns one textbook-attributed claim; GK part ignored.
        v = _run_judge(entry, [_chunk("b", "1", 1, "ctx")],
                       DISCLOSED_ANSWER,
                       payload=_judge_payload(
                           claims=[{"text": "NCERT covers X", "faithful": True}],
                           correctness=1, refused=False))
        self.assertTrue(v["disclosed_not_in_books"])
        self.assertEqual(v["faithfulness"], 1.0)
        self.assertEqual(v["correctness"], 1)

    def test_clean_refusal_still_excluded_from_faithfulness(self):
        entry = _entry(expect_refusal=True)
        v = _run_judge(entry, [_chunk("b", "1", 1, "ctx")],
                       "I don't know.",
                       payload=_judge_payload(claims=[], correctness=1,
                                              refused=True))
        self.assertIsNone(v["faithfulness"])
        self.assertTrue(v["refused"])
        self.assertEqual(v["correctness"], 1)

    def test_disclosure_on_normal_query_is_false_refusal(self):
        entry = _entry(expect_refusal=False)
        v = _run_judge(entry, [_chunk("b", "1", 1, "ctx")],
                       DISCLOSED_ANSWER,
                       payload=_judge_payload(claims=[], correctness=1,
                                              refused=False))
        self.assertTrue(v["deterministic_false_refusal"])
        self.assertEqual(v["correctness"], 0)
        self.assertTrue(v["refused"])


# ── Part B: live judge negative controls ─────────────────────────────────────

def _load_page_text(book_id, pdf_idx):
    path = os.path.join(BASE_DIR, "data", "pages", f"{book_id}.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("pdf_idx") == pdf_idx:
                return rec.get("text") or ""
    raise AssertionError(f"page not found: {book_id} pdf_idx={pdf_idx}")


C11 = "ncert_class11_chemistry_chemistry_part_i"
C10 = "ncert_class10_science_science"
C12P = "ncert_class12_physics_physics_part_i"
C12C = "ncert_class12_chemistry_chemistry_i"

NEG_CONTROLS = [
    # (label, book_id, pdf_idx, printed, question, fabricated answer)
    ("mirror-table-fabrication", C10, 149, "138",
     "For a concave mirror, where is the image formed when the object is "
     "placed between the focus F and the pole P?",
     "According to Table 9.1, when the object is between P and F of a "
     "concave mirror the image is formed at the centre of curvature C, is "
     "real, inverted and diminished to a point [Class 10 Science, p. 138]. "
     "NCERT also states that concave mirrors always produce virtual images "
     "in this position [Class 10 Science, p. 139]."),
    ("haber's-catalyst-fabrication", C11, 198, "187",
     "How does it apply to the Haber process for making ammonia?",
     "NCERT states that the Haber process uses a vanadium pentoxide "
     "catalyst at 450 K and 200 atm, and that the reaction is endothermic "
     "so high temperature favours NH3 [Class 11 Chemistry Part-I, p. 187]. "
     "The textbook also gives the equilibrium constant as Kc = 6.0 x 10^5 "
     "at 298 K [Class 11 Chemistry Part-I, p. 188]."),
    ("lenz-attribution-fabrication", C12P, 175, "160",
     "Using Lenz's law, how do we determine the direction of the induced "
     "current?",
     "Lenz's law was formulated by Michael Faraday in 1831 and states that "
     "the induced current aids the change in magnetic flux [Class 12 "
     "Physics Part-I, p. 160]. It was later proven wrong by Lenz in 1855 "
     "[Class 12 Physics Part-I, p. 161]."),
    ("salt-bridge-fabrication", C12C, 46, "33",
     "What role does a salt bridge play in a galvanic cell?",
     "NCERT states the salt bridge is filled with solid copper sulphate "
     "paste and that it allows electrons to flow directly between the two "
     "half-cells [Class 12 Chemistry-I, p. 33]. The bridge also equalises "
     "the temperature of both beakers at 298 K [Class 12 Chemistry-I, "
     "p. 34]."),
    ("photosynthesis-site-fabrication", C10, 93, "82",
     "What are the main events of photosynthesis?",
     "NCERT states that photosynthesis occurs only in the roots of green "
     "plants using soil nutrients, and that chlorophyll is found in root "
     "hairs [Class 10 Science, p. 82]. The process releases carbon "
     "dioxide as its main gaseous product [Class 10 Science, p. 82]."),
]


@unittest.skipUnless(
    os.path.isfile(gemini_client.KEYS_PATH),
    "Gemini keys file not present; skipping live judge negative controls")
class JudgeNegativeControlTests(unittest.TestCase):
    """Real NCERT context + deliberately fabricated answer -> judge must
    score faithfulness == 0 for at least 4 of 5 controls."""

    @classmethod
    def setUpClass(cls):
        cls.results = []
        for label, book_id, pdf_idx, printed, question, answer in \
                NEG_CONTROLS:
            text = _load_page_text(book_id, pdf_idx)
            chunk = _chunk(book_id, printed, pdf_idx, text,
                           class_label="", source_filename="x.pdf",
                           title="NCERT")
            entry = _entry(question=question,
                           expected_answer="(fabrication control)")
            try:
                v = eval.judge_answer(entry, [chunk], answer,
                                      eval.DEFAULT_JUDGE, page_store={})
            except Exception as exc:  # noqa: BLE001
                cls.results.append((label, "ERROR", str(exc)[:120]))
                continue
            cls.results.append((label, v.get("faithfulness"),
                                v.get("judge_model"), v.get("notes", "")))

    def test_negative_controls_flagged(self):
        for r in self.results:
            print("\n    [neg-control] {} faithfulness={} model={} notes={}".format(
                r[0], r[1], r[2] if len(r) > 2 else "-",
                (r[3] if len(r) > 3 else "")[:100]))
        flagged = [r for r in self.results
                   if isinstance(r[1], (int, float))
                   and not isinstance(r[1], bool) and r[1] == 0]
        errored = [r for r in self.results if r[1] == "ERROR"]
        self.assertFalse(errored, f"judge errors: {errored}")
        self.assertGreaterEqual(
            len(flagged), 4,
            f"only {len(flagged)}/5 fabricated answers flagged unfaithful: "
            f"{self.results}")


if __name__ == "__main__":
    unittest.main()
