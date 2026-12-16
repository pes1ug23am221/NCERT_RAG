# test_eval_v2.py
"""Milestone 6 unit tests for the fixed eval judge (stdlib unittest,
fully mocked -- no network, no Gemini keys, no indices, no d:/abc writes).

Proves:
  1. judge_answer() passes the EXACT full generator context to the judge
     (no [:1200] clipping) at temperature=0.0.
  2. Deterministic false-refusal rule: should_refuse=False +
     refused_pipeline=True -> correctness=0 with no LLM override, and the
     answer is excluded from faithfulness.
  3. Deterministic citation check: every '[Book, p. N]' must match a
     retrieved chunk or the page store.
  4. Deterministic required_keywords check (case-insensitive regex).
  5. Claim-level faithfulness is the fraction of faithful atomic claims.
  6. Wilson 95% CI math.

Run:  python -m unittest tests.test_eval_v2 -v
"""

import json
import os
import sys
import unittest
from unittest import mock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import eval  # noqa: E402


class _FakeHarness:
    @staticmethod
    def _parse_json_response(raw):
        return json.loads(raw)


def _chunk(**kw):
    base = {
        "chunk_text": "Mitochondria is the powerhouse of the cell.",
        "source_filename": "Class_07_Science_Curiosity.pdf",
        "chunk_id": "c1",
        "doc_idx": 0,
        "class_label": "Class 7",
        "subject": "Science",
        "title": "Curiosity",
        "stream": "Science",
        "pdf_idx": 11,
        "printed_label": "12",
        "book_id": "ncert_class07_science_curiosity",
    }
    base.update(kw)
    return base


def _entry(**kw):
    base = {
        "id": "t1",
        "question": "What is the powerhouse of the cell?",
        "expected_answer": "Mitochondria",
        "expected_books": ["ncert_class07_science_curiosity"],
        "expect_refusal": False,
        "category": "single_book",
    }
    base.update(kw)
    return base


def _judge_payload(**kw):
    data = {"claims": [{"text": "Mitochondria is the powerhouse.",
                        "faithful": True}],
            "correctness": 1, "refused": False,
            "notes": "ok"}
    data.update(kw)
    return {"text": json.dumps(data), "model": "fake-judge"}


class JudgeAnswerTests(unittest.TestCase):
    def _run_judge(self, entry, chunks, answer, payload=None,
                   pipeline_refused=False, page_store=None,
                   captured=None):
        payload = payload if payload is not None else _judge_payload()

        def fake_generate(prompt, model, **kwargs):
            if captured is not None:
                captured["prompt"] = prompt
                captured["kwargs"] = kwargs
            return payload

        with mock.patch.object(eval.gemini_client, "gemini_generate",
                               side_effect=fake_generate), \
             mock.patch.object(eval.gemini_client, "_load_harness",
                               return_value=_FakeHarness):
            return eval.judge_answer(
                entry, chunks, answer, "fake-judge",
                pipeline_refused=pipeline_refused,
                page_store={} if page_store is None else page_store)

    # 1. full context, no clipping, temperature=0.0 ---------------------
    def test_no_context_clipping(self):
        long_text = ("Mitochondria detail. " * 200)  # ~4400 chars >> 1200
        chunk = _chunk(chunk_text=long_text)
        captured = {}
        self._run_judge(_entry(), [chunk], "Mitochondria [Curiosity, p. 12].",
                        captured=captured)
        prompt = captured["prompt"]
        self.assertIn(long_text, prompt)          # full text, not clipped
        self.assertIn("Source: [Class 7 Curiosity, p. 12]", prompt)
        self.assertEqual(captured["kwargs"].get("temperature"), 0.0)

    # 2. deterministic false-refusal ------------------------------------
    def test_false_refusal_pipeline(self):
        v = self._run_judge(
            _entry(), [_chunk()], "I don't know.",
            payload=_judge_payload(correctness=1, refused=True,
                                   claims=[]),
            pipeline_refused=True)
        self.assertEqual(v["correctness"], 0)      # no LLM override
        self.assertTrue(v["deterministic_false_refusal"])
        self.assertTrue(v["refused"])
        self.assertIsNone(v["faithfulness"])       # excluded from mean
        self.assertIsNone(v["faithfulness_claims"])

    def test_false_refusal_judge_detected(self):
        # pipeline did not refuse, but the judge flags a refusal on a
        # non-refusal query -> still deterministic correctness=0.
        v = self._run_judge(
            _entry(), [_chunk()], "The books do not cover this.",
            payload=_judge_payload(correctness=1, refused=True,
                                   claims=[]),
            pipeline_refused=False)
        self.assertEqual(v["correctness"], 0)
        self.assertTrue(v["deterministic_false_refusal"])

    def test_expected_refusal_not_overridden(self):
        v = self._run_judge(
            _entry(expect_refusal=True, expected_books=[]),
            [_chunk()], "The NCERT textbooks do not cover this.",
            payload=_judge_payload(correctness=1, refused=True,
                                   claims=[]),
            pipeline_refused=True)
        self.assertFalse(v["deterministic_false_refusal"])
        self.assertEqual(v["correctness"], 1)      # judge value kept

    # 3. citation check --------------------------------------------------
    def test_citation_check_retrieved(self):
        answer = ("Mitochondria is the powerhouse of the cell "
                  "[Curiosity, p. 12].")
        v = self._run_judge(_entry(), [_chunk()], answer)
        cc = v["citation_check"]
        self.assertEqual(cc["n_citations"], 1)
        self.assertEqual(cc["n_valid"], 1)
        self.assertTrue(cc["citation_ok"])
        self.assertEqual(cc["citations"][0]["matched_in"], "retrieved")

    def test_citation_check_bad_page_and_book(self):
        answer = ("Fact one [Curiosity, p. 99]. "
                  "Fact two [Fake Book, p. 12].")
        v = self._run_judge(_entry(), [_chunk()], answer)
        cc = v["citation_check"]
        self.assertEqual(cc["n_citations"], 2)
        self.assertEqual(cc["n_valid"], 0)
        self.assertFalse(cc["citation_ok"])

    def test_citation_check_page_store_fallback(self):
        store = {"ncert_class07_science_curiosity": {
            "names": ["Curiosity", "Class 7 Science Curiosity"],
            "pages": {"77", "78"}}}
        answer = "See [Curiosity, p. 77] for details."
        v = self._run_judge(_entry(), [_chunk()], answer,
                            page_store=store)
        cc = v["citation_check"]
        self.assertTrue(cc["citation_ok"])
        self.assertEqual(cc["citations"][0]["matched_in"], "page_store")

    # 4. required keywords ----------------------------------------------
    def test_required_keywords(self):
        entry = _entry(required_keywords=["mitochondria", r"power\s*house"])
        v = self._run_judge(entry, [_chunk()],
                            "The mitochondria is the powerhouse.")
        kc = v["keyword_check"]
        self.assertTrue(kc["keywords_ok"])
        self.assertEqual(kc["missing"], [])

    def test_required_keywords_missing(self):
        entry = _entry(required_keywords=["ribosome"])
        v = self._run_judge(entry, [_chunk()],
                            "The mitochondria is the powerhouse.")
        kc = v["keyword_check"]
        self.assertFalse(kc["keywords_ok"])
        self.assertEqual(kc["missing"], ["ribosome"])

    def test_no_required_keywords(self):
        v = self._run_judge(_entry(), [_chunk()], "An answer.")
        self.assertIsNone(v["keyword_check"]["keywords_ok"])

    # 5. claim-level faithfulness ----------------------------------------
    def test_claim_level_faithfulness(self):
        payload = _judge_payload(claims=[
            {"text": "a", "faithful": True},
            {"text": "b", "faithful": True},
            {"text": "c", "faithful": False},
        ])
        v = self._run_judge(_entry(), [_chunk()], "Some answer.",
                            payload=payload)
        self.assertAlmostEqual(v["faithfulness"], 2.0 / 3.0)
        self.assertEqual(v["faithfulness_claims"],
                         {"faithful": 2, "total": 3})

    def test_faithfulness_scalar_fallback(self):
        payload = _judge_payload(claims=[], faithfulness=1)
        v = self._run_judge(_entry(), [_chunk()], "Some answer.",
                            payload=payload)
        self.assertEqual(v["faithfulness"], 1)
        self.assertEqual(v["faithfulness_claims"],
                         {"faithful": 1, "total": 1})


class WilsonCITests(unittest.TestCase):
    def test_wilson_ci_known_value(self):
        # n=10, k=5 -> Wilson 95% CI ~= (0.2366, 0.7634)
        lo, hi = eval.wilson_ci(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)

    def test_wilson_ci_bounds(self):
        lo, hi = eval.wilson_ci(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertLess(hi, 0.5)
        lo, hi = eval.wilson_ci(10, 10)
        self.assertGreater(lo, 0.5)   # Wilson LB for 10/10 ~= 0.72
        self.assertEqual(hi, 1.0)

    def test_wilson_ci_empty(self):
        self.assertEqual(eval.wilson_ci(0, 0), (None, None))

    def test_ci_for_binary(self):
        ci = eval._ci_for_binary([True, True, False])
        self.assertIsNotNone(ci)
        self.assertEqual(len(ci), 2)
        self.assertLessEqual(ci[0], ci[1])
        self.assertIsNone(eval._ci_for_binary([None, None]))


if __name__ == "__main__":
    unittest.main()
