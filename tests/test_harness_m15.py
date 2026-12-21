# test_harness_m15.py
"""Milestone 15 unit tests (stdlib unittest, fully mocked).

Covers:
  1. Judge JSON repair (fenced, truncated, regex fallback).
  2. Judge retry on unparseable / non-STOP finishReason.
  3. Judge pinning: pin_model=True passed to gemini_client.gemini_generate
     and gemini_client._gemini_generate_once never tries another model.
  4. History injection in rag mode via run_eval().
  5. Windowed Page Hit (+/-1 and +/-3) and multi-page pdf_idx_set.
  6. Truncation tracking + non-zero summary truncation_rate.
  7. generate_answer_with_fallback_meta retries once on MAX_TOKENS.

Run:  .venv/Scripts/python.exe -m unittest tests.test_harness_m15 -v
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import eval as eval_mod  # noqa: E402
import gemini_client  # noqa: E402
import rag_pipeline  # noqa: E402
from tests.test_agent_m4a import FakeHarness, FakeLimiter, FakePool  # noqa: E402


class TestJudgeHardening(unittest.TestCase):
    def setUp(self):
        self.sleep_p = mock.patch("time.sleep")
        self.sleep_p.start()

    def tearDown(self):
        self.sleep_p.stop()

    def test_parse_judge_json_repairs_truncated_or_fenced(self):
        with mock.patch.object(gemini_client, "_load_harness") as lh:
            lh.return_value._parse_json_response.side_effect = ValueError("bad")
            # Truncated JSON missing closing brace
            d1 = eval_mod._parse_judge_json(
                '{"claims": [{"text": "a", "faithful": true}], "correctness": 1, "refused": false')
            self.assertEqual(d1.get("correctness"), 1)
            # Completely mangled string with key/value fragments
            d2 = eval_mod._parse_judge_json(
                'blah "correctness": 0, "refused": false, "notes": "unterminated')
            self.assertEqual(d2.get("correctness"), 0)
            self.assertIs(d2.get("refused"), False)

    def test_judge_retries_on_parse_error_and_pins_model(self):
        calls = []

        def fake_gen(prompt, model, **kw):
            calls.append((model, kw))
            if len(calls) == 1:
                return {"text": "not json at all", "model": model,
                        "tokens": 10, "finish_reason": "STOP"}
            return {"text": json.dumps({
                "claims": [{"text": "V = IR", "faithful": True}],
                "correctness": 1, "refused": False, "notes": "ok"}),
                "model": model, "tokens": 20, "finish_reason": "STOP"}

        entry = {"id": "t1", "question": "What is Ohm's law?",
                 "expected_answer_points": ["V = IR"], "expect_refusal": False}
        chunks = [{"chunk_text": "V = IR", "title": "Science", "printed_label": "1"}]
        with mock.patch.object(gemini_client, "gemini_generate", side_effect=fake_gen), \
             mock.patch.object(gemini_client, "_load_harness") as lh:
            lh.return_value._parse_json_response.side_effect = lambda s: json.loads(s)
            v = eval_mod.judge_answer(entry, chunks, "V = IR [Science, p. 1].",
                                      "gemini-3.1-flash-lite", pin_judge=True)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(kw.get("pin_model") is True for _, kw in calls))
        self.assertEqual(v["correctness"], 1)
        self.assertEqual(v["faithfulness"], 1.0)
        self.assertEqual(v["judge_model"], "gemini-3.1-flash-lite")

    def test_gemini_client_pin_model_never_fails_over(self):
        old_h, old_p = gemini_client._harness, gemini_client._pool
        gemini_client._harness = FakeHarness
        gemini_client._pool = FakePool([(FakeLimiter(0), 0.0)] * 10)
        seen_models = []

        def fake_call(key, model, *a):
            seen_models.append(model)
            raise RuntimeError("boom")

        try:
            with mock.patch.object(gemini_client, "_load_harness",
                                   return_value=FakeHarness), \
                 mock.patch.object(gemini_client, "_call_model",
                                   side_effect=fake_call):
                with self.assertRaises(RuntimeError):
                    gemini_client._gemini_generate_once(
                        "p", "pinned-model", pin_model=True)
        finally:
            gemini_client._harness, gemini_client._pool = old_h, old_p
        self.assertTrue(seen_models)
        self.assertEqual(set(seen_models), {"pinned-model"})

    def test_generate_meta_retries_once_on_max_tokens(self):
        calls = []

        def fake_gen(prompt, model, **kw):
            calls.append(kw.get("max_output_tokens"))
            if len(calls) == 1:
                return {"text": "cut", "model": model, "tokens": 50,
                        "finish_reason": "MAX_TOKENS"}
            return {"text": "full answer", "model": model, "tokens": 100,
                    "finish_reason": "STOP"}

        with mock.patch.object(gemini_client, "gemini_generate", side_effect=fake_gen):
            m = eval_mod.generate_answer_with_fallback_meta("p", "m")
        self.assertEqual(calls, [2048, 4096])
        self.assertEqual(m["answer"], "full answer")
        self.assertEqual(m["finish_reason"], "STOP")
        self.assertEqual(m["retries"], 1)


class TestEvalHistoryWindowedHitTruncation(unittest.TestCase):
    def test_rag_mode_injects_history_computes_windowed_hit_and_truncation(self):
        seen_search = []
        seen_prompts = []
        entries = [
            {
                "id": "e1",
                "question": "Why did he call it off?",
                "category": "multi_turn",
                "history": [
                    {"role": "user", "content": "Non-Cooperation Movement Gandhi"},
                    {"role": "assistant", "content": "Gandhi started it in 1920."},
                ],
                "expected_books": ["book_a"],
                "expected_answer_points": ["Chauri Chaura"],
                "expect_refusal": False,
                "source": {"book_id": "book_a", "pdf_idx": 10},
            },
            {
                "id": "e2",
                "question": "Multi-page topic?",
                "category": "single_book",
                "history": [],
                "expected_books": ["book_a"],
                "expected_answer_points": ["fact"],
                "expect_refusal": False,
                "source": {"book_id": "book_a", "pdf_idx_set": [20, 22]},
            },
        ]

        def fake_search(q, k=None, mode=None):
            seen_search.append(q)
            if "Non-Cooperation" in q:
                # pdf_idx=12 is miss at exact & w1, HIT at w3!
                return [{"chunk_text": "Chauri Chaura", "book_id": "book_a",
                         "pdf_idx": 12, "printed_label": "12",
                         "source_filename": "a.pdf", "doc_idx": 1}]
            return [{"chunk_text": "fact", "book_id": "book_a",
                     "pdf_idx": 21, "printed_label": "21",
                     "source_filename": "a.pdf", "doc_idx": 2}]

        def fake_gen_meta(prompt, model):
            seen_prompts.append(prompt)
            finish = "MAX_TOKENS" if "Multi-page" in prompt else "STOP"
            return {"answer": "Ans.", "backend": "gemini", "model": model,
                    "tokens": 10, "finish_reason": finish, "retries": 0}

        def fake_judge(entry, chunks, answer, judge_model, **kw):
            return {"faithfulness": 1.0, "correctness": 1, "refused": False,
                    "notes": "ok", "judge_model": judge_model,
                    "faithfulness_claims": {"faithful": 1, "total": 1}}

        with tempfile.TemporaryDirectory() as td:
            ep = os.path.join(td, "eval.json")
            op = os.path.join(td, "out.json")
            with open(ep, "w", encoding="utf-8") as f:
                json.dump(entries, f)
            with mock.patch.object(rag_pipeline, "load_index_if_exists", return_value=True), \
                 mock.patch.object(eval_mod, "load_book_maps",
                                   return_value=({}, {"a.pdf": "book_a"})), \
                 mock.patch.object(eval_mod.config, "RERANK_ENABLED", False), \
                 mock.patch.object(rag_pipeline, "hybrid_search", side_effect=fake_search), \
                 mock.patch.object(eval_mod, "generate_answer_with_fallback_meta",
                                   side_effect=fake_gen_meta), \
                 mock.patch.object(eval_mod, "judge_answer", side_effect=fake_judge):
                out = eval_mod.run_eval(ep, op, mode="rag", pin_judge=True,
                                        use_history=True)

        self.assertIn("Non-Cooperation", seen_search[0])
        self.assertIn("Conversation so far:", seen_prompts[0])
        r1, r2 = out["per_query"]
        # e1: gold=10, retrieved=12 -> exact=False, w1=False, w3=True
        self.assertFalse(r1["page_hit_at_12"])
        self.assertFalse(r1["page_hit_at_12_w1"])
        self.assertTrue(r1["page_hit_at_12_w3"])
        self.assertTrue(r1["history_used"])
        self.assertFalse(r1["truncated"])
        # e2: pdf_idx_set=[20, 22], retrieved=21 -> exact=False, w1=True, w3=True; MAX_TOKENS -> truncated
        self.assertFalse(r2["page_hit_at_12"])
        self.assertTrue(r2["page_hit_at_12_w1"])
        self.assertTrue(r2["page_hit_at_12_w3"])
        self.assertTrue(r2["truncated"])
        # Summary aggregates
        s = out["summary"]
        self.assertEqual(s["page_hit_at_12"], 0.0)
        self.assertEqual(s["page_hit_at_12_w1"], 0.5)
        self.assertEqual(s["page_hit_at_12_w3"], 1.0)
        self.assertEqual(s["n_truncated"], 1)
        self.assertEqual(s["truncation_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
