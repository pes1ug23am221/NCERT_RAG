# test_m17_guard.py
"""Milestone 17 unit tests (stdlib unittest, fully mocked).

Covers:
  1. Disclosure guard fires on strong retrieval evidence + query term
     overlap and replaces a false disclosure when the re-check finds
     the answer in context.
  2. Disclosure guard does NOT fire on far-domain queries (no term overlap)
     or weak evidence (zero wasted LLM calls).
  3. Disclosure guard keeps the disclosure when the re-check confirms
     non-coverage.
  4. Prompt rules mention equivalent formula derivation, precise
     attribution, and no book citations on the disclosure sentence.

Run:  .venv/Scripts/python.exe -m unittest tests.test_m17_guard -v
"""

import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from agent import pipeline as pipe_mod  # noqa: E402
from agent.router import SessionMemory  # noqa: E402
from tests.test_agent_m4b import FakeLLM, FakeSearch, _result  # noqa: E402


class _SequencedLLM(FakeLLM):
    def __init__(self, answers):
        super().__init__(answer=answers[0])
        self._answers = list(answers)
        self._idx = 0

    def stream(self, prompt, system=None, **kw):
        ans = self._answers[min(self._idx, len(self._answers) - 1)]
        self._idx += 1
        self.stream_calls.append({"prompt": prompt, "system": system})
        yield {"type": "delta", "text": ans}
        yield {"type": "done", "text": ans, "backend_used": "gemini",
               "model": "fake-model",
               "tokens": {"input_tokens": 10, "output_tokens": 10,
                          "total_tokens": 20},
               "finish_reason": "STOP"}


def _ev_result(text, dense=0.80, bm25=25.0):
    r = _result(0.9, text=text)
    r["semantic_score"] = dense
    r["keyword_score"] = bm25
    return r


class TestDisclosureGuard(unittest.TestCase):
    def test_false_disclosure_rechecked_and_corrected(self):
        disclosed = (
            "This topic is not covered in the NCERT textbooks in this collection.\n\n"
            "[General Knowledge - Not from NCERT Textbooks]\nAvogadro is 6.022e23."
        )
        corrected = (
            "Avogadro's number is 6.022 x 10^23 entities per mole "
            "[Class 11 Chemistry, p. 18]."
        )
        llm = _SequencedLLM([disclosed, corrected])
        chunk = _ev_result("One mole contains Avogadro constant 6.022e23 entities.")
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=FakeSearch([[chunk], [chunk]]),
            enable_fast_path=True, enable_disclosure_guard=True)
        out = pipe.ask("What is Avogadro's number and how many entities per mole?",
                       profile={}, memory=SessionMemory())
        self.assertEqual(len(llm.stream_calls), 2)
        self.assertEqual(out["answer"], corrected)
        g = out["trace"]["disclosure_guard"]
        self.assertTrue(g["triggered"])
        self.assertFalse(g["confirmed_disclosure"])

    def test_far_domain_refusal_does_not_trigger_guard(self):
        disclosed = (
            "This topic is not covered in the NCERT textbooks in this collection."
        )
        llm = _SequencedLLM([disclosed])
        chunk = _ev_result("Photosynthesis occurs in chloroplasts of plant leaves.")
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=FakeSearch([[chunk]]),
            enable_fast_path=True, enable_disclosure_guard=True)
        out = pipe.ask("What is the best smartphone to buy in 2026?",
                       profile={}, memory=SessionMemory())
        self.assertEqual(len(llm.stream_calls), 1)
        self.assertFalse(out["trace"]["disclosure_guard"]["triggered"])

    def test_recheck_confirms_disclosure_keeps_it(self):
        disclosed = (
            "This topic is not covered in the NCERT textbooks in this collection."
        )
        llm = _SequencedLLM([disclosed, disclosed])
        chunk = _ev_result("The escape speed from Earth involves mass and radius.")
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=FakeSearch([[chunk]]),
            enable_fast_path=True, enable_disclosure_guard=True)
        out = pipe.ask("What is the escape speed from Earth?",
                       profile={}, memory=SessionMemory())
        self.assertEqual(len(llm.stream_calls), 2)
        self.assertTrue(out["trace"]["disclosure_guard"]["triggered"])
        self.assertTrue(out["trace"]["disclosure_guard"]["confirmed_disclosure"])

    def test_prompt_rules_present(self):
        sys_p = pipe_mod._ANSWER_SYSTEM
        self.assertIn("derive", sys_p.lower())
        self.assertIn("precise attribution", sys_p.lower())
        self.assertIn("do not attach", sys_p.lower())


if __name__ == "__main__":
    unittest.main()
