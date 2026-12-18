# test_gating_m8.py
"""Milestone 8 unit tests (stdlib unittest, fully mocked).

No network, no Gemini keys, no LM Studio, no FAISS/BM25 indices, no d:/abc.
``agent.llm_client`` is never imported: a FakeLLM implements
``generate_structured`` + ``stream`` and a fake ``search_fn`` replaces
``rag_pipeline.hybrid_search``.

Proves:
  1. Pooled gating: the gate pools reranker scores across ALL sub-queries
     (max), so one strong sub-query rescues a weak sibling -- the old
     per-sub-query all() cutoff would have refused. Evidence below
     REJECT_THRESHOLD still retries once then refuses.
  2. Borderline band: pooled max in [REJECT, ACCEPT) triggers EXACTLY ONE
     Gemini sufficiency check (tag "sufficiency"); sufficient=true answers,
     sufficient=false produces the canned refusal. No retrieval retry.
  3. Partial-answer synthesis: the answer system prompt instructs the
     model to answer every supported part, cite [Book, p. N], state
     plainly when books do not connect two ideas, and reserve the canned
     refusal for zero-evidence cases.

Run:  .venv/Scripts/python.exe -m unittest tests.test_gating_m8 -v
"""

import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from agent import pipeline as pipe_mod          # noqa: E402
from agent.pipeline import (AgentPipeline, REFUSAL_ANSWER,  # noqa: E402
                            _pooled_evidence, _evidence_band,
                            _ANSWER_SYSTEM)

from tests.test_agent_m4b import _result, _default_route  # noqa: E402


# ── Fakes ────────────────────────────────────────────────────────────────────

class FakeSearch:
    """search_fn replacement: returns scripted results per call."""

    def __init__(self, results_sequence):
        self.results_sequence = list(results_sequence)
        self.calls = []

    def __call__(self, query, k=None, filters=None):
        self.calls.append({"query": query, "k": k, "filters": filters})
        if self.results_sequence:
            return list(self.results_sequence.pop(0))
        return []


class FakeLLM:
    """Scripted LLM dispatching on the schema: router / rewrite /
    borderline sufficiency check."""

    def __init__(self, routes=None, rewrite_queries=None,
                 sufficiency_results=None, answer="Partial answer."):
        self.routes = list(routes or [])
        self.rewrite_queries = rewrite_queries
        self.sufficiency_results = list(sufficiency_results or [])
        self.answer = answer
        self.structured_calls = []
        self.stream_calls = []
        self._route_idx = 0
        self._suff_idx = 0

    def generate_structured(self, prompt, system=None, schema=None, **kw):
        self.structured_calls.append(
            {"prompt": prompt, "system": system, "schema": schema})
        props = (schema or {}).get("properties", {})
        meta = {"backend_used": "gemini", "model": "fake-model",
                "tokens": {"input_tokens": 10, "output_tokens": 5,
                           "total_tokens": 15}}
        if "grade_scope" in props:                    # router call
            if self._route_idx < len(self.routes):
                data = self.routes[self._route_idx]
            else:
                data = self.routes[-1] if self.routes else _default_route()
            self._route_idx += 1
            return {"text": "{}", "data": dict(data), **meta}
        if "sufficient" in props:                     # M8 sufficiency check
            if self._suff_idx < len(self.sufficiency_results):
                data = self.sufficiency_results[self._suff_idx]
            else:
                data = {"sufficient": True, "reason": "covers part"}
            self._suff_idx += 1
            return {"text": "{}", "data": dict(data), **meta}
        data = {"standalone_queries": self.rewrite_queries or ["rewritten"]}
        return {"text": "{}", "data": data, **meta}

    def stream(self, prompt, system=None, **kw):
        self.stream_calls.append({"prompt": prompt, "system": system})
        yield {"type": "delta", "text": self.answer}
        yield {"type": "done", "text": self.answer,
               "backend_used": "gemini", "model": "fake-model",
               "tokens": {"input_tokens": 100, "output_tokens": 20,
                          "total_tokens": 120}}


def _suff_call(llm):
    return [c for c in llm.structured_calls
            if "sufficient" in ((c.get("schema") or {})
                                .get("properties") or {})]


def _pipeline(llm, search, **kw):
    kw.setdefault("enable_fast_path", False)
    return AgentPipeline(llm=llm, search_fn=search, **kw)


# ── 1. Pooled evidence helpers ───────────────────────────────────────────────

class TestPooledEvidence(unittest.TestCase):

    def test_pooled_max_across_subqueries(self):
        per_query = [
            [_result(0.9, chunk_id="a")],
            [_result(-2.0, chunk_id="b"), _result(-3.0, chunk_id="c")],
        ]
        ev = _pooled_evidence(per_query)
        self.assertEqual(ev["max"], 0.9)
        self.assertEqual(ev["n_results"], 3)
        self.assertEqual(ev["subquery_best_scores"], [0.9, -2.0])
        # top-5 mean over the pooled [0.9, -2.0, -3.0] (rounded to 4dp)
        self.assertAlmostEqual(ev["topk_mean"], -1.3667, places=4)

    def test_empty_results_give_none_max(self):
        ev = _pooled_evidence([[], []])
        self.assertIsNone(ev["max"])
        self.assertEqual(_evidence_band(None, 0.5, -0.5), "reject")

    def test_evidence_band_boundaries(self):
        self.assertEqual(_evidence_band(0.5, 0.5, -0.5), "accept")
        self.assertEqual(_evidence_band(0.7, 0.5, -0.5), "accept")
        self.assertEqual(_evidence_band(-0.5, 0.5, -0.5), "borderline")
        self.assertEqual(_evidence_band(0.49, 0.5, -0.5), "borderline")
        self.assertEqual(_evidence_band(-0.51, 0.5, -0.5), "reject")
        self.assertEqual(_evidence_band(-9.0, 0.5, -0.5), "reject")


# ── 2. Pooled gating in the router path ──────────────────────────────────────

class TestPooledGating(unittest.TestCase):

    def test_one_strong_subquery_rescues_weak_sibling(self):
        """Old all() gate refused when ANY sub-query was weak; pooled max
        accepts when the best chunk across sub-queries clears ACCEPT."""
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q one", "q two"], grade_scope="same")])
        search = FakeSearch([
            [_result(0.9, chunk_id="x")],
            [_result(-2.5, chunk_id="y")],
        ])
        pipe = _pipeline(llm, search, accept_threshold=0.5,
                         reject_threshold=-0.5)
        out = pipe.ask("two part question",
                       profile={"grade": 10, "subject": "Science"})

        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Partial answer.")
        # No retry: pooled max 0.9 >= accept.
        self.assertEqual(len(search.calls), 2)
        self.assertEqual(out["trace"]["retries"], [])
        self.assertEqual(out["trace"]["sufficiency"]["band"], "accept")
        self.assertEqual(out["trace"]["sufficiency"]["pooled"]["max"], 0.9)
        self.assertEqual(len(llm.stream_calls), 1)
        # Old semantics would have failed; assert the new pooled numbers.
        self.assertEqual(
            out["trace"]["sufficiency"]["pooled"]["subquery_best_scores"],
            [0.9, -2.5])

    def test_all_weak_subqueries_retry_once_then_refuse(self):
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q one", "q two"], grade_scope="same")])
        weak = [[_result(-3.0, chunk_id="a")], [_result(-4.0, chunk_id="b")]]
        search = FakeSearch(weak * 2)   # initial + one widened retry
        pipe = _pipeline(llm, search, accept_threshold=0.5,
                         reject_threshold=-0.5)
        out = pipe.ask("hopeless question",
                       profile={"grade": 10, "subject": "Science"})

        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], REFUSAL_ANSWER)
        self.assertEqual(len(search.calls), 4)   # 2 queries x 2 attempts
        self.assertEqual(len(out["trace"]["retries"]), 1)
        self.assertEqual(out["trace"]["retries"][0]["type"],
                         "widen_grade_scope")
        # No answer stream and no sufficiency LLM call on a clear reject.
        self.assertEqual(len(llm.stream_calls), 0)
        self.assertEqual(_suff_call(llm), [])

    def test_legacy_threshold_kwarg_keeps_binary_band(self):
        """threshold=0.5 -> accept 0.5, reject -0.5 (threshold - margin);
        a pooled max of 0.6 answers without any sufficiency check."""
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[_result(0.6)]])
        pipe = _pipeline(llm, search, threshold=0.5)
        self.assertEqual(pipe.accept_threshold, 0.5)
        self.assertEqual(pipe.reject_threshold, -0.5)
        out = pipe.ask("q", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(_suff_call(llm), [])


# ── 3. Borderline band -> single Gemini sufficiency check ────────────────────

class TestBorderlineSufficiencyCheck(unittest.TestCase):

    def _run(self, score, sufficiency):
        llm = FakeLLM(
            routes=[_default_route()],
            sufficiency_results=[sufficiency])
        search = FakeSearch([[_result(score, chunk_id="b")]])
        pipe = _pipeline(llm, search, accept_threshold=0.5,
                         reject_threshold=-0.5)
        return pipe.ask("borderline question",
                        profile={"grade": 10}), llm

    def test_borderline_sufficient_answers_with_one_llm_check(self):
        out, llm = self._run(0.0, {"sufficient": True,
                                   "reason": "covers the main idea"})
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Partial answer.")
        # EXACTLY ONE sufficiency check, no retrieval retry.
        calls = _suff_call(llm)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(out["trace"]["retries"]), 0)
        self.assertEqual(len(out["trace"]["sufficiency"]["pooled"]
                             ["subquery_best_scores"]), 1)
        self.assertEqual(out["trace"]["sufficiency"]["band"],
                         "borderline->accept")
        self.assertTrue(out["trace"]["sufficiency"]["llm_sufficient"])
        # sufficiency call is tagged in llm_calls
        tags = [c.get("tag") for c in out["trace"]["llm_calls"]]
        self.assertIn("sufficiency", tags)
        self.assertEqual(tags.count("sufficiency"), 1)

    def test_borderline_insufficient_refuses(self):
        out, llm = self._run(0.0, {"sufficient": False,
                                   "reason": "zero relevant evidence"})
        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], REFUSAL_ANSWER)
        self.assertEqual(len(_suff_call(llm)), 1)
        self.assertEqual(len(llm.stream_calls), 0)
        self.assertEqual(out["trace"]["sufficiency"]["band"],
                         "borderline->reject")

    def test_borderline_check_failure_is_conservative(self):
        """A raising sufficiency call counts as insufficient."""
        class BoomLLM(FakeLLM):
            def generate_structured(self, prompt, system=None,
                                    schema=None, **kw):
                props = (schema or {}).get("properties", {})
                if "sufficient" in props:
                    raise RuntimeError("gemini down")
                return super().generate_structured(
                    prompt, system=system, schema=schema, **kw)

        llm = BoomLLM(routes=[_default_route()])
        search = FakeSearch([[_result(0.0, chunk_id="b")]])
        pipe = _pipeline(llm, search, accept_threshold=0.5,
                         reject_threshold=-0.5)
        out = pipe.ask("borderline question",
                       profile={"grade": 10})
        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], REFUSAL_ANSWER)


# ── 4. Partial-answer synthesis prompt ───────────────────────────────────────

class TestPartialAnswerPrompt(unittest.TestCase):

    def test_answer_system_prompt_is_partial_answer(self):
        p = _ANSWER_SYSTEM.lower()
        # every supported part must be answered
        self.assertIn("every part", p)
        # citations keep the [Book, p. N] contract
        self.assertIn("[book title, p. n]", p)
        # unconnected ideas must be stated, not invented
        self.assertIn("do not explicitly connect", p)
        self.assertIn("present what each excerpt says separately", p)
        # canned refusal survives only for zero-evidence cases
        self.assertIn("no relevant information at all", p)
        self.assertIn("do not cover this question", p)

    def test_streamed_answer_uses_partial_prompt(self):
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search, accept_threshold=0.5,
                         reject_threshold=-0.5)
        out = pipe.ask("multi part question", profile={"grade": 10})
        self.assertFalse(out["refused"])
        system = llm.stream_calls[0]["system"]
        self.assertIs(system, _ANSWER_SYSTEM)
        self.assertIn("every part", system.lower())


if __name__ == "__main__":
    unittest.main()
