# test_gating_m8.py
"""Milestone 8/11 unit tests (stdlib unittest, fully mocked).

No network, no Gemini keys, no LM Studio, no FAISS/BM25 indices, no d:/abc.
``agent.llm_client`` is never imported: a FakeLLM implements
``generate_structured`` + ``stream`` and a fake ``search_fn`` replaces
``rag_pipeline.hybrid_search``.

Milestone 11 removed the TinyBERT ACCEPT/REJECT pooled-evidence veto, the
retry loop and the borderline Gemini sufficiency check. This file now
proves:

  1. The pure M8 helpers (_pooled_evidence / _evidence_band) still work --
     they are kept for backward compatibility only.
  2. NO gating: weak or negative reranker scores across ALL sub-queries
     still reach the disclose-and-answer generator; there is exactly ONE
     retrieval per standalone query and zero retries.
  3. The only skip is near-zero evidence (both dense cosine AND BM25 ~0,
     or empty retrieval) -> canned NCERT disclosure, no answer stream.
  4. The answer system prompt carries the M11 disclose-and-answer,
     grounded-formula and cross-book synthesis instructions.

Run:  .venv/Scripts/python.exe -m unittest tests.test_gating_m8 -v
"""

import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from agent.pipeline import (AgentPipeline, REFUSAL_ANSWER, DISCLOSURE_ANSWER,  # noqa: E402
                            _pooled_evidence, _evidence_band,
                            _near_zero_evidence, _ANSWER_SYSTEM,
                            _build_answer_prompt)

from tests.test_agent_m4b import _result, _default_route, _calls_with_prop  # noqa: E402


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
    """Scripted LLM dispatching on the schema: router / cleanup /
    (legacy) sufficiency / rewrite."""

    def __init__(self, routes=None, rewrite_queries=None,
                 sufficiency_results=None, cleanup_query=None,
                 answer="Partial answer."):
        self.routes = list(routes or [])
        self.rewrite_queries = rewrite_queries
        self.sufficiency_results = list(sufficiency_results or [])
        self.cleanup_query = cleanup_query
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
        if "search_query" in props:                  # M11 cleanup call
            return {"text": "{}",
                    "data": {"search_query": self.cleanup_query or ""},
                    **meta}
        if "grade_scope" in props:                   # router call
            if self._route_idx < len(self.routes):
                data = self.routes[self._route_idx]
            else:
                data = self.routes[-1] if self.routes else _default_route()
            self._route_idx += 1
            return {"text": "{}", "data": dict(data), **meta}
        if "sufficient" in props:                    # legacy M8 check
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


# ── 1. Pooled evidence helpers (kept for backward compatibility) ─────────────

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


# ── 2. M11: no gating -- every retrieved query is answered ──────────────────

class TestNoGating(unittest.TestCase):

    def test_weak_subqueries_all_answered_no_retry(self):
        """Old M8 gate refused when pooled max < REJECT; M11 answers."""
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q one", "q two"], grade_scope="same")])
        weak = [[_result(-3.0, chunk_id="a")], [_result(-4.0, chunk_id="b")]]
        search = FakeSearch(weak * 2)
        pipe = _pipeline(llm, search)   # legacy threshold kwargs ignored
        out = pipe.ask("hopeless question",
                       profile={"grade": 10, "subject": "Science"})

        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Partial answer.")
        self.assertEqual(len(search.calls), 2)   # 1 per sub-query, NO retry
        self.assertEqual(out["trace"]["retries"], [])
        self.assertEqual(len(llm.stream_calls), 1)
        # No sufficiency-schema call exists anywhere in M11.
        self.assertEqual(_suff_call(llm), [])

    def test_mixed_strength_subqueries_answered(self):
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q one", "q two"], grade_scope="same")])
        search = FakeSearch([
            [_result(0.9, chunk_id="x")],
            [_result(-2.5, chunk_id="y")],
        ])
        pipe = _pipeline(llm, search)
        out = pipe.ask("two part question",
                       profile={"grade": 10, "subject": "Science"})
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Partial answer.")
        self.assertEqual(len(search.calls), 2)
        self.assertEqual(out["trace"]["retries"], [])
        self.assertEqual(len(llm.stream_calls), 1)

    def test_near_zero_skip_is_the_only_gate(self):
        """Both channels ~0 -> canned disclosure, no answer stream."""
        llm = FakeLLM(routes=[_default_route()])
        r = _result(0.9, chunk_id="z")
        r["semantic_score"] = 0.0
        r["keyword_score"] = 0.0
        search = FakeSearch([[r]])
        pipe = _pipeline(llm, search)
        out = pipe.ask("unanswerable", profile={"grade": 10})
        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], DISCLOSURE_ANSWER)
        self.assertEqual(len(llm.stream_calls), 0)
        self.assertEqual(out["trace"]["evidence"]["reason"],
                         "both_near_zero")


# ── 3. Near-zero helper unit coverage ────────────────────────────────────────

class TestNearZeroHelper(unittest.TestCase):

    def _r(self, dense, bm25):
        r = _result(0.9, chunk_id="n")
        r["semantic_score"] = dense
        r["keyword_score"] = bm25
        return r

    def test_requires_both_channels_zero(self):
        skip, _ = _near_zero_evidence([self._r(0.0, 0.0)])
        self.assertTrue(skip)
        skip, _ = _near_zero_evidence([self._r(0.3, 0.0)])
        self.assertFalse(skip)
        skip, _ = _near_zero_evidence([self._r(0.0, 3.0)])
        self.assertFalse(skip)
        skip, info = _near_zero_evidence([])
        self.assertTrue(skip)
        self.assertEqual(info["reason"], "no_results")

    def test_undecidable_scores_do_not_skip(self):
        skip, info = _near_zero_evidence([_result(0.9)])
        self.assertFalse(skip)
        self.assertEqual(info["reason"], "no_score_fields")


# ── 4. Disclose-and-answer + synthesis prompt ────────────────────────────────

class TestDiscloseAndAnswerPrompt(unittest.TestCase):

    def test_answer_system_prompt_m11_rules(self):
        p = _ANSWER_SYSTEM.lower()
        # every supported part must be answered
        self.assertIn("every part", p)
        # citations keep the [Book, p. N] contract
        self.assertIn("[book title, p. n]", p)
        # M11 out-of-corpus disclose-then-answer fallback
        self.assertIn("this topic is not covered in the ncert textbooks "
                      "in this collection", p)
        self.assertIn("[general knowledge - not from ncert textbooks]", p)
        # M11 grounded formula arithmetic
        self.assertIn("formula", p)
        self.assertIn("show the substitution and working", p)
        # M11 cross-book synthesis note
        self.assertIn("[synthesis / connecting note]", p)

    def test_streamed_answer_uses_m11_prompt(self):
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search)
        out = pipe.ask("multi part question", profile={"grade": 10})
        self.assertFalse(out["refused"])
        system = llm.stream_calls[0]["system"]
        self.assertIs(system, _ANSWER_SYSTEM)
        self.assertIn("every part", system.lower())

    def test_answer_prompt_carries_original_query_and_profile(self):
        """Cleanup changes the SEARCH query only; the answer prompt must
        still contain the ORIGINAL user message and the profile line."""
        original = "I am a Class 11 Biology student. wat is le chatelier?"
        llm = FakeLLM(routes=[_default_route()],
                      cleanup_query="Le Chatelier principle equilibrium")
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search)
        out = pipe.ask(original, profile={"grade": 11,
                                          "subject": "Biology"})
        self.assertFalse(out["refused"])
        # retrieval used the CLEANED query...
        self.assertTrue(_calls_with_prop(llm, "search_query"))
        prompt = llm.stream_calls[0]["prompt"]
        # ...but the answer generator saw the ORIGINAL query + profile.
        self.assertIn(original, prompt)
        self.assertIn("class=11", prompt.lower())
        self.assertIn("biology", prompt.lower())


if __name__ == "__main__":
    unittest.main()
