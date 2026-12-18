# test_agent_m4b.py
"""Milestone 4b unit tests (stdlib unittest, fully mocked).

No network, no Gemini keys, no LM Studio, no FAISS/BM25 indices, no d:/abc.
``agent.llm_client`` is never imported by these tests: a FakeLLM implements
``generate_structured`` + ``stream`` and a fake ``search_fn`` replaces
``rag_pipeline.hybrid_search``.

Proves:
  1. Cross-subject override: router ``subjects`` beat the profile subject;
     grade_scope drives the class filter (same / include_lower / any).
  2. Retry cap = 1: insufficient context triggers AT MOST one retry
     (grade_scope widening first, query rewrite only at scope "any") and
     then a strict refusal.
  3. Follow-up pronoun resolution: SessionMemory summary + recent turns are
     fed to the router prompt and the router's standalone_queries are what
     retrieval actually searches.
  4. Refusal: when context stays insufficient after the single retry the
     pipeline returns the strict refusal WITHOUT calling the answer LLM.
  5. Router output normalisation + SessionMemory round-trip.

Run:  .venv/Scripts/python.exe -m unittest tests.test_agent_m4b -v
"""

import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from agent import pipeline as pipe_mod          # noqa: E402
from agent import router as router_mod          # noqa: E402
from agent.pipeline import (AgentPipeline, REFUSAL_ANSWER,  # noqa: E402
                            build_filters)


# ── Fakes ────────────────────────────────────────────────────────────────────

def _result(score, chunk_id="c1", subject="Physics", cls=12,
            title="Physics", page="45", text="chunk text"):
    return {
        "chunk_id": chunk_id,
        "chunk_text": text,
        "score": score,
        "rerank_score": score,
        "subject": subject,
        "class": cls,
        "class_label": f"Class {cls}",
        "title": title,
        "printed_label": page,
        "source_filename": "book.pdf",
        "pdf_idx": 10,
    }


class FakeLLM:
    """Scripted LLM: routes by call order / schema, records prompts."""

    def __init__(self, routes=None, rewrite_queries=None, answer="Answer.",
                 sufficiency_results=None):
        self.routes = list(routes or [])
        self.rewrite_queries = rewrite_queries
        self.sufficiency_results = list(sufficiency_results or [])
        self.answer = answer
        self.structured_calls = []   # (prompt, system, schema)
        self.stream_calls = []       # (prompt, system)
        self._route_idx = 0
        self._suff_idx = 0

    def generate_structured(self, prompt, system=None, schema=None, **kw):
        self.structured_calls.append(
            {"prompt": prompt, "system": system, "schema": schema})
        props = (schema or {}).get("properties", {})
        meta = {"backend_used": "gemini", "model": "fake-model",
                "tokens": {"input_tokens": 10, "output_tokens": 5,
                           "total_tokens": 15}}
        if "sufficient" in props:
            # Milestone-8 borderline sufficiency check.
            if self._suff_idx < len(self.sufficiency_results):
                data = self.sufficiency_results[self._suff_idx]
            else:
                data = {"sufficient": True, "reason": "fake: sufficient"}
            self._suff_idx += 1
            return {"text": "{}", "data": dict(data), **meta}
        # Router calls carry the full ROUTER_SCHEMA (has grade_scope).
        if "grade_scope" in props:
            if self._route_idx < len(self.routes):
                data = self.routes[self._route_idx]
            else:
                data = self.routes[-1] if self.routes else _default_route()
            self._route_idx += 1
            return {"text": "{}", "data": dict(data),
                    "backend_used": "gemini",
                    "model": "fake-model",
                    "tokens": {"input_tokens": 10, "output_tokens": 5,
                               "total_tokens": 15}}
        # Rewrite call.
        data = {"standalone_queries": self.rewrite_queries or ["rewritten"]}
        return {"text": "{}", "data": data, "backend_used": "gemini",
                "model": "fake-model",
                "tokens": {"input_tokens": 8, "output_tokens": 4,
                           "total_tokens": 12}}

    def stream(self, prompt, system=None, **kw):
        self.stream_calls.append({"prompt": prompt, "system": system})
        mid = len(self.answer) // 2
        yield {"type": "delta", "text": self.answer[:mid]}
        yield {"type": "delta", "text": self.answer[mid:]}
        yield {"type": "done", "text": self.answer,
               "backend_used": "gemini", "model": "fake-model",
               "tokens": {"input_tokens": 100, "output_tokens": 20,
                          "total_tokens": 120}}


def _default_route(**over):
    route = {
        "needs_retrieval": True,
        "standalone_queries": ["test question"],
        "grade_scope": "same",
        "subjects": [],
        "summary": "user asked about test question",
    }
    route.update(over)
    return route


class FakeSearch:
    """search_fn replacement: returns scripted results per call."""

    def __init__(self, results_sequence):
        # results_sequence: list of lists-of-results (one per call)
        self.results_sequence = list(results_sequence)
        self.calls = []  # (query, k, filters)

    def __call__(self, query, k=None, filters=None):
        self.calls.append({"query": query, "k": k, "filters": filters})
        if self.results_sequence:
            return list(self.results_sequence.pop(0))
        return []


def _pipeline(llm, search, **kw):
    # Milestone 7 made the M3 fast path the default; these tests exercise
    # the ROUTER path specifically, so the fast path is disabled here.
    kw.setdefault("enable_fast_path", False)
    return AgentPipeline(llm=llm, search_fn=search, **kw)


# ── 1. Cross-subject override + grade_scope filters ──────────────────────────

class TestCrossSubjectOverride(unittest.TestCase):

    def test_router_subjects_override_profile_subject(self):
        """Science-profile student asks a History question: router subjects
        must replace (not merge with) the profile subject filter."""
        llm = FakeLLM(routes=[_default_route(
            subjects=["History"], grade_scope="any",
            standalone_queries=["non-cooperation movement causes"])])
        search = FakeSearch([[_result(0.9, subject="History", cls=10,
                                     title="India and the Contemporary World")]])
        pipe = _pipeline(llm, search)
        profile = {"grade": 12, "subject": "Science", "stream": "Science"}
        out = pipe.ask("why did the non-cooperation movement start?",
                       profile=profile)

        self.assertFalse(out["refused"])
        # Router output must be echoed in the trace.
        self.assertEqual(out["trace"]["router_output"]["subjects"],
                         ["History"])
        # The filter passed to retrieval must be History, NOT Science,
        # and grade_scope="any" must drop the class filter entirely.
        filters = search.calls[0]["filters"]
        # "History" expands to include the "Social Science" umbrella so
        # school-level social-science books still match.
        self.assertEqual(filters.get("subject"),
                         ["History", "Social Science"])
        self.assertNotIn("Science", filters.get("subject"))
        self.assertNotIn("class", filters)
        # Profile stream must NOT leak into a cross-subject query.
        self.assertNotIn("stream", filters)
        # The resolved standalone query is what was searched.
        self.assertEqual(search.calls[0]["query"],
                         "non-cooperation movement causes")

    def test_profile_subject_is_default_when_router_silent(self):
        llm = FakeLLM(routes=[_default_route(subjects=[],
                                             grade_scope="same")])
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search)
        profile = {"grade": 12, "subject": "Physics", "stream": "Science"}
        pipe.ask("what is ohms law", profile=profile)
        filters = search.calls[0]["filters"]
        self.assertEqual(filters.get("subject"), ["Physics", "Science"])
        self.assertEqual(filters.get("stream"), ["Science"])
        self.assertEqual(filters.get("class"), [12])

    def test_grade_scope_include_lower_expands_class_filter(self):
        llm = FakeLLM(routes=[_default_route(grade_scope="include_lower")])
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search)
        pipe.ask("q", profile={"grade": 10, "subject": "Science"})
        self.assertEqual(search.calls[0]["filters"].get("class"),
                         [6, 7, 8, 9, 10])

    def test_build_filters_directly(self):
        f = build_filters({"subjects": ["Chemistry"],
                           "grade_scope": "same"},
                          {"grade": "Class 11", "subject": "Physics",
                           "stream": "Science"})
        self.assertEqual(f["subject"], ["Chemistry", "Science"])
        self.assertEqual(f["class"], [11])
        self.assertNotIn("stream", f)
        f_any = build_filters({"subjects": [], "grade_scope": "any"},
                              {"grade": 9, "subject": "Maths"})
        self.assertNotIn("class", f_any)
        self.assertEqual(f_any["subject"], ["Maths"])


# ── 2. Retry cap = 1 ─────────────────────────────────────────────────────────

class TestRetryCap(unittest.TestCase):

    def test_at_most_one_retry_then_refusal(self):
        """Scores always below threshold: initial retrieval + exactly ONE
        retry (grade_scope widened same->include_lower), then refusal."""
        # Milestone 8: scores must sit BELOW reject_threshold
        # (threshold - FAST_REFUSAL_MARGIN = -0.5) to trigger the retry;
        # 0.01 now lands in the borderline band instead.
        low = [[_result(-1.0, chunk_id="a")]]
        llm = FakeLLM(routes=[_default_route(grade_scope="same")])
        search = FakeSearch(low * 10)   # every attempt returns weak hits
        pipe = _pipeline(llm, search, threshold=0.5)
        out = pipe.ask("obscure question",
                       profile={"grade": 10, "subject": "Science"})

        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], REFUSAL_ANSWER)
        self.assertEqual(len(search.calls), 2)          # 1 initial + 1 retry
        self.assertEqual(len(out["trace"]["retries"]), 1)
        retry = out["trace"]["retries"][0]
        self.assertEqual(retry["type"], "widen_grade_scope")
        self.assertEqual(retry["from"], "same")
        self.assertEqual(retry["to"], "include_lower")
        # The retry used the widened class filter.
        self.assertEqual(search.calls[1]["filters"].get("class"),
                         [6, 7, 8, 9, 10])
        # Refusal path must not call the answer stream.
        self.assertEqual(len(llm.stream_calls), 0)

    def test_retry_at_scope_any_rewrites_queries(self):
        """When grade_scope is already 'any', the single retry rewrites the
        standalone queries via the LLM instead of widening scope."""
        # Below reject_threshold (-0.5) so the retry path is exercised.
        low = [[_result(-1.0, chunk_id="a")]]
        llm = FakeLLM(
            routes=[_default_route(grade_scope="any")],
            rewrite_queries=["better rewritten query"])
        search = FakeSearch(low * 10)
        pipe = _pipeline(llm, search, threshold=0.5)
        out = pipe.ask("q", profile={"grade": 10})

        self.assertTrue(out["refused"])
        self.assertEqual(len(search.calls), 2)
        retry = out["trace"]["retries"][0]
        self.assertEqual(retry["type"], "rewrite_queries")
        self.assertEqual(search.calls[1]["query"],
                         "better rewritten query")

    def test_sufficient_context_no_retry(self):
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search, threshold=0.15)
        out = pipe.ask("what is photosynthesis",
                       profile={"grade": 11, "subject": "Biology"})
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Answer.")
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(out["trace"]["retries"], [])
        self.assertEqual(len(llm.stream_calls), 1)
        # Trace carries required keys.
        for key in ("router_output", "filters", "reranker_scores",
                    "retries", "backend_used", "tokens"):
            self.assertIn(key, out["trace"])
        self.assertIn("gemini", out["trace"]["backend_used"])

    def test_pooled_gate_rescues_weak_subquery(self):
        """Milestone 8 pooled gating: two standalone queries where one is
        weak -- the pooled MAX across sub-queries clears the accept
        threshold, so the query is answered with NO retry (the old
        per-sub-query all() gate would have refused)."""
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q one", "q two"], grade_scope="same")])
        search = FakeSearch([
            [_result(0.9, chunk_id="x")],
            [_result(0.01, chunk_id="y")],
        ])
        pipe = _pipeline(llm, search, threshold=0.15)
        out = pipe.ask("two part question",
                       profile={"grade": 10, "subject": "Science"})
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Answer.")
        self.assertEqual(len(search.calls), 2)  # no retry needed
        self.assertEqual(out["trace"]["retries"], [])
        self.assertEqual(out["trace"]["sufficiency"]["band"], "accept")
        self.assertEqual(
            out["trace"]["sufficiency"]["pooled"]["max"], 0.9)
        self.assertEqual(len(llm.stream_calls), 1)


# ── 3. Follow-up pronoun resolution ──────────────────────────────────────────

class TestFollowUpResolution(unittest.TestCase):

    def test_memory_summary_and_turns_reach_router_prompt(self):
        mem = router_mod.SessionMemory()
        mem.summary = "Student studies Class 11 Physics; discussed Ohm's law."
        mem.add_turn("What is Ohm's law?",
                     "Ohm's law states V = IR [Class 11 Physics, p. 45].")
        mem.add_turn("Can you give an example?", "Sure, a resistor example.")

        llm = FakeLLM(routes=[_default_route(
            standalone_queries=[
                "Ohm's law resistor circuit example potential difference"],
            subjects=["Physics"], grade_scope="same")])
        search = FakeSearch([[_result(0.9)]])
        pipe = _pipeline(llm, search)
        out = pipe.ask("What about its units?", memory=mem,
                       profile={"grade": 11, "subject": "Physics"})

        # The router prompt must contain the rolling summary and the prior
        # turns so pronouns like "its" can be resolved.
        router_call = llm.structured_calls[0]
        self.assertIn("Ohm's law", router_call["prompt"])
        self.assertIn("Class 11 Physics", router_call["prompt"])
        self.assertIn("What is Ohm's law?", router_call["prompt"])
        self.assertIn("What about its units?", router_call["prompt"])
        # Retrieval used the RESOLVED standalone query, not the raw
        # pronoun-laden follow-up.
        self.assertEqual(search.calls[0]["query"],
                         "Ohm's law resistor circuit example potential difference")
        # Memory was updated with the new turn for the next follow-up.
        self.assertEqual(mem.turns[-1][0], "What about its units?")
        self.assertTrue(mem.summary)  # router returned refreshed summary


# ── 4. Refusal + no-retrieval paths ──────────────────────────────────────────

class TestRefusalAndNoRetrieval(unittest.TestCase):

    def test_needs_retrieval_false_skips_search(self):
        llm = FakeLLM(routes=[_default_route(
            needs_retrieval=False, standalone_queries=[], subjects=[])],
            answer="Hello! How can I help?")
        search = FakeSearch([])
        pipe = _pipeline(llm, search)
        out = pipe.ask("hi there", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Hello! How can I help?")
        self.assertEqual(search.calls, [])
        self.assertEqual(out["sources"], [])

    def test_empty_retrieval_results_refuses(self):
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[]])  # zero results
        pipe = _pipeline(llm, search, threshold=0.15)
        out = pipe.ask("unanswerable", profile={"grade": 10})
        self.assertTrue(out["refused"])
        self.assertEqual(len(search.calls), 2)  # retried once, still empty

    def test_empty_results_insufficient_even_below_threshold(self):
        """Regression: empty retrieval must be insufficient even when the
        score floor is negative (0.0 would otherwise pass)."""
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[]])
        pipe = _pipeline(llm, search, threshold=-1.65)
        out = pipe.ask("unanswerable", profile={"grade": 10})
        self.assertTrue(out["refused"])


# ── 5. Router normalisation + memory round-trip ──────────────────────────────

class TestRouterNormalisation(unittest.TestCase):

    def test_normalise_route_coerces_bad_values(self):
        good = router_mod._normalise_route({
            "needs_retrieval": True,
            "standalone_queries": [" q1 ", "", "q1", "q2"],
            "grade_scope": "BOGUS",
            "subjects": ["Physics", " ", 3],
            "summary": "s",
        }, "fallback")
        self.assertEqual(good["standalone_queries"], ["q1", "q2"])
        self.assertEqual(good["grade_scope"], "same")
        self.assertEqual(good["subjects"], ["Physics", "3"])

        # needs_retrieval False with no queries -> empty list, no fallback.
        nr = router_mod._normalise_route(
            {"needs_retrieval": False, "standalone_queries": [],
             "grade_scope": "any", "subjects": []}, "hi")
        self.assertFalse(nr["needs_retrieval"])
        self.assertEqual(nr["standalone_queries"], [])

        # Missing queries with needs_retrieval -> falls back to raw query.
        fb = router_mod._normalise_route(
            {"needs_retrieval": True, "grade_scope": "same",
             "subjects": []}, "raw question")
        self.assertEqual(fb["standalone_queries"], ["raw question"])

    def test_session_memory_round_trip(self):
        mem = router_mod.SessionMemory(max_turns=2)
        for i in range(4):
            mem.add_turn(f"u{i}", f"a{i}")
        self.assertEqual(len(mem.turns), 2)
        self.assertEqual(mem.turns[-1], ("u3", "a3"))
        data = mem.to_dict()
        mem2 = router_mod.SessionMemory.from_dict(data)
        self.assertEqual(mem2.summary, mem.summary)
        self.assertEqual(mem2.turns, mem.turns)
        hist = mem2.render_history()
        self.assertIn("User: u3", hist)
        self.assertIn("Assistant: a3", hist)


if __name__ == "__main__":
    unittest.main()
