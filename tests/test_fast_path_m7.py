# test_fast_path_m7.py
"""Milestone 7 unit tests (stdlib unittest, fully mocked).

No network, no Gemini keys, no LM Studio, no FAISS/BM25 indices, no d:/abc.
``agent.llm_client`` is only exercised through fakes for the failover-cap
tests; the pipeline tests inject FakeLLM/FakeSearch exactly like M4b.

Proves:
  1. Fast-path bypass: a simple single-book query uses M3 retrieval +
     query cleanup + ONE streamed generation and NEVER calls the router.
  2. All three router triggers fire: follow-up (memory + elliptical),
     multi-part markers, and cross-grade intent.
  3. Speculative reuse: when the router IS invoked, the parallel raw-query
     M3 retrieval is reused iff standalone_queries == [raw_query] and the
     filters match; otherwise it is discarded and retrieval re-runs.
  4. M11 near-zero skip: a pre-answer-LLM skip fires ONLY when both dense
     cosine and BM25 scores are ~0 (or retrieval is empty); any single
     channel with a real hit always reaches the answer LLM.
  5. Failover cap: 503/timeout retries never sleep more than
     FAILOVER_WAIT_BUDGET_S (10s) per call and fail over to the next model.

Run:  .venv/Scripts/python.exe -m unittest tests.test_fast_path_m7 -v
"""

import io
import os
import sys
import unittest
import urllib.error
from unittest import mock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from agent import pipeline as pipe_mod          # noqa: E402
from agent import router as router_mod          # noqa: E402
from agent.pipeline import (AgentPipeline, REFUSAL_ANSWER,  # noqa: E402
                            _near_zero_evidence, _merge_balanced)

# Reuse the M4b/M4a fakes so behaviour stays consistent across milestones.
from tests.test_agent_m4b import (FakeLLM, FakeSearch, _result,  # noqa: E402
                                  _default_route, _calls_with_prop)
from tests.test_agent_m4a import (FakeHarness, FakeLimiter, FakePool,  # noqa: E402
                                  _http_error)
import agent.llm_client as llm_client           # noqa: E402


# ── 1. Fast-path bypass ──────────────────────────────────────────────────────

class TestFastPathBypass(unittest.TestCase):

    def test_simple_query_uses_fast_path_one_llm_call(self):
        llm = FakeLLM(answer="Photosynthesis is ...")
        search = FakeSearch([[_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask("What is photosynthesis?",
                       profile={"grade": 10, "subject": "Science"})

        self.assertEqual(out["trace"]["path"], "fast")
        self.assertEqual(out["trace"]["router_triggers"], [])
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Photosynthesis is ...")
        # Milestone 11: TWO LLM calls -- the query-cleanup structured call
        # plus the streamed answer. No router call.
        self.assertEqual(len(_calls_with_prop(llm, "grade_scope")), 0)
        self.assertEqual(len(_calls_with_prop(llm, "search_query")), 1)
        self.assertEqual(len(llm.stream_calls), 1)
        self.assertEqual(len(out["trace"]["llm_calls"]), 2)
        # Retrieval ran once on the raw query with profile-default filters.
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(search.calls[0]["query"], "What is photosynthesis?")
        self.assertEqual(search.calls[0]["filters"].get("class"), [10])

    def test_conversational_query_skips_retrieval(self):
        llm = FakeLLM(answer="Hi!")
        search = FakeSearch([])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("hello", profile={"grade": 10})
        self.assertEqual(out["trace"]["path"], "fast")
        self.assertEqual(search.calls, [])
        self.assertEqual(len(llm.stream_calls), 1)

    def test_empty_memory_long_query_stays_fast(self):
        """A long standalone question with EMPTY memory must not route."""
        llm = FakeLLM()
        search = FakeSearch([[_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask(
            "Explain the process of photosynthesis in green plants in detail",
            profile={"grade": 10})
        self.assertEqual(out["trace"]["path"], "fast")
        # M11: only the query-cleanup structured call; NO router call.
        self.assertEqual(len(_calls_with_prop(llm, "grade_scope")), 0)
        self.assertEqual(len(_calls_with_prop(llm, "search_query")), 1)


# ── 2. Router trigger conditions ─────────────────────────────────────────────

class TestRouterTriggers(unittest.TestCase):

    def _router_llm(self, **route_over):
        return FakeLLM(routes=[_default_route(**route_over)])

    def test_trigger_a_follow_up_short_elliptical(self):
        mem = router_mod.SessionMemory()
        mem.add_turn("What is Ohm's law?",
                     "Ohm's law: V = IR [Physics, p. 45].")
        llm = self._router_llm(
            standalone_queries=["Ohm's law units explanation"])
        search = FakeSearch([[_result(0.9)], [_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask("What about its units?", memory=mem,
                       profile={"grade": 11, "subject": "Physics"})

        self.assertEqual(out["trace"]["path"], "router")
        self.assertIn("follow_up", out["trace"]["router_triggers"])
        # Router ran once (plus the M11 cleanup call).
        self.assertEqual(len(_calls_with_prop(llm, "grade_scope")), 1)
        # Speculative raw-query search discarded: router rewrote the query.
        self.assertFalse(out["trace"]["speculative_reused"])
        self.assertEqual(len(search.calls), 2)
        self.assertEqual(search.calls[1]["query"],
                         "Ohm's law units explanation")

    def test_trigger_b_multi_part_markers(self):
        for query in ("What is photosynthesis? How does it differ from "
                      "respiration?",
                      "Compare mitosis and meiosis",
                      "What is X versus Y in cells?"):
            llm = self._router_llm()
            search = FakeSearch([[_result(0.9)], [_result(0.9)]])
            pipe = AgentPipeline(llm=llm, search_fn=search,
                                 threshold=0.15)
            out = pipe.ask(query, profile={"grade": 10})
            self.assertEqual(out["trace"]["path"], "router", query)
            self.assertIn("multi_part", out["trace"]["router_triggers"],
                          query)
            self.assertEqual(len(_calls_with_prop(llm, "grade_scope")), 1,
                             query)

    def test_trigger_c_cross_grade_intent(self):
        llm = self._router_llm()
        search = FakeSearch([[_result(0.9)], [_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask("What is the prerequisite topic from Class 9 for "
                       "this chapter?", profile={"grade": 11})
        self.assertEqual(out["trace"]["path"], "router")
        self.assertIn("cross_grade", out["trace"]["router_triggers"])

    def test_no_low_confidence_trigger_weak_scores_stay_fast(self):
        """M11: the TinyBERT score band no longer escalates to the router.
        A weak reranker score on an untriggered query stays on the fast
        path and is answered by the disclose-and-answer generator."""
        llm = FakeLLM()
        low = _result(-4.0)
        search = FakeSearch([[low]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask("explain metallurgy of copper and aluminium",
                       profile={"grade": 10})

        self.assertEqual(out["trace"]["path"], "fast")
        self.assertNotIn("low_confidence", out["trace"]["router_triggers"])
        self.assertEqual(_calls_with_prop(llm, "grade_scope"), [])
        self.assertFalse(out["refused"])
        self.assertEqual(len(llm.stream_calls), 1)
        self.assertEqual(len(search.calls), 1)


# ── 3. Speculative parallel retrieval + reuse ────────────────────────────────

class TestSpeculativeReuse(unittest.TestCase):

    def test_router_identity_reuses_speculative_results(self):
        """Router returns standalone_queries == [raw_query] with matching
        filters -> the parallel raw-query M3 search is reused (1 search)."""
        query = "Compare photosynthesis and respiration in plants?"
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=[query], subjects=[], grade_scope="same")])
        search = FakeSearch([[_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask(query, profile={"grade": 10, "subject": "Science"})

        self.assertEqual(out["trace"]["path"], "router")
        self.assertTrue(out["trace"]["speculative_reused"])
        # Only the speculative search ran -- no duplicate retrieval.
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(search.calls[0]["query"], query)
        self.assertFalse(out["refused"])
        self.assertEqual(len(llm.stream_calls), 1)

    def test_untriggered_query_never_routes(self):
        """M11: with no cheap trigger and no score band, an ordinary query
        is answered on the fast path -- the router is never invoked even
        when reranker scores are mediocre."""
        query = "explain extractive metallurgy of iron"
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=[query], subjects=[], grade_scope="same")])
        low = _result(-2.0)
        search = FakeSearch([[low]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask(query, profile={"grade": 10})

        self.assertEqual(out["trace"]["path"], "fast")
        self.assertEqual(_calls_with_prop(llm, "grade_scope"), [])
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(search.calls[0]["query"], query)
        self.assertFalse(out["refused"])

    def test_router_rewrite_discards_speculation(self):
        """standalone_queries != [raw_query] -> speculative result dropped."""
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["rewritten standalone query"],
            subjects=["Physics"], grade_scope="same")])
        search = FakeSearch([[_result(0.9)], [_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search, threshold=0.15)
        out = pipe.ask("Compare photosynthesis and respiration?",
                       profile={"grade": 10})
        self.assertFalse(out["trace"]["speculative_reused"])
        self.assertEqual(len(search.calls), 2)
        self.assertEqual(search.calls[1]["query"],
                         "rewritten standalone query")


# ── 4. M11 near-zero evidence skip (the ONLY pre-answer-LLM gate) ────────────

class TestNearZeroSkip(unittest.TestCase):

    def _scored(self, dense, bm25, **kw):
        r = _result(0.9, chunk_id="c1")
        r["semantic_score"] = dense
        r["keyword_score"] = bm25
        r.update(kw)
        return r

    def test_both_channels_near_zero_skips_answer_llm(self):
        llm = FakeLLM()
        search = FakeSearch([[self._scored(0.0, 0.0)]])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("what is the airspeed velocity of an unladen swallow",
                       profile={"grade": 10})

        self.assertEqual(out["trace"]["path"], "fast")
        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], REFUSAL_ANSWER)
        # Cleanup ran, but the ANSWER stream was skipped: no stream calls.
        self.assertEqual(len(llm.stream_calls), 0)
        self.assertEqual(len(_calls_with_prop(llm, "search_query")), 1)
        self.assertEqual(out["trace"]["evidence"]["reason"],
                         "both_near_zero")

    def test_empty_results_skip_without_answer_llm(self):
        llm = FakeLLM()
        search = FakeSearch([[]])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("obscure unrelated query", profile={"grade": 10})
        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], REFUSAL_ANSWER)
        self.assertEqual(len(llm.stream_calls), 0)
        self.assertEqual(out["trace"]["evidence"]["reason"], "no_results")

    def test_dense_hit_alone_never_skips(self):
        """BM25 empty but dense cosine healthy -> answer, do not skip."""
        llm = FakeLLM(answer="ok")
        search = FakeSearch([[self._scored(0.42, None)]])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("photosynthesis question", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(len(llm.stream_calls), 1)

    def test_bm25_hit_alone_never_skips(self):
        """Dense ~0 but BM25 matched -> answer, do not skip."""
        llm = FakeLLM(answer="ok")
        search = FakeSearch([[self._scored(0.0, 4.5)]])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("le chatelier question", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(len(llm.stream_calls), 1)

    def test_missing_score_fields_never_skip(self):
        """Results without dense/BM25 score fields are undecidable ->
        answer anyway (never veto on absent data)."""
        llm = FakeLLM(answer="ok")
        search = FakeSearch([[_result(-9.0)]])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("some query", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(len(llm.stream_calls), 1)
        self.assertEqual(out["trace"]["evidence"]["reason"],
                         "no_score_fields")

    def test_near_zero_helper_unit(self):
        skip, info = _near_zero_evidence(
            [self._scored(0.01, 0.2)], dense_eps=0.05, bm25_eps=0.5)
        self.assertTrue(skip)
        skip, _ = _near_zero_evidence(
            [self._scored(0.4, 0.2)], dense_eps=0.05, bm25_eps=0.5)
        self.assertFalse(skip)
        skip, info = _near_zero_evidence([], dense_eps=0.05, bm25_eps=0.5)
        self.assertTrue(skip)
        self.assertEqual(info["reason"], "no_results")

    def test_merge_balanced_round_robin(self):
        q1 = [_result(0.9, chunk_id="a1"), _result(0.8, chunk_id="a2"),
              _result(0.7, chunk_id="a3")]
        q2 = [_result(0.6, chunk_id="b1"), _result(0.5, chunk_id="b2")]
        out = _merge_balanced([q1, q2], 4)
        self.assertEqual([r["chunk_id"] for r in out],
                         ["a1", "b1", "a2", "b2"])


# ── 5. <=10s failover cap in agent/llm_client.py ─────────────────────────────

class _FailoverTestBase(unittest.TestCase):
    """Fake clock: time.sleep advances time.monotonic so the wall-clock
    failover budget is exercised deterministically (no real sleeping)."""

    def setUp(self):
        self._old_harness = llm_client._harness
        self._old_pool = llm_client._pool
        self.clock = [1000.0]
        self.sleeps: list[float] = []
        self._patches = [
            mock.patch("time.sleep", side_effect=self._fake_sleep),
            mock.patch("time.monotonic", side_effect=lambda: self.clock[0]),
        ]
        for p in self._patches:
            p.start()
        llm_client._harness = FakeHarness

    def tearDown(self):
        for p in self._patches:
            p.stop()
        llm_client._harness = self._old_harness
        llm_client._pool = self._old_pool

    def _fake_sleep(self, seconds):
        self.sleeps.append(float(seconds))
        self.clock[0] += float(seconds)


class TestFailoverCap(_FailoverTestBase):

    def _always_503(self, api_key, model, *args, **kwargs):
        raise _http_error(503, b"backend unavailable")

    def test_total_retry_sleep_capped_at_10s_and_fails_over(self):
        lim = FakeLimiter(0)
        llm_client._pool = FakePool([(lim, 0.0)] * 60)
        attempted_models = []

        def fake_call(api_key, model, *args, **kwargs):
            attempted_models.append(model)
            return self._always_503(api_key, model, *args, **kwargs)

        with mock.patch.object(llm_client, "_call_api",
                               side_effect=fake_call):
            with self.assertRaises(RuntimeError):
                llm_client._gemini_generate("hello")

        total_sleep = sum(self.sleeps)
        self.assertLessEqual(
            total_sleep, llm_client.FAILOVER_WAIT_BUDGET_S + 1e-9,
            f"total failover sleep {total_sleep}s exceeds 10s budget")
        # Short backoff only: no single sleep anywhere near the old
        # 15s/30s/60s harness ladder.
        self.assertTrue(self.sleeps)
        self.assertLessEqual(max(self.sleeps),
                             llm_client.FAILOVER_BACKOFF_MAX_S
                             + llm_client.FAILOVER_BACKOFF_JITTER_S + 1e-9)
        # It failed over to the next model instead of camping on one.
        self.assertGreaterEqual(len(set(attempted_models)), 2)

    def test_pool_cooldown_wait_skipped_when_over_budget(self):
        """A 60s pool cooldown wait must NOT be slept; the call fails over
        to the next model immediately."""
        lim_a = FakeLimiter(0, key="key-a-aaaaaa")
        lim_b = FakeLimiter(1, key="key-b-bbbbbb")
        # First pick (model 1) reports a huge cooldown wait; every later
        # pick is instant but the API keeps 503ing.
        llm_client._pool = FakePool(
            [(lim_a, 60.0)] + [(lim_b, 0.0)] * 60)
        attempted_models = []

        def fake_call(api_key, model, *args, **kwargs):
            attempted_models.append(model)
            return self._always_503(api_key, model, *args, **kwargs)

        with mock.patch.object(llm_client, "_call_api",
                               side_effect=fake_call):
            with self.assertRaises(RuntimeError):
                llm_client._gemini_generate("hello")

        self.assertNotIn(60.0, self.sleeps)
        self.assertTrue(all(s <= llm_client.FAILOVER_WAIT_BUDGET_S
                            for s in self.sleeps))
        self.assertLessEqual(sum(self.sleeps),
                             llm_client.FAILOVER_WAIT_BUDGET_S + 1e-9)
        # model 1 was skipped via wait-skip (its 60s cooldown never slept);
        # only the next model reached the API.
        self.assertNotIn(llm_client.DEFAULT_MODEL, attempted_models)
        self.assertIn("m-lite", attempted_models)


if __name__ == "__main__":
    unittest.main()
