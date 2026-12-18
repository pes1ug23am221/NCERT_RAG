# test_v3_pipeline_m11.py
"""Milestone 11 unit tests (stdlib unittest, fully mocked).

No network, no Gemini keys, no LM Studio, no FAISS/BM25 indices, no d:/abc.
``agent.llm_client`` is never imported: FakeLLM/FakeSearch are injected.

Proves the five agreed M11 pipeline fixes:

  1. TinyBERT REJECT/ACCEPT veto DELETED: config exposes no
     AGENT_ACCEPT/REJECT thresholds, pipeline threshold kwargs are
     ignored, and arbitrarily negative reranker scores still produce an
     answer (never a veto).
  2. Disclose-and-answer fallback: the answer system prompt forces the
     exact "not covered in the NCERT textbooks in this collection"
     disclosure plus a labeled [General Knowledge - Not from NCERT
     Textbooks] section; the only canned skip is near-zero evidence.
  3. LLM query cleanup: router_mod.cleanup_search_query strips profile
     chatter / fixes typos+Hinglish for FAISS+BM25 retrieval while the
     answer prompt keeps the ORIGINAL query + student profile; router
     triggers fire on memory+elliptical, multi-part and cross-class
     intent.
  4. Generous context: config.TOP_K == ANSWER_CONTEXT_K == 12 and the
     answer context is a balanced round-robin merge across sub-queries.
  5. Grounded arithmetic + synthesis: the prompt requires step-by-step
     formula application with [Book, p. N] and a labeled
     [Synthesis / Connecting Note] for cross-book answers.

Run:  .venv/Scripts/python.exe -m unittest tests.test_v3_pipeline_m11 -v
"""

import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
from agent import router as router_mod          # noqa: E402
from agent import pipeline as pipe_mod          # noqa: E402
from agent.pipeline import (AgentPipeline, DISCLOSURE_ANSWER,  # noqa: E402
                            REFUSAL_ANSWER, _near_zero_evidence,
                            _merge_balanced, _router_triggers,
                            _explicit_classes, _filters_for_query,
                            _scope_stripped_query,
                            _ANSWER_SYSTEM, _build_answer_prompt)

from tests.test_agent_m4b import (FakeLLM, FakeSearch, _result,  # noqa: E402
                                  _default_route, _calls_with_prop)


# ── 1. TinyBERT veto deleted ─────────────────────────────────────────────────

class TestVetoDeleted(unittest.TestCase):

    def test_config_has_no_tinybert_thresholds(self):
        for name in ("AGENT_ACCEPT_THRESHOLD", "AGENT_REJECT_THRESHOLD",
                     "AGENT_SUFFICIENCY_THRESHOLD"):
            self.assertFalse(hasattr(config, name),
                             f"config.{name} must be removed in M11")

    def test_pipeline_has_no_threshold_attributes(self):
        pipe = AgentPipeline(llm=FakeLLM(), search_fn=FakeSearch([[]]))
        self.assertIsNone(pipe.accept_threshold)
        self.assertIsNone(pipe.reject_threshold)
        self.assertIsNone(pipe.threshold)

    def test_arbitrarily_negative_scores_never_veto(self):
        llm = FakeLLM(routes=[_default_route()])
        search = FakeSearch([[_result(-42.0, chunk_id="neg")]])
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             accept_threshold=0.5, reject_threshold=-0.5)
        out = pipe.ask("some question", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(out["answer"], "Answer.")
        self.assertEqual(len(llm.stream_calls), 1)


# ── 2. Disclose-and-answer fallback ──────────────────────────────────────────

class TestDiscloseAndAnswer(unittest.TestCase):

    def test_canned_skip_is_exact_disclosure_line(self):
        self.assertEqual(DISCLOSURE_ANSWER, REFUSAL_ANSWER)
        self.assertIn("not covered in the NCERT textbooks",
                      DISCLOSURE_ANSWER)

    def test_prompt_requires_disclosure_then_gk_label(self):
        p = _ANSWER_SYSTEM
        self.assertIn("This topic is not covered in the NCERT textbooks "
                      "in this collection.", p)
        self.assertIn("[General Knowledge - Not from NCERT Textbooks]", p)

    def test_near_zero_skip_returns_disclosure_without_answer_llm(self):
        llm = FakeLLM()
        r = _result(0.9)
        r["semantic_score"] = 0.001
        r["keyword_score"] = 0.0
        search = FakeSearch([[r]])
        pipe = AgentPipeline(llm=llm, search_fn=search)
        out = pipe.ask("obscure", profile={"grade": 10})
        self.assertTrue(out["refused"])
        self.assertEqual(out["answer"], DISCLOSURE_ANSWER)
        self.assertEqual(len(llm.stream_calls), 0)

    def test_single_channel_hit_never_skips(self):
        for dense, bm25 in ((0.5, None), (None, 2.0)):
            llm = FakeLLM(answer="ans")
            r = _result(0.9)
            r["semantic_score"] = dense
            r["keyword_score"] = bm25
            search = FakeSearch([[r]])
            pipe = AgentPipeline(llm=llm, search_fn=search)
            out = pipe.ask("q", profile={"grade": 10})
            self.assertFalse(out["refused"], (dense, bm25))
            self.assertEqual(len(llm.stream_calls), 1)


# ── 3. LLM query cleanup ─────────────────────────────────────────────────────

class TestQueryCleanup(unittest.TestCase):

    def test_cleanup_strips_profile_chatter_for_search_only(self):
        original = ("I am a Class 11 Biology student. "
                    "Explain the role of a salt bridge in a cell.")
        cleaned = "salt bridge role galvanic cell"
        llm = FakeLLM(cleanup_query=cleaned,
                      routes=[_default_route()])
        search = FakeSearch([[_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             enable_fast_path=False)
        out = pipe.ask(original, profile={"grade": 11,
                                          "subject": "Biology"})
        # The cleanup call happened exactly once...
        clean_calls = _calls_with_prop(llm, "search_query")
        self.assertEqual(len(clean_calls), 1)
        self.assertIn(original, clean_calls[0]["prompt"])
        # ...and trace records both forms.
        self.assertEqual(out["trace"]["query_cleanup"]["original"],
                         original)
        self.assertEqual(out["trace"]["query_cleanup"]["search_query"],
                         cleaned)
        self.assertTrue(out["trace"]["query_cleanup"]["changed"])
        # The answer prompt keeps the ORIGINAL query + profile.
        prompt = llm.stream_calls[0]["prompt"]
        self.assertIn(original, prompt)
        self.assertIn("class=11", prompt.lower())

    def test_cleanup_normalizes_typos_and_hinglish(self):
        """The cleanup LLM receives the raw Hinglish/typo message; the
        search query it returns is what retrieval uses."""
        llm = FakeLLM(cleanup_query="Faraday law electromagnetic induction",
                      routes=[_default_route()])
        search = FakeSearch([[_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             enable_fast_path=False)
        out = pipe.ask("Faraday ka law kya hai?",
                       profile={"grade": 12})
        self.assertFalse(out["refused"])
        # Router path searches standalone queries; the cleanup result is
        # recorded in the trace for the speculative/raw retrieval.
        self.assertEqual(
            out["trace"]["query_cleanup"]["search_query"],
            "Faraday law electromagnetic induction")

    def test_cleanup_failure_falls_back_to_raw_query(self):
        class BoomLLM(FakeLLM):
            def generate_structured(self, prompt, system=None,
                                    schema=None, **kw):
                if "search_query" in ((schema or {})
                                      .get("properties") or {}):
                    raise RuntimeError("gemini down")
                return super().generate_structured(
                    prompt, system=system, schema=schema, **kw)

        llm = BoomLLM(routes=[_default_route()])
        search = FakeSearch([[_result(0.9)]])
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             enable_fast_path=False)
        out = pipe.ask("raw query stays", profile={"grade": 10})
        self.assertFalse(out["refused"])
        self.assertEqual(out["trace"]["query_cleanup"]["search_query"],
                         "raw query stays")
        self.assertFalse(out["trace"]["query_cleanup"]["changed"])

    def test_router_mod_cleanup_search_query_helper(self):
        llm = FakeLLM(cleanup_query="clean search terms")
        q = router_mod.cleanup_search_query("I am a student. wat is X?",
                                            llm=llm)
        self.assertEqual(q, "clean search terms")
        # failure -> stripped original, never raises
        class BadLLM:
            def generate_structured(self, *a, **kw):
                raise RuntimeError("down")
        q2 = router_mod.cleanup_search_query("  keep me  ", llm=BadLLM())
        self.assertEqual(q2, "keep me")
        # empty cleaned -> original
        llm3 = FakeLLM(cleanup_query="")
        q3 = router_mod.cleanup_search_query("orig", llm=llm3)
        self.assertEqual(q3, "orig")


# ── 3b. Router trigger conditions ────────────────────────────────────────────

class TestM11Triggers(unittest.TestCase):

    def test_elliptical_followup_needs_nonempty_memory(self):
        mem = router_mod.SessionMemory()
        mem.add_turn("What is Le Chatelier's principle?", "It states ...")
        trig = _router_triggers("How does it apply there?", mem)
        self.assertIn("follow_up", trig)
        # EMPTY memory + same elliptical query -> NO follow_up trigger.
        trig2 = _router_triggers("How does it apply there?",
                                router_mod.SessionMemory())
        self.assertNotIn("follow_up", trig2)

    def test_multi_part_and_comparison_triggers(self):
        self.assertIn("multi_part",
                      _router_triggers("Compare Class 10 and 11 "
                                       "photosynthesis?", None))
        self.assertIn("multi_part",
                      _router_triggers("What is X? What is Y?", None))

    def test_cross_class_intent_triggers(self):
        self.assertIn("cross_grade",
                      _router_triggers("What does Class 10 Science say "
                                       "about photosynthesis?", None))
        self.assertIn("cross_grade",
                      _router_triggers("Explain the prerequisite from "
                                       "an earlier class", None))

    def test_plain_question_has_no_triggers(self):
        self.assertEqual(_router_triggers(
            "Why is the sky blue?", router_mod.SessionMemory()), [])


class TestExplicitClassFilters(unittest.TestCase):

    def test_explicit_classes_parsed(self):
        self.assertEqual(_explicit_classes("photosynthesis Class 10 Science"),
                         [10])
        self.assertEqual(_explicit_classes("compare class 10 and class 11"),
                         [10, 11])
        self.assertEqual(_explicit_classes("grade 12 physics std. 9"),
                         [9, 12])
        self.assertEqual(_explicit_classes("no class here"), [])
        self.assertEqual(_explicit_classes("class 99 out of range"), [])

    def test_filters_for_query_overrides_class_only(self):
        base = {"subject": ["Science"], "class": [11]}
        f = _filters_for_query(base, "photosynthesis Class 10 Science")
        self.assertEqual(f["class"], [10])
        self.assertEqual(f["subject"], ["Science"])
        f2 = _filters_for_query(base, "plain query")
        self.assertEqual(f2["class"], [11])

    def test_retrieve_applies_per_subquery_class(self):
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["photosynthesis Class 10 Science",
                                "photosynthesis Class 11 Biology"],
            grade_scope="any", subjects=["Science", "Biology"])])
        search = FakeSearch([[_result(0.9, chunk_id="c10")],
                             [_result(0.9, chunk_id="c11")]])
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             enable_fast_path=False)
        pipe.ask("compare class 10 and 11 photosynthesis",
                 profile={"grade": 12})
        self.assertEqual(search.calls[0]["filters"].get("class"), [10])
        self.assertEqual(search.calls[1]["filters"].get("class"), [11])

    def test_retrieve_strips_scope_words_from_search_text(self):
        """"photosynthesis Class 11 Biology" must search as plain
        "photosynthesis" -- the class/subject words are filter metadata
        and dilute the dense+BM25 match (eval v2-03 Calvin-cycle pages)."""
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["photosynthesis Class 10 Science",
                                "photosynthesis Class 11 Biology"],
            grade_scope="any", subjects=["Science", "Biology"])])
        search = FakeSearch([[_result(0.9, chunk_id="c10")],
                             [_result(0.9, chunk_id="c11")]])
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             enable_fast_path=False)
        pipe.ask("compare class 10 and 11 photosynthesis",
                 profile={"grade": 12})
        self.assertEqual(search.calls[0]["query"], "photosynthesis")
        self.assertEqual(search.calls[1]["query"], "photosynthesis")


class TestScopeStrippedQuery(unittest.TestCase):

    def test_strips_class_and_trailing_subject(self):
        self.assertEqual(
            _scope_stripped_query("photosynthesis Class 10 Science"),
            "photosynthesis")
        self.assertEqual(
            _scope_stripped_query("photosynthesis class 11 biology"),
            "photosynthesis")
        self.assertEqual(
            _scope_stripped_query("explain in class 12 physics"),
            "explain")

    def test_strips_multiple_mentions_and_filler(self):
        self.assertEqual(
            _scope_stripped_query(
                "compare photosynthesis in class 10 science "
                "and class 11 biology"),
            "compare photosynthesis")

    def test_plain_query_untouched_and_empty_falls_back(self):
        self.assertEqual(_scope_stripped_query("why is the sky blue"),
                         "why is the sky blue")
        # Query that is ONLY a scope mention falls back to the original.
        self.assertEqual(_scope_stripped_query("class 10 science"),
                         "class 10 science")


# ── 4. Generous context (12 pages, balanced slots) ───────────────────────────

class TestGenerousContext(unittest.TestCase):

    def test_config_top_k_and_answer_context_k_are_12(self):
        self.assertEqual(config.TOP_K, 12)
        self.assertEqual(config.ANSWER_CONTEXT_K, 12)
        self.assertGreaterEqual(config.RERANK_KEEP_CHUNKS, 12)
        self.assertGreaterEqual(config.RERANK_TOP_K, 12)

    def test_pipeline_defaults_use_12(self):
        pipe = AgentPipeline(llm=FakeLLM(), search_fn=FakeSearch([[]]))
        self.assertEqual(pipe.context_k, 12)
        self.assertGreaterEqual(pipe.retrieval_k, 12)

    def test_balanced_merge_gives_each_subquery_slots(self):
        strong = [_result(0.99, chunk_id=f"s{i}") for i in range(6)]
        weak = [_result(0.01, chunk_id=f"w{i}") for i in range(3)]
        out = _merge_balanced([strong, weak], 8)
        ids = [r["chunk_id"] for r in out]
        # Round-robin: weak sub-query is not starved by the strong one.
        self.assertIn("w0", ids)
        self.assertIn("w1", ids)
        self.assertIn("w2", ids)
        self.assertEqual(len(out), 8)

    def test_answer_context_is_capped_at_context_k(self):
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q1", "q2"])])
        many = [[_result(0.9, chunk_id=f"a{i}") for i in range(10)],
                [_result(0.8, chunk_id=f"b{i}") for i in range(10)]]
        search = FakeSearch(many)
        pipe = AgentPipeline(llm=llm, search_fn=search,
                             enable_fast_path=False, context_k=4)
        out = pipe.ask("two part", profile={"grade": 10})
        self.assertEqual(len(out["sources"]), 4)
        # balanced: 2 slots per sub-query
        ids = [s["chunk_id"] for s in out["sources"]]
        self.assertEqual(sum(1 for i in ids if i.startswith("a")), 2)
        self.assertEqual(sum(1 for i in ids if i.startswith("b")), 2)


# ── 5. Grounded arithmetic + cross-book synthesis prompt ─────────────────────

class TestSynthesisPrompt(unittest.TestCase):

    def test_formula_application_required(self):
        p = _ANSWER_SYSTEM
        self.assertIn("APPLY the", p)
        self.assertIn("Show the substitution and working", p)
        self.assertIn("[Book Title, p. N]", p)

    def test_cross_book_synthesis_note_required(self):
        p = _ANSWER_SYSTEM
        self.assertIn("[Synthesis / Connecting Note]", p)
        self.assertIn("different", p.lower())

    def test_prompt_builder_includes_profile_and_history(self):
        ctx = [_result(0.9)]
        prompt = _build_answer_prompt(
            "q", ctx, history_note="User: earlier\nAssistant: reply",
            profile={"grade": 12, "subject": "Physics",
                     "stream": "Science"})
        self.assertIn("class=12", prompt)
        self.assertIn("Physics", prompt)
        self.assertIn("Conversation context:", prompt)
        self.assertIn("Student question: q", prompt)

    def test_near_zero_evidence_boundaries(self):
        r = _result(0.9)
        r["semantic_score"] = 0.04
        r["keyword_score"] = 0.4
        skip, _ = _near_zero_evidence([r])
        self.assertTrue(skip)
        r["keyword_score"] = 0.6
        skip, _ = _near_zero_evidence([r])
        self.assertFalse(skip)


if __name__ == "__main__":
    unittest.main()
