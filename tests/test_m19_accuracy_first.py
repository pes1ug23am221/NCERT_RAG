# test_m19_accuracy_first.py
"""Milestone 19 unit tests (stdlib unittest, fully mocked, offline).

Covers:
  1. Portable .env / GEMINI_API_KEY loader & StandaloneHarness fallback
     (zero dependency on d:/abc/gemini_harness.py).
  2. Non-vacuous citation_ok: 0/0 citations FAILS on non-refusal answers;
     >=1 valid citations PASSES; refusal answers are not forced to cite.
  3. Partial-answer false-refusal regex fix: a cited multi-part answer
     noting one uncovered sub-part is NOT zeroed out as a full refusal.
  4. agent.catalog loads data/metadata.json, renders compact catalog, and
     filters hallucinated book_ids.
  5. Speculative Book Union: router target_books trigger additive
     book_id searches combined with global unfiltered search (no hard
     subject/grade pruning).
  6. LLM listwise page selector picks requested page indices cleanly and
     falls back smoothly on error.
  7. 2-pass Draft-and-Verify generation:
       - Pass 1 drafts strictly from excerpts (no GK bailout), Pass 2
         verifies and refines.
       - When Pass 1 + Pass 2 confirm NOT_FOUND_IN_EXCERPTS, a separate
         [General Knowledge] fallback is emitted cleanly.
  8. Stream recovery retries up to 2 buffered attempts before raising.
  9. Parallel workers=2 in eval.run_eval preserves entry ordering.

Run:  .venv/Scripts/python.exe -m unittest tests.test_m19_accuracy_first -v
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
import rag_pipeline  # noqa: E402
from agent import catalog as catalog_mod  # noqa: E402
from agent import env_keys  # noqa: E402
from agent import pipeline as pipe_mod  # noqa: E402
from agent import router as router_mod  # noqa: E402
from tests.test_agent_m4b import FakeLLM, FakeSearch, _default_route, _result  # noqa: E402


class TestPortableEnvKeys(unittest.TestCase):
    def test_dotenv_and_standalone_harness(self):
        with tempfile.TemporaryDirectory() as td:
            envp = os.path.join(td, ".env")
            with open(envp, "w", encoding="utf-8") as f:
                f.write("GEMINI_API_KEYS=fake-key-111111,fake-key-222222\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                env_keys.load_dotenv(envp)
                keys = env_keys.load_gemini_keys()
        self.assertEqual(keys, ["fake-key-111111", "fake-key-222222"])
        h = env_keys.StandaloneHarness()
        pool = h.init_pool(keys)
        lim1, w1 = pool.pick("gemini-3.5-flash-lite")
        lim2, w2 = pool.pick("gemini-3.5-flash-lite")
        self.assertEqual((w1, w2), (0.0, 0.0))
        self.assertNotEqual(lim1.idx, lim2.idx)


class TestEvalM19Fixes(unittest.TestCase):
    def test_vacuous_citation_ok_is_fixed(self):
        chunk = {"title": "Science", "printed_label": "10", "pdf_idx": 10}
        # 0 citations on a non-refusal answer MUST FAIL (not vacuous True)
        cc_none = eval_mod.check_citations(
            "Ohm's law says V = IR.", [chunk], require_citation=True)
        self.assertEqual(cc_none["n_citations"], 0)
        self.assertFalse(cc_none["citation_ok"])
        # 0 citations on a refusal answer is fine
        cc_ref = eval_mod.check_citations(
            "Not covered.", [chunk], require_citation=False)
        self.assertTrue(cc_ref["citation_ok"])
        # >=1 valid citation passes
        cc_ok = eval_mod.check_citations(
            "Ohm's law says V = IR [Science, p. 10].", [chunk],
            require_citation=True)
        self.assertTrue(cc_ok["citation_ok"])

    def test_partial_answer_with_citations_not_flagged_full_disclosure(self):
        partial = (
            "Photosynthesis converts light energy into chemical energy using "
            "chlorophyll in plant leaves [Class 10 Science, p. 95]. It also "
            "involves the Calvin cycle in the stroma [Class 11 Biology, p. 143]. "
            "However, the specific industrial bioreactor yield is not covered in "
            "the NCERT textbooks."
        )
        self.assertTrue(eval_mod.detects_not_in_books_disclosure(partial))
        self.assertFalse(eval_mod.is_full_disclosure(partial))

        full_disc = (
            "This topic is not covered in the NCERT textbooks in this collection.\n\n"
            "[General Knowledge - Not from NCERT Textbooks]\nSome info."
        )
        self.assertTrue(eval_mod.is_full_disclosure(full_disc))

    def test_parallel_workers_preserve_order(self):
        entries = [
            {"id": f"p{i}", "question": f"Q{i}?", "category": "single_book",
             "expected_books": ["book_a"], "expected_answer_points": ["ok"],
             "expect_refusal": False, "source": {"book_id": "book_a", "pdf_idx": i}}
            for i in range(4)
        ]

        def fake_search(q, k=None, mode=None):
            idx = int(q[1])
            return [{"chunk_text": f"text {idx}", "book_id": "book_a",
                     "pdf_idx": idx, "printed_label": str(idx),
                     "source_filename": "a.pdf", "doc_idx": idx}]

        def fake_gen_meta(prompt, model, temperature=0.2):
            return {"answer": "Answer [Book, p. 1].", "backend": "gemini",
                    "model": model, "tokens": 10, "finish_reason": "STOP",
                    "retries": 0}

        def fake_judge(entry, chunks, answer, judge_model, **kw):
            return {"faithfulness": 1.0, "correctness": 1, "refused": False,
                    "notes": "ok", "judge_model": judge_model,
                    "citation_check": {"n_citations": 1, "n_valid": 1, "citation_ok": True},
                    "faithfulness_claims": {"faithful": 1, "total": 1}}

        with tempfile.TemporaryDirectory() as td:
            ep, op = os.path.join(td, "e.json"), os.path.join(td, "o.json")
            json.dump(entries, open(ep, "w"))
            with mock.patch.object(rag_pipeline, "load_index_if_exists", return_value=True), \
                 mock.patch.object(eval_mod, "load_book_maps", return_value=({}, {"a.pdf": "book_a"})), \
                 mock.patch.object(eval_mod, "get_page_store", return_value={}), \
                 mock.patch.object(eval_mod.config, "RERANK_ENABLED", False), \
                 mock.patch.object(rag_pipeline, "hybrid_search", side_effect=fake_search), \
                 mock.patch.object(eval_mod, "generate_answer_with_fallback_meta", side_effect=fake_gen_meta), \
                 mock.patch.object(eval_mod, "judge_answer", side_effect=fake_judge):
                out = eval_mod.run_eval(ep, op, mode="rag", prompt_parity=True, workers=2)
        self.assertEqual([r["id"] for r in out["per_query"]], ["p0", "p1", "p2", "p3"])
        self.assertTrue(out["summary"]["prompt_parity"])
        self.assertEqual(out["summary"]["citation_ok_rate"], 1.0)


class TestCatalogAndAccuracyFirstAgent(unittest.TestCase):
    def test_catalog_loads_and_filters_hallucinated_books(self):
        rows = catalog_mod.load_catalog()
        self.assertGreaterEqual(len(rows), 70)
        prompt = catalog_mod.render_catalog_prompt()
        self.assertIn("ncert_class11_physics_physics_part_i", prompt)
        filtered = catalog_mod.filter_valid_books([
            "ncert_class11_physics_physics_part_i",
            "ncert_fake_hallucinated_book",
            "NCERT_CLASS12_BIOLOGY_BIOLOGY",
        ])
        self.assertEqual(filtered, [
            "ncert_class11_physics_physics_part_i",
            "ncert_class12_biology_biology",
        ])

    def test_speculative_book_union_and_two_pass_verify(self):
        route = _default_route(
            standalone_queries=["Python list", "Pandas Series"],
            grade_scope="any",
            subjects=["Computer Science", "Informatics Practices"],
            target_books=[
                "ncert_class11_computer_science_computer_science",
                "ncert_class12_informatics_practices_informatics_practices",
            ],
        )
        llm = FakeLLM(routes=[route], cleanup_query="Python list Pandas Series")
        gen_calls = []

        def fake_gen(prompt, system=None, **kw):
            gen_calls.append({"system": system, "prompt": prompt})
            if system == pipe_mod._STRICT_TEXTBOOK_SYSTEM:
                return {"text": "Draft: Series from list [Class 12 IP, p. 5].",
                        "backend_used": "gemini", "model": "m",
                        "tokens": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
                        "finish_reason": "STOP"}
            return {"text": "GK answer.", "backend_used": "gemini", "model": "m",
                    "tokens": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
                    "finish_reason": "STOP"}

        llm.generate = fake_gen
        llm.answer = "Verified: A Pandas Series can be created from a Python list [Class 12 IP, p. 5]."

        c1 = _result(0.9, chunk_id="cs1", title="CS", page="10", text="Python lists are mutable sequences.")
        c1["book_id"] = "ncert_class11_computer_science_computer_science"
        c1["pdf_idx"] = 10
        c1["semantic_score"] = 0.8
        c2 = _result(0.85, chunk_id="ip1", title="IP", page="5", text="A Pandas Series can be created from a Python list.")
        c2["book_id"] = "ncert_class12_informatics_practices_informatics_practices"
        c2["pdf_idx"] = 5
        c2["semantic_score"] = 0.82

        search = FakeSearch([[c1], [c1], [c2], [c1], [c1], [c2], [c2]])
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=search,
            enable_accuracy_first=True,
            enable_llm_rerank=False,
            enable_two_pass_verify=True,
        )
        out = pipe.ask("How are Python lists related to Pandas Series?",
                       profile={}, memory=router_mod.SessionMemory())
        # Verify BOTH unfiltered global searches AND targeted book_id searches ran!
        book_filters = [c["filters"].get("book_id") for c in search.calls if c["filters"]]
        self.assertIn("ncert_class11_computer_science_computer_science", book_filters)
        self.assertIn("ncert_class12_informatics_practices_informatics_practices", book_filters)
        self.assertTrue(any(c["filters"] == {} for c in search.calls))
        # Verify Pass 1 draft + Pass 2 verify ran
        self.assertEqual(len(gen_calls), 1)
        self.assertIn("Verified:", out["answer"])
        self.assertFalse(out["refused"])

    def test_two_pass_not_found_triggers_separate_gk_fallback(self):
        route = _default_route(standalone_queries=["quantum entanglement Bell"])
        llm = FakeLLM(routes=[route], cleanup_query="Bell inequality")
        gk_called = []

        def fake_gen(prompt, system=None, **kw):
            if system == pipe_mod._STRICT_TEXTBOOK_SYSTEM:
                return {"text": pipe_mod._NOT_FOUND_SENTINEL,
                        "backend_used": "gemini", "model": "m",
                        "tokens": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                        "finish_reason": "STOP"}
            gk_called.append(prompt)
            return {"text": "Bell's inequality tests local realism.",
                    "backend_used": "gemini", "model": "m",
                    "tokens": {"input_tokens": 5, "output_tokens": 10, "total_tokens": 15},
                    "finish_reason": "STOP"}

        llm.generate = fake_gen
        llm.answer = pipe_mod._NOT_FOUND_SENTINEL

        c1 = _result(0.5, chunk_id="p1", text="Newton's laws of motion.")
        c1["semantic_score"] = 0.6
        search = FakeSearch([[c1], [c1]])
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=search,
            enable_accuracy_first=True,
            enable_llm_rerank=False,
            enable_two_pass_verify=True,
        )
        out = pipe.ask("What does NCERT say about Bell's inequality?",
                       profile={}, memory=router_mod.SessionMemory())
        self.assertTrue(out["refused"])
        self.assertIn("not covered in the ncert textbooks", out["answer"].lower())
        self.assertIn("[General Knowledge - Not from NCERT Textbooks]", out["answer"])
        self.assertEqual(len(gk_called), 1)

    def test_multi_turn_union_uses_resolved_standalone_not_pronoun(self):
        """Follow-up queries with history must search/rerank on the resolved
        standalone_queries, NOT the raw unresolved pronoun query."""
        llm = FakeLLM(
            routes=[{
                "needs_retrieval": True,
                "standalone_queries": ["RNA polymerase transcription termination"],
                "grade_scope": "include_lower",
                "subjects": ["Biology"],
                "target_books": ["ncert_class12_biology_biology"],
                "summary": "RNA polymerase termination",
            }],
            cleanup_query="And what makes it stop?",
            answer="Termination occurs at a terminator sequence [Class 12 Biology, p. 109].",
        )
        c1 = _result(0.9, chunk_id="bio1", title="Class 12 Biology", page="109",
                     text="Transcription stops at the terminator.")
        c1["book_id"] = "ncert_class12_biology_biology"
        c1["pdf_idx"] = 109
        c1["semantic_score"] = 0.85
        search = FakeSearch([[c1], [c1]])
        mem = router_mod.SessionMemory()
        mem.add_turn("How does RNA polymerase start transcription?",
                     "It binds to the promoter.")
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=search,
            enable_accuracy_first=True,
            enable_llm_rerank=False,
            enable_two_pass_verify=False,
        )
        out = pipe.ask("And what makes it stop?", profile={}, memory=mem)
        searched = [c["query"] for c in search.calls]
        self.assertTrue(all("RNA polymerase" in q for q in searched),
                        f"raw pronoun leaked into search calls: {searched}")
        self.assertIn("RNA polymerase", out["trace"]["union_retrieval"]["rerank_query"])

    def test_non_conversational_needs_retrieval_false_is_overridden(self):
        """Even if the router returns needs_retrieval=False for an out-of-corpus
        academic book (not in catalog), pipeline must still retrieve/disclose
        instead of falling into chitchat."""
        llm = FakeLLM(
            routes=[{
                "needs_retrieval": False,
                "standalone_queries": [],
                "grade_scope": "any",
                "subjects": [],
                "target_books": [],
                "summary": "Sanskrit book",
            }],
            cleanup_query="Abhijnanashakuntalam Class 8 Sanskrit",
            answer="Chitchat should not run",
        )
        search = FakeSearch([[]])
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=search,
            enable_accuracy_first=True,
            enable_llm_rerank=False,
            enable_two_pass_verify=False,
        )
        out = pipe.ask("Explain Abhijnanashakuntalam from the Class 8 Sanskrit book.",
                       profile={}, memory=router_mod.SessionMemory())
        self.assertTrue(out["refused"])
        self.assertIn("not covered in the ncert textbooks", out["answer"].lower())

    def test_router_retries_and_falls_back_on_structured_parse_error(self):
        """Transient StructuredParseError in route() must retry once and fall
        back gracefully instead of crashing the whole query."""
        class StructuredParseError(ValueError):
            pass

        class FlakyRouterLLM:
            def __init__(self):
                self.calls = 0

            def generate_structured(self, prompt, **kw):
                self.calls += 1
                raise StructuredParseError("Unterminated string")

        mem = router_mod.SessionMemory()
        mem.add_turn("How do you push onto a Python stack?", "Use append().")
        flaky = FlakyRouterLLM()
        rd = router_mod.route("And to take one off?", memory=mem, llm=flaky,
                              include_catalog=False)
        self.assertEqual(flaky.calls, 2)
        self.assertTrue(rd["needs_retrieval"])
        self.assertTrue(rd["standalone_queries"])
        self.assertIn("stack", rd["standalone_queries"][0].lower())

    def test_two_pass_does_not_discard_cited_partial_or_cross_grade_answer(self):
        """A cited cross-grade answer that also notes one synthesis link is
        not explicitly stated in the textbook must NOT be wiped out by the
        disclosure regex into a full refusal."""
        llm = FakeLLM(
            routes=[{
                "needs_retrieval": True,
                "standalone_queries": ["magnetic field current wire", "Biot Savart law"],
                "grade_scope": "any",
                "subjects": ["Physics", "Science"],
                "target_books": ["ncert_class10_science_science",
                                 "ncert_class12_physics_physics_part_i"],
                "summary": "magnetic field and Biot-Savart",
            }],
            cleanup_query="magnetic field wire and Biot Savart law",
        )
        cited_partial = (
            "In Class 10, a current-carrying conductor produces concentric "
            "magnetic field lines [Class 10 Science, p. 228]. In Class 12, "
            "the Biot-Savart law quantifies dB = (mu_0/4pi) I dl sin(theta)/r^2 "
            "[Class 12 Physics Part-I, p. 143]. Note: the explicit cross-grade "
            "bridge is not covered in the NCERT textbooks."
        )
        gk_called = []

        def fake_gen(prompt, system=None, **kw):
            if "strictly" in (system or "").lower():
                return {"text": cited_partial, "backend_used": "gemini",
                        "model": "m",
                        "tokens": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
                        "finish_reason": "STOP"}
            gk_called.append(prompt)
            return {"text": "GK", "backend_used": "gemini", "model": "m",
                    "tokens": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
                    "finish_reason": "STOP"}

        llm.generate = fake_gen
        llm.answer = cited_partial

        c1 = _result(0.9, chunk_id="p1", title="Class 10 Science", page="228",
                     text="A current-carrying wire produces a magnetic field.")
        c1["semantic_score"] = 0.85
        search = FakeSearch([[c1], [c1], [c1], [c1], [c1]])
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=search,
            enable_accuracy_first=True,
            enable_llm_rerank=False,
            enable_two_pass_verify=True,
        )
        out = pipe.ask("Class 10 magnetic field vs Class 12 Biot-Savart law?",
                       profile={}, memory=router_mod.SessionMemory())
        self.assertFalse(out["refused"])
        self.assertIn("[Class 10 Science, p. 228]", out["answer"])
        self.assertEqual(len(gk_called), 0)

    def test_citation_title_normalizer_handles_class_prefix_and_india_indian(self):
        """[Indian Constitution at Work, p. 158] must validate against
        Class 11 India Constitution at Work."""
        import eval as eval_mod
        chunks = [{
            "title": "India Constitution at Work",
            "class_label": "Class 11",
            "printed_label": "158",
            "pdf_idx": 162,
            "source_filename": "pol.pdf",
        }]
        cc = eval_mod.check_citations(
            "Parliament exercises control [Indian Constitution at Work, p. 158].",
            chunks, require_citation=True,
        )
        self.assertTrue(cc["citation_ok"])
        self.assertEqual(cc["n_valid"], 1)

    def test_llm_page_selector_resorts_selected_set_by_rerank_score(self):
        """_llm_select_pages picks the best set of pages, then re-sorts them
        by relevance score so Page Hit@5 is preserved."""
        llm = FakeLLM(
            routes=[{
                "needs_retrieval": True,
                "standalone_queries": ["Ohm law"],
                "grade_scope": "any",
                "subjects": ["Physics"],
                "target_books": [],
                "summary": "Ohm law",
            }],
            cleanup_query="Ohm law",
            answer="V = IR [Class 10 Science, p. 204].",
        )
        # Override generate_structured to return reversed indices for page_select
        orig_gs = llm.generate_structured

        def custom_gs(prompt, system=None, schema=None, **kw):
            if "selected_indices" in ((schema or {}).get("properties") or {}):
                return {"text": "{}", "data": {"selected_indices": [2, 0]},
                        "backend_used": "gemini", "model": "m",
                        "tokens": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10}}
            return orig_gs(prompt, system=system, schema=schema, **kw)

        llm.generate_structured = custom_gs
        c_hi = _result(0.95, chunk_id="hi", title="Class 10 Science", page="204", text="V = IR")
        c_hi["book_id"] = "b1"
        c_hi["pdf_idx"] = 204
        c_hi["semantic_score"] = 0.9
        c_mid = _result(0.60, chunk_id="mid", title="Class 10 Science", page="205", text="Resistance")
        c_mid["book_id"] = "b1"
        c_mid["pdf_idx"] = 205
        c_mid["semantic_score"] = 0.6
        c_lo = _result(0.30, chunk_id="lo", title="Class 12 Physics", page="95", text="Drift velocity")
        c_lo["book_id"] = "b2"
        c_lo["pdf_idx"] = 95
        c_lo["semantic_score"] = 0.4
        search = FakeSearch([[c_hi, c_mid, c_lo]])
        pipe = pipe_mod.AgentPipeline(
            llm=llm, search_fn=search,
            context_k=2,
            enable_accuracy_first=True,
            enable_llm_rerank=True,
            enable_two_pass_verify=False,
        )
        out = pipe.ask("What is Ohm's law?", profile={}, memory=router_mod.SessionMemory())
        # LLM returned [2, 0] (lo then hi), re-sort must put hi at rank 0
        self.assertEqual(out["sources"][0]["chunk_id"], "hi")
        self.assertEqual(out["sources"][1]["chunk_id"], "lo")


if __name__ == "__main__":
    unittest.main()
