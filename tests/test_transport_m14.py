# test_transport_m14.py
"""Milestone 14 unit tests (stdlib unittest, fully mocked).

No network, no Gemini keys, no LM Studio, no FAISS/BM25 indices, no d:/abc.

Proves the M14 transport reliability + Gemini-only changes:
  1. In-band SSE error BEFORE first token fails over to the next model.
  2. In-band SSE error AFTER text raises StreamInterrupted; pipeline retries
     buffered and returns the full answer (never a half answer).
  3. Stream ending without finishReason is treated as interrupted (or fails
     over if no text was yielded).
  4. finishReason=MAX_TOKENS triggers a buffered retry with doubled
     max_output_tokens.
  5. ALLOW_LOCAL_LLM_FALLBACK=False (default) NEVER calls LM Studio across
     generate(), stream(), and eval.generate_answer_with_fallback().
  6. Gemma models are excluded from _model_order() failover in both
     agent.llm_client and gemini_client.
  7. Route trace entry carries a non-null router_model.
  8. rag_query() signature stays backward-compatible and routes through
     Gemini when config.RAG_BACKEND == "gemini" (default).
  9. Storm retry round runs once when all models fail before raising
     GeminiUnavailable.
 10. Non-streaming _call_api and gemini_client._call_model surface
     finish_reason.

Run:  .venv/Scripts/python.exe -m unittest tests.test_transport_m14 -v
"""

import inspect
import io
import json
import os
import sys
import unittest
from unittest import mock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import eval as eval_mod  # noqa: E402
import gemini_client  # noqa: E402
import rag_pipeline  # noqa: E402
import agent.llm_client as llm_client  # noqa: E402
from agent.pipeline import AgentPipeline  # noqa: E402
from agent.router import SessionMemory  # noqa: E402
from tests.test_agent_m4a import (  # noqa: E402
    FakeHarness,
    FakeLimiter,
    FakeNoKeysAvailable,
    FakePool,
)
from tests.test_agent_m4b import FakeLLM, FakeSearch, _default_route, _result  # noqa: E402


def _sse_resp(payloads):
    """Build a fake urllib HTTPResponse yielding SSE 'data: ...' lines."""
    lines = []
    for p in payloads:
        if isinstance(p, str):
            lines.append(f"data: {p}\n".encode("utf-8"))
        else:
            lines.append(f"data: {json.dumps(p)}\n".encode("utf-8"))
        lines.append(b"\n")
    buf = io.BytesIO(b"".join(lines))

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            return iter(buf)

    return _FakeResp()


def _text_chunk(text, finish=None, total_tokens=10):
    cand = {"content": {"parts": [{"text": text}]}}
    if finish is not None:
        cand["finishReason"] = finish
    return {
        "candidates": [cand],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": total_tokens - 5,
            "totalTokenCount": total_tokens,
        },
    }


def _err_chunk(code=503, status="UNAVAILABLE"):
    return {"error": {"code": code, "status": status, "message": "overloaded"}}


class M14HarnessBase(unittest.TestCase):
    def setUp(self):
        self._old_harness = llm_client._harness
        self._old_pool = llm_client._pool
        self._old_storm = llm_client.STORM_RETRY_ROUNDS
        self._old_gc_storm = gemini_client.STORM_RETRY_ROUNDS
        self._old_gc_harness = gemini_client._harness
        self._old_gc_pool = gemini_client._pool
        llm_client.STORM_RETRY_ROUNDS = 0
        gemini_client.STORM_RETRY_ROUNDS = 0
        self.sleep_patcher = mock.patch("time.sleep")
        self.sleep_patcher.start()
        llm_client._harness = FakeHarness
        llm_client._pool = FakePool([(FakeLimiter(0), 0.0)] * 20)

    def tearDown(self):
        self.sleep_patcher.stop()
        llm_client.STORM_RETRY_ROUNDS = self._old_storm
        gemini_client.STORM_RETRY_ROUNDS = self._old_gc_storm
        llm_client._harness = self._old_harness
        llm_client._pool = self._old_pool
        gemini_client._harness = self._old_gc_harness
        gemini_client._pool = self._old_gc_pool


class TestStreamInBandErrors(M14HarnessBase):
    def test_inband_error_before_text_fails_over_to_next_model(self):
        resp1 = _sse_resp([_err_chunk(503, "UNAVAILABLE")])
        resp2 = _sse_resp([_text_chunk("Complete answer.", finish="STOP", total_tokens=20)])
        seen_urls = []

        def fake_urlopen(req, timeout=20):
            seen_urls.append(req.full_url)
            return resp1 if len(seen_urls) == 1 else resp2

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            events = list(llm_client._stream_gemini(
                "hi", None, 0.0, 256, 20, None, 8192))

        self.assertEqual(len(seen_urls), 2)
        done = [e for e in events if e["type"] == "done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["text"], "Complete answer.")
        self.assertEqual(done[0]["finish_reason"], "STOP")
        self.assertEqual(done[0]["model"], "gemini-3.1-flash-lite")

    def test_inband_error_after_text_raises_stream_interrupted(self):
        resp = _sse_resp([_text_chunk("Based"), _err_chunk(503, "UNAVAILABLE")])
        with mock.patch("urllib.request.urlopen", return_value=resp):
            gen = llm_client._stream_gemini(
                "hi", None, 0.0, 256, 20, None, 8192)
            first = next(gen)
            self.assertEqual(first, {"type": "delta", "text": "Based"})
            with self.assertRaises(llm_client.StreamInterrupted):
                list(gen)

    def test_stream_public_api_emits_interrupted_error_event(self):
        resp = _sse_resp([_text_chunk("Half "), _err_chunk(503, "UNAVAILABLE")])
        with mock.patch("urllib.request.urlopen", return_value=resp), \
             mock.patch.object(llm_client, "_stream_lm_studio") as local_spy:
            events = list(llm_client.stream("hi"))

        local_spy.assert_not_called()
        err_events = [e for e in events if e["type"] == "error"]
        self.assertEqual(len(err_events), 1)
        self.assertTrue(err_events[0]["interrupted"])
        self.assertEqual([e for e in events if e["type"] == "done"], [])

    def test_eof_without_finish_reason_after_text_raises_interrupted(self):
        resp = _sse_resp([_text_chunk("Cut off mid")])
        with mock.patch("urllib.request.urlopen", return_value=resp):
            gen = llm_client._stream_gemini(
                "hi", None, 0.0, 256, 20, None, 8192)
            _ = next(gen)
            with self.assertRaises(llm_client.StreamInterrupted):
                list(gen)

    def test_eof_without_finish_reason_before_text_fails_over(self):
        resp1 = _sse_resp([{"usageMetadata": {"totalTokenCount": 0}}])
        resp2 = _sse_resp([_text_chunk("OK", finish="STOP", total_tokens=10)])
        calls = []

        def fake_urlopen(req, timeout=20):
            calls.append(req.full_url)
            return resp1 if len(calls) == 1 else resp2

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            events = list(llm_client._stream_gemini(
                "hi", None, 0.0, 256, 20, None, 8192))

        self.assertEqual(len(calls), 2)
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["finish_reason"], "STOP")

    def test_thought_parts_are_skipped_in_stream(self):
        resp = _sse_resp([
            {"candidates": [{"content": {"parts": [
                {"text": "secret thinking", "thought": True},
                {"text": "visible answer"},
            ]}, "finishReason": "STOP"}], "usageMetadata": {"totalTokenCount": 8}},
        ])
        with mock.patch("urllib.request.urlopen", return_value=resp):
            events = list(llm_client._stream_gemini(
                "hi", None, 0.0, 256, 20, None, 8192))
        self.assertEqual(events[-1]["text"], "visible answer")


class TestPipelineStreamRecovery(unittest.TestCase):
    def _make_llm(self, stream_events, generate_result=None, generate_exc=None):
        llm = FakeLLM(answer="unused")
        gen_calls = []

        def fake_stream(prompt, system=None, **kw):
            llm.stream_calls.append({"prompt": prompt, "system": system, **kw})
            for ev in stream_events:
                yield ev

        def fake_generate(prompt, system=None, **kw):
            gen_calls.append({"prompt": prompt, "system": system, **kw})
            if generate_exc is not None:
                raise generate_exc
            return generate_result

        llm.stream = fake_stream
        llm.generate = fake_generate
        llm._gen_calls = gen_calls
        return llm

    def test_interrupted_stream_retries_buffered_and_returns_full_answer(self):
        llm = self._make_llm(
            stream_events=[
                {"type": "delta", "text": "Based"},
                {"type": "error", "error": "in-band 503", "interrupted": True},
            ],
            generate_result={
                "text": "Based on the textbook, Ohm's law states V = IR.",
                "backend_used": "gemini",
                "model": "gemini-3.5-flash-lite",
                "tokens": {"input_tokens": 100, "output_tokens": 20,
                           "total_tokens": 120},
                "finish_reason": "STOP",
            },
        )
        pipe = AgentPipeline(llm=llm, search_fn=FakeSearch([[_result(0.9)]]))
        out = pipe.ask("What is Ohm's law?", profile={}, memory=SessionMemory())
        self.assertEqual(out["answer"],
                         "Based on the textbook, Ohm's law states V = IR.")
        self.assertEqual(len(llm._gen_calls), 1)
        ans_call = [c for c in out["trace"]["llm_calls"] if c["tag"] == "answer"][-1]
        self.assertTrue(ans_call["retried"])
        self.assertEqual(ans_call["finish_reason"], "STOP")

    def test_max_tokens_retries_with_doubled_output_budget(self):
        llm = self._make_llm(
            stream_events=[
                {"type": "delta", "text": "Partial..."},
                {"type": "done", "text": "Partial...",
                 "backend_used": "gemini", "model": "gemini-3.5-flash-lite",
                 "tokens": {"input_tokens": 10, "output_tokens": 2048,
                            "total_tokens": 2058},
                 "finish_reason": "MAX_TOKENS"},
            ],
            generate_result={
                "text": "Full complete answer.",
                "backend_used": "gemini",
                "model": "gemini-3.5-flash-lite",
                "tokens": {"input_tokens": 10, "output_tokens": 2500,
                           "total_tokens": 2510},
                "finish_reason": "STOP",
            },
        )
        pipe = AgentPipeline(llm=llm, search_fn=FakeSearch([[_result(0.9)]]))
        out = pipe.ask("List everything", profile={}, memory=SessionMemory())
        self.assertEqual(out["answer"], "Full complete answer.")
        self.assertEqual(llm._gen_calls[0]["max_output_tokens"], 4096)

    def test_failed_retry_raises_instead_of_returning_partial(self):
        llm = self._make_llm(
            stream_events=[
                {"type": "delta", "text": "Based"},
                {"type": "error", "error": "in-band 503", "interrupted": True},
            ],
            generate_exc=RuntimeError("still 503"),
        )
        pipe = AgentPipeline(llm=llm, search_fn=FakeSearch([[_result(0.9)]]))
        with self.assertRaises(RuntimeError):
            pipe.ask("What is Ohm's law?", profile={}, memory=SessionMemory())

    def test_route_trace_records_non_null_model(self):
        llm = FakeLLM(routes=[_default_route(
            standalone_queries=["q1", "q2"], grade_scope="any",
            subjects=["Physics"])])
        pipe = AgentPipeline(llm=llm, search_fn=FakeSearch([[_result(0.9)], [_result(0.8)]]))
        # Multi-part question forces the router path
        out = pipe.ask("What is Ohm's law and how does it compare with Class 12 drift?",
                       profile={}, memory=SessionMemory())
        route_calls = [c for c in out["trace"]["llm_calls"] if c["tag"] == "route"]
        self.assertTrue(route_calls)
        self.assertEqual(route_calls[0]["model"], "fake-model")


class TestGeminiOnlyAndModelOrder(M14HarnessBase):
    def test_default_config_disables_local_fallback(self):
        self.assertFalse(config.ALLOW_LOCAL_LLM_FALLBACK)
        self.assertEqual(config.RAG_BACKEND, "gemini")

    def test_generate_never_calls_lm_studio_by_default(self):
        llm_client._pool = FakePool([FakeNoKeysAvailable("exhausted")])
        with mock.patch.object(llm_client, "_lm_studio_chat") as local_spy:
            with self.assertRaises(llm_client.GeminiUnavailable):
                llm_client.generate("hello")
        local_spy.assert_not_called()

    def test_stream_never_calls_lm_studio_by_default(self):
        llm_client._pool = FakePool([FakeNoKeysAvailable("exhausted")])
        with mock.patch.object(llm_client, "_stream_lm_studio") as local_spy:
            events = list(llm_client.stream("hello"))
        local_spy.assert_not_called()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertFalse(events[0]["interrupted"])

    def test_eval_generate_with_fallback_never_calls_local_by_default(self):
        with mock.patch.object(eval_mod, "generate_answer_gemini",
                               side_effect=RuntimeError("503")), \
             mock.patch.object(eval_mod.generate, "generate_answer") as local_spy:
            with self.assertRaises(RuntimeError):
                eval_mod.generate_answer_with_fallback("prompt", "gemini-3.5-flash-lite")
        local_spy.assert_not_called()

    def test_gemma_excluded_from_model_order(self):
        all_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3-flash-preview",
            "gemini-3.5-flash",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
        ]
        order1 = llm_client._model_order(None, all_models)
        order2 = gemini_client._model_order("gemini-3.5-flash-lite", all_models)
        self.assertFalse(any(m.startswith("gemma") for m in order1))
        self.assertFalse(any(m.startswith("gemma") for m in order2))
        self.assertIn("gemini-3.5-flash", order1)
        self.assertIn("gemini-3.5-flash", order2)

    def test_storm_retry_runs_once_and_recovers(self):
        llm_client.STORM_RETRY_ROUNDS = 1
        attempts = []

        def fake_gen(*a, **k):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("all 503")
            return {"text": "recovered", "backend_used": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "tokens": {"input_tokens": 1, "output_tokens": 1,
                               "total_tokens": 2},
                    "finish_reason": "STOP"}

        with mock.patch.object(llm_client, "_gemini_generate", side_effect=fake_gen):
            res = llm_client.generate("hi")
        self.assertEqual(len(attempts), 2)
        self.assertEqual(res["text"], "recovered")

    def test_call_api_and_gemini_client_surface_finish_reason(self):
        body = json.dumps({
            "candidates": [{"content": {"parts": [{"text": "hello"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 3,
                              "candidatesTokenCount": 2,
                              "totalTokenCount": 5},
        }).encode("utf-8")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return body

        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            text, usage = llm_client._call_api(
                "k", "m", "p", None, 0.0, 64, False, 20)
        self.assertEqual(text, "hello")
        self.assertEqual(usage["finishReason"], "STOP")

        gemini_client._harness = FakeHarness
        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            text2, toks, finish = gemini_client._call_model(
                "k", "m", "p", 0.0, 64, False)
        self.assertEqual((text2, toks, finish), ("hello", 5, "STOP"))


class TestRagQueryGeminiAndHistory(unittest.TestCase):
    def test_rag_query_signature_backward_compatible(self):
        sig = inspect.signature(rag_pipeline.rag_query)
        params = list(sig.parameters.keys())
        self.assertEqual(params[:5], ["query", "k", "mode", "alpha", "filters"])
        self.assertEqual(params[5], "history")
        self.assertIsNone(sig.parameters["history"].default)

    def test_rag_query_uses_gemini_by_default_and_passes_history(self):
        seen = {}

        def fake_search(q, k=None, mode=None, alpha=None, filters=None):
            seen["search_q"] = q
            return [_result(0.9)]

        def fake_gen(prompt, **kw):
            seen["prompt"] = prompt
            return {"text": "Gemini answer.", "backend_used": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "tokens": {"input_tokens": 10, "output_tokens": 5,
                               "total_tokens": 15},
                    "finish_reason": "STOP"}

        with mock.patch.object(rag_pipeline, "hybrid_search", side_effect=fake_search), \
             mock.patch.object(llm_client, "generate", side_effect=fake_gen), \
             mock.patch.object(rag_pipeline.generate, "generate_answer") as local_spy:
            out = rag_pipeline.rag_query(
                "Why did he call it off?",
                history=[
                    {"role": "user", "content": "Tell me about Non-Cooperation Movement"},
                    {"role": "assistant", "content": "Gandhi launched it in 1920."},
                ],
                include_meta=True,
            )
            hist_search_q = seen["search_q"]
            hist_prompt = seen["prompt"]
            out_legacy = rag_pipeline.rag_query("What is Ohm's law?")
        local_spy.assert_not_called()
        self.assertIn("Non-Cooperation Movement", hist_search_q)
        self.assertIn("Conversation so far:", hist_prompt)
        self.assertEqual(out["answer"], "Gemini answer.")
        self.assertEqual(out["backend_used"], "gemini")
        self.assertEqual(out["finish_reason"], "STOP")
        self.assertEqual(out["query"], "Why did he call it off?")
        self.assertIn("sources", out)
        self.assertEqual(set(out_legacy.keys()),
                         {"answer", "sources", "query", "search_mode"})


if __name__ == "__main__":
    unittest.main()
