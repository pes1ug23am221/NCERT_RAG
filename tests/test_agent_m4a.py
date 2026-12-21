# test_agent_m4a.py
"""Milestone 4a unit tests (stdlib unittest, fully mocked -- no network,
no Gemini keys, no LM Studio, no d:/abc access).

Proves:
  1. Structured JSON parsing: generate_structured() returns parsed ``data``
     from fenced/prose-wrapped model output and raises StructuredParseError
     on garbage.
  2. 429 rotation: a daily-quota 429 marks the (key, model) pair exhausted
     and the pool rotates to the next key; record_rejected/record_success
     accounting is invoked.
  3. Token-budget enforcement: oversized prompts raise ValueError and
     max_output_tokens is clamped so est_input + output <= budget.
  4. Local fallback: when Gemini is unreachable/exhausted the result is
     flagged backend_used="lm_studio" with fallback_reason; with
     allow_fallback=False the error propagates.
  5. Profile persistence: ~/.ncert_rag/profile.json round-trips and
     per-session overrides merge without touching the file.

Run:  .venv/Scripts/python.exe -m unittest tests.test_agent_m4a -v
"""

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import agent.llm_client as llm_client  # noqa: E402
import agent.profile as profile_mod   # noqa: E402


# ── Fakes ────────────────────────────────────────────────────────────────────

class FakeNoKeysAvailable(RuntimeError):
    pass


class FakeHarness:
    """Minimal stand-in for gemini_harness (constants + helpers used by
    llm_client). No keys, no network, no d:/abc access."""

    MAX_RETRIES = 3
    MAX_ROTATIONS = 10
    BASE_BACKOFF_S = 0.001
    MAX_BACKOFF_S = 0.01
    API_BASE = "https://example.invalid/v1beta/models"
    MODELS = [llm_client.DEFAULT_MODEL, "m-lite"]
    NoKeysAvailable = FakeNoKeysAvailable

    @staticmethod
    def _error_body(exc, limit=1500):
        try:
            return exc.read().decode("utf-8", errors="replace")[:limit]
        except Exception:
            return ""

    @staticmethod
    def _classify_429(body_text):
        if "PerDay" in body_text or "daily" in body_text.lower():
            return "daily"
        if "PerMinute" in body_text and "Token" in body_text:
            return "tpm"
        return "rpm"

    @staticmethod
    def _retry_after(exc, base):
        return base


class FakeLimiter:
    def __init__(self, idx, key="fake-key"):
        self.idx = idx
        self.key = key
        self.label = f"key{idx}[...{key[-6:]}]"
        self.rejected = []
        self.cooldowns = []
        self.successes = []

    def record_rejected(self, model, kind="error"):
        self.rejected.append((model, kind))

    def set_cooldown(self, model, seconds):
        self.cooldowns.append((model, seconds))

    def record_success(self, model, tokens):
        self.successes.append((model, tokens))


class FakePool:
    def __init__(self, picks):
        """``picks``: list of (FakeLimiter, wait) or FakeNoKeysAvailable."""
        self._picks = list(picks)
        self.exhausted = set()

    def pick(self, model, est_tokens=0):
        if not self._picks:
            raise FakeNoKeysAvailable("no keys left")
        item = self._picks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _http_error(code, body=b""):
    return urllib.error.HTTPError(
        "https://example.invalid/", code, "err",
        {"Retry-After": "1"}, io.BytesIO(body))


def _usage(total=42):
    return {"promptTokenCount": 10, "candidatesTokenCount": total - 10,
            "totalTokenCount": total}


class AgentM4aTestBase(unittest.TestCase):
    def setUp(self):
        self._old_harness = llm_client._harness
        self._old_pool = llm_client._pool
        self._old_json_sleep = llm_client.RETRY_JSON_SLEEP_S
        llm_client.RETRY_JSON_SLEEP_S = 0.0
        self.sleep_patcher = mock.patch("time.sleep")
        self.sleep_patcher.start()
        llm_client._harness = FakeHarness
        llm_client._pool = FakePool([(FakeLimiter(0), 0.0)])

    def tearDown(self):
        self.sleep_patcher.stop()
        llm_client.RETRY_JSON_SLEEP_S = self._old_json_sleep
        llm_client._harness = self._old_harness
        llm_client._pool = self._old_pool


# ── 1. Structured JSON parsing ───────────────────────────────────────────────

class TestStructuredParsing(AgentM4aTestBase):
    def test_fenced_json_with_prose(self):
        payload = ('Here is the result:\n```json\n'
                   '{"needs_retrieval": true, "grade_scope": "same"}\n'
                   '```\nDone.')
        with mock.patch.object(llm_client, "_call_api",
                               return_value=(payload, _usage())):
            res = llm_client.generate_structured(
                "route this", schema={"type": "object"})
        self.assertEqual(res["data"],
                         {"needs_retrieval": True, "grade_scope": "same"})
        self.assertEqual(res["backend_used"], "gemini")
        self.assertEqual(res["model"], llm_client.DEFAULT_MODEL)
        self.assertEqual(res["tokens"]["total_tokens"], 42)

    def test_bare_json_and_think_tags(self):
        payload = ('<think>reasoning...</think>{"a": [1, 2], "b": null}')
        with mock.patch.object(llm_client, "_call_api",
                               return_value=(payload, _usage())):
            res = llm_client.generate_structured("q")
        self.assertEqual(res["data"], {"a": [1, 2], "b": None})

    def test_unparseable_raises(self):
        with mock.patch.object(llm_client, "_call_api",
                               return_value=("not json at all", _usage())):
            with self.assertRaises(llm_client.StructuredParseError):
                llm_client.generate_structured("q")


# ── 2. 429 rotation handling ─────────────────────────────────────────────────

class Test429Rotation(AgentM4aTestBase):
    def test_daily_429_rotates_to_next_key(self):
        lim1 = FakeLimiter(0, key="key-one-aaaaaa")
        lim2 = FakeLimiter(1, key="key-two-bbbbbb")
        llm_client._pool = FakePool([(lim1, 0.0), (lim2, 0.0)])
        calls = []

        def fake_call(api_key, model, *args, **kwargs):
            calls.append(api_key)
            if api_key == lim1.key:
                raise _http_error(429, b"Quota exceeded: PerDay limit")
            return ("ok answer", _usage())

        with mock.patch.object(llm_client, "_call_api", side_effect=fake_call):
            res = llm_client.generate("hello")

        self.assertEqual(res["backend_used"], "gemini")
        self.assertEqual(res["text"], "ok answer")
        self.assertEqual(calls, [lim1.key, lim2.key])
        self.assertIn((llm_client.DEFAULT_MODEL, "429"), lim1.rejected)
        # daily quota -> (key idx, model) marked exhausted in the pool
        self.assertIn((0, llm_client.DEFAULT_MODEL),
                      llm_client._pool.exhausted)
        self.assertEqual(lim2.successes,
                         [(llm_client.DEFAULT_MODEL, 42)])

    def test_all_keys_exhausted_falls_back(self):
        llm_client._pool = FakePool([FakeNoKeysAvailable("daily quota spent")])
        import config
        with mock.patch.object(config, "ALLOW_LOCAL_LLM_FALLBACK", True), \
             mock.patch.object(llm_client, "_call_api") as call_api, \
             mock.patch.object(llm_client, "_lm_studio_chat",
                               return_value=("local answer",
                                             {"input_tokens": 5,
                                              "output_tokens": 7,
                                              "total_tokens": 12})):
            res = llm_client.generate("hello")
        call_api.assert_not_called()
        self.assertEqual(res["backend_used"], "lm_studio")
        self.assertIn("fallback_reason", res)
        self.assertEqual(res["tokens"]["total_tokens"], 12)

    def test_allow_fallback_false_raises(self):
        llm_client._pool = FakePool([FakeNoKeysAvailable("no quota")])
        with self.assertRaises(RuntimeError):
            llm_client.generate("hello", allow_fallback=False)


# ── 3. Token-budget enforcement ──────────────────────────────────────────────

class TestTokenBudget(AgentM4aTestBase):
    def test_oversized_prompt_raises_valueerror(self):
        big = "x" * 40000  # ~10k tokens > 8192 budget
        with self.assertRaises(ValueError):
            llm_client.generate(big)
        with self.assertRaises(ValueError):
            llm_client.generate_structured(big)

    def test_output_tokens_clamped_to_budget(self):
        captured = {}

        def fake_call(api_key, model, prompt, system, temperature,
                      max_output_tokens, json_mode, timeout_s):
            captured["max_output_tokens"] = max_output_tokens
            captured["json_mode"] = json_mode
            return ("ok", _usage())

        prompt = "short prompt"
        budget = 2000
        with mock.patch.object(llm_client, "_call_api", side_effect=fake_call):
            llm_client.generate(prompt, max_output_tokens=99999,
                                token_budget=budget)
        # _apply_budget estimates tokens over "system\n" + prompt
        est_input = llm_client._estimate_tokens("\n" + prompt)
        self.assertEqual(
            captured["max_output_tokens"], budget - est_input)
        self.assertLessEqual(
            est_input + captured["max_output_tokens"], budget)


# ── 4. Local fallback flagging ───────────────────────────────────────────────

class TestLocalFallback(AgentM4aTestBase):
    def test_gemini_error_falls_back_and_flags(self):
        def always_fail(*args, **kwargs):
            raise _http_error(503, b"backend unavailable")

        llm_client._harness = FakeHarness
        import config
        # 503s exhaust MAX_RETRIES quickly with tiny backoff
        with mock.patch.object(config, "ALLOW_LOCAL_LLM_FALLBACK", True), \
             mock.patch.object(llm_client, "_call_api",
                               side_effect=always_fail), \
             mock.patch.object(llm_client, "_lm_studio_chat",
                               return_value=("local text",
                                             {"input_tokens": 3,
                                              "output_tokens": 4,
                                              "total_tokens": 7})):
            res = llm_client.generate("q")
        self.assertEqual(res["backend_used"], "lm_studio")
        self.assertEqual(res["text"], "local text")
        self.assertTrue(res.get("fallback_reason"))

    def test_structured_fallback_parses_local_json(self):
        llm_client._pool = FakePool([FakeNoKeysAvailable("exhausted")])
        import config
        with mock.patch.object(config, "ALLOW_LOCAL_LLM_FALLBACK", True), \
             mock.patch.object(
                llm_client, "_lm_studio_chat",
                return_value=('{"ok": true}',
                              {"input_tokens": 1, "output_tokens": 1,
                               "total_tokens": 2})):
            res = llm_client.generate_structured("q")
        self.assertEqual(res["backend_used"], "lm_studio")
        self.assertEqual(res["data"], {"ok": True})


# ── 5. Profile persistence ───────────────────────────────────────────────────

class TestProfilePersistence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "nested", "profile.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_load_roundtrip(self):
        saved = profile_mod.save_profile(
            {"grade": 10, "subject": "Science", "stream": "PCM"}, self.path)
        self.assertTrue(os.path.isfile(self.path))
        loaded = profile_mod.load_profile(self.path)
        self.assertEqual(loaded, saved)
        self.assertEqual(loaded["grade"], 10)

    def test_missing_file_returns_defaults(self):
        loaded = profile_mod.load_profile(self.path)
        self.assertEqual(loaded,
                         {"grade": None, "subject": None, "stream": None})

    def test_update_merges_and_ignores_none(self):
        profile_mod.update_profile({"grade": 11, "subject": "Maths"}, self.path)
        profile_mod.update_profile({"stream": None}, self.path)
        loaded = profile_mod.load_profile(self.path)
        self.assertEqual(loaded["grade"], 11)
        self.assertEqual(loaded["subject"], "Maths")
        self.assertIsNone(loaded["stream"])

    def test_session_overrides_do_not_touch_file(self):
        profile_mod.save_profile({"grade": 10, "subject": "Science"}, self.path)
        eff = profile_mod.effective_profile(
            {"grade": 12, "subject": None}, self.path)
        self.assertEqual(eff["grade"], 12)          # override wins
        self.assertEqual(eff["subject"], "Science")  # None override ignored
        on_disk = profile_mod.load_profile(self.path)
        self.assertEqual(on_disk["grade"], 10)       # file unchanged
        self.assertEqual(on_disk["subject"], "Science")

    def test_corrupt_file_returns_defaults(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(profile_mod.load_profile(self.path)["grade"], None)


if __name__ == "__main__":
    unittest.main()
