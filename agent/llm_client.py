# agent/llm_client.py
"""Milestone 4a LLM client for the agentic RAG.

Thin wrapper over ``d:/abc/gemini_harness.py`` that sends CUSTOM payloads
through the pool's selected ``(lim.key, model)`` pair -- the harness's
hardcoded ``call_gemini`` job-description prompt is intentionally NOT
used. Mirrors the harness's 429 rotation / cooldown accounting
(``pool.pick``, ``record_rejected``, ``set_cooldown``, ``record_success``,
``pool.exhausted``) so quota state stays consistent with M0-M3 eval runs.

On top of the Gemini path this module adds:

- ``generate``          -- plain text completion.
- ``generate_structured`` -- JSON-mode completion + tolerant JSON parsing.
- ``stream``            -- SSE streaming (Gemini ``streamGenerateContent``
                           with LM Studio ``/chat/completions`` fallback).
- Per-query token budget enforcement and request timeouts.
- Automatic fallback to local LM Studio when Gemini is unreachable or
  every key/model is exhausted. EVERY call returns metadata including
  ``backend_used`` ("gemini" | "lm_studio"), ``model``, and ``tokens``
  (input/output/total) so callers can flag fallback contamination.

``d:/abc/`` is only ever READ (harness module + keys file). Keys are
never printed or returned.

Milestone 14 transport hardening:

- Streams that carry an in-band SSE ``{"error": ...}`` chunk or end
  without a ``finishReason`` are treated as FAILED (never returned as a
  complete answer). Before the first token they fail over to the next
  key/model; after text has streamed they raise ``StreamInterrupted``.
- ``finish_reason`` is reported on every Gemini result / ``done`` event.
- Local LM Studio fallback is OFF unless ``config.ALLOW_LOCAL_LLM_FALLBACK``
  is True; otherwise Gemini failure raises ``GeminiUnavailable``.
- One bounded "storm" retry round when every model fails.
- Gemma models are excluded from failover (leaked reasoning text).

All print() output is ASCII-only (Windows cp1252 safety).
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Iterator

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

HARNESS_DIR = r"d:\abc"
KEYS_PATH = os.path.join(HARNESS_DIR, ".gemini_keys")

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Healthy fast models tried first so 503/timeout-prone models do not stall calls.
PREFERRED_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"]


def _model_order(preferred: str | None, models: list[str]) -> list[str]:
    """[preferred] + remaining PREFERRED_MODELS + the rest of ``models``.

    M14: Gemma models are dropped from failover (their output leaked
    reasoning text); they are only used when explicitly preferred."""
    first = preferred or DEFAULT_MODEL
    ordered = [first]
    ordered += [m for m in PREFERRED_MODELS if m != first]
    ordered += [m for m in models
                if m not in ordered and not str(m).startswith("gemma")]
    return ordered


def _supports_json_mode(model: str) -> bool:
    """Gemma models reject responseMimeType='application/json' on the API;
    they get the JSON instruction via the prompt + tolerant parser instead."""
    return not model.startswith("gemma")

# Per-query token budget (estimated input + requested output).
DEFAULT_TOKEN_BUDGET = 8192
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_TIMEOUT_S = 20
LM_STUDIO_TIMEOUT_S = 120
RETRY_JSON_SLEEP_S = 3.0

# Milestone 7 fast failover: the TOTAL retry/backoff/pool-wait sleeping per
# call is capped so a 503/timeout storm fails over to the next key or next
# healthy model in MODELS instead of sleeping through the harness's
# 15s/30s/60s backoff ladder on a single model.
FAILOVER_WAIT_BUDGET_S = 10.0
FAILOVER_BACKOFF_BASE_S = 1.0    # short exponential base for 5xx/timeout
FAILOVER_BACKOFF_MAX_S = 3.0
FAILOVER_BACKOFF_JITTER_S = 0.5

# Milestone 14: when EVERY model fails (503 storm), wait once and retry
# the full model list before giving up.
STORM_RETRY_ROUNDS = 1
STORM_BACKOFF_S = 6.0


class GeminiUnavailable(RuntimeError):
    """Gemini failed for every key/model and local fallback is disabled."""


class StreamInterrupted(RuntimeError):
    """A Gemini stream broke AFTER text was yielded (partial answer)."""


def _local_fallback_enabled(allow_fallback: bool) -> bool:
    """Local LM Studio fallback needs BOTH the per-call flag and the
    global ``config.ALLOW_LOCAL_LLM_FALLBACK`` switch (default False)."""
    if not allow_fallback:
        return False
    try:
        import config  # local import keeps tests independent of config
    except Exception:  # noqa: BLE001
        return False
    return bool(getattr(config, "ALLOW_LOCAL_LLM_FALLBACK", False))

_harness = None
_pool = None


def _load_harness():
    """Import gemini_harness and initialise the key pool (keys never printed)."""
    global _pool, _harness
    if _harness is not None:
        return _harness
    if HARNESS_DIR not in sys.path:
        sys.path.insert(0, HARNESS_DIR)
    import gemini_harness  # noqa: E402

    if not os.path.isfile(KEYS_PATH):
        raise RuntimeError(f"Gemini keys file not found: {KEYS_PATH}")
    with open(KEYS_PATH, "r", encoding="utf-8") as f:
        keys = [ln.strip() for ln in f if ln.strip()]
    if not keys:
        raise RuntimeError("No Gemini API keys found.")
    gemini_harness.init_pool(keys)
    _harness = gemini_harness
    _pool = gemini_harness._get_pool()
    return gemini_harness


def _get_harness():
    if _harness is None:
        _load_harness()
    return _harness


def _get_pool():
    if _pool is None:
        _load_harness()
    return _pool


def _failover_sleep(seconds: float, deadline: float) -> bool:
    """Sleep ``seconds`` only when it fits inside the failover budget.

    ``deadline`` is a ``time.monotonic()`` timestamp. Returns True when the
    full sleep happened; False means the remaining budget is too small, so
    the caller should fail over to the next key/model immediately instead
    of waiting. Total slept time per call never exceeds
    ``FAILOVER_WAIT_BUDGET_S``.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0 or seconds > remaining:
        return False
    time.sleep(seconds)
    return True


def _failover_backoff(attempt: int) -> float:
    """Short exponential backoff + jitter for 5xx/timeout retries."""
    base = min(FAILOVER_BACKOFF_BASE_S * 2 ** (attempt - 1),
               FAILOVER_BACKOFF_MAX_S)
    return base + random.uniform(0.0, FAILOVER_BACKOFF_JITTER_S)


def get_daily_stats() -> dict:
    """Per-key/per-model RPD usage for the current Pacific day."""
    return _get_harness().get_daily_stats()


# ── Token budget ─────────────────────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars/token."""
    return max(1, (len(text) + 3) // 4)


def _apply_budget(prompt: str, system: str | None,
                  max_output_tokens: int, token_budget: int) -> tuple[int, int]:
    """Clamp ``max_output_tokens`` so est_input + output <= ``token_budget``.

    Returns ``(max_output_tokens, est_input_tokens)``.
    Raises ValueError when the prompt alone exceeds the budget.
    """
    text = (system or "") + "\n" + prompt
    est_input = _estimate_tokens(text)
    if est_input >= token_budget:
        raise ValueError(
            f"prompt estimate {est_input} tokens exceeds token budget "
            f"{token_budget}; shorten the prompt or raise token_budget"
        )
    room = token_budget - est_input
    return max(1, min(int(max_output_tokens), room)), est_input


# ── Gemini HTTP call (custom payload via pool-selected key) ──────────────────

def _call_api(api_key: str, model: str, prompt: str, system: str | None,
              temperature: float, max_output_tokens: int,
              json_mode: bool, timeout_s: int) -> tuple[str, dict]:
    """Single generateContent call. Returns (text, usage_metadata)."""
    gh = _get_harness()
    url = f"{gh.API_BASE}/{model}:generateContent?key={api_key}"
    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if json_mode and _supports_json_mode(model):
        gen_config["responseMimeType"] = "application/json"
    user_text = prompt if not system else f"{system}\n\n{prompt}"
    payload = {
        "contents": [{"parts": [{"text": user_text}]}],
        "generationConfig": gen_config,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    candidates = body.get("candidates") or []
    parts = (((candidates[0].get("content") or {}).get("parts"))
             if candidates else None)
    if not parts:
        raise RuntimeError(
            f"malformed generateContent response: {str(body)[:160]}")
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        finish = candidates[0].get("finishReason", "UNKNOWN") if candidates else "NONE"
        raise RuntimeError(f"empty generateContent text (finishReason={finish})")
    usage = dict(body.get("usageMetadata") or {})
    # M14: carry finishReason alongside usage (keeps the 2-tuple API).
    usage["finishReason"] = candidates[0].get("finishReason")
    return text, usage


def _normalise_usage_gemini(usage: dict) -> dict:
    return {
        "input_tokens": int(usage.get("promptTokenCount", 0) or 0),
        "output_tokens": int(usage.get("candidatesTokenCount", 0) or 0),
        "total_tokens": int(usage.get("totalTokenCount", 0) or 0),
    }


# ── Gemini generation with 429 rotation (mirrors harness.call_gemini) ────────

def _gemini_generate(prompt: str, system: str | None = None,
                     temperature: float = 0.2,
                     max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                     json_mode: bool = False,
                     timeout_s: int = DEFAULT_TIMEOUT_S,
                     prefer_model: str | None = None,
                     token_budget: int = DEFAULT_TOKEN_BUDGET) -> dict:
    """Generate via Gemini pool with custom payload + 429 rotation.

    Raises RuntimeError when every key/model is exhausted or errors persist.
    """
    gh = _get_harness()
    pool = _get_pool()
    max_output_tokens, est_input = _apply_budget(
        prompt, system, max_output_tokens, token_budget)
    models = _model_order(prefer_model, gh.MODELS)
    est_tokens = est_input + max_output_tokens
    last_exc: Exception | None = None
    failover_deadline = time.monotonic() + FAILOVER_WAIT_BUDGET_S

    for model in models:
        rotations = 0
        genuine_attempts = 0
        while genuine_attempts < gh.MAX_RETRIES and rotations < gh.MAX_ROTATIONS:
            try:
                lim, wait = pool.pick(model, est_tokens)
            except gh.NoKeysAvailable as exc:
                print(f"  [exhausted] {exc}", flush=True)
                last_exc = exc
                break
            if wait > 0:
                if not _failover_sleep(wait, failover_deadline):
                    print(f"  [wait-skip] pool wait {wait:4.1f}s exceeds "
                          f"remaining failover budget "
                          f"{max(failover_deadline - time.monotonic(), 0.0):.1f}s"
                          f"  {lim.label} model={model} -> next model",
                          flush=True)
                    last_exc = TimeoutError(
                        f"pool wait {wait:.1f}s exceeds failover budget")
                    break
                if wait >= 5.0:
                    print(f"  [wait] {wait:4.1f}s  {lim.label} model={model}",
                          flush=True)

            try:
                text, usage = _call_api(
                    lim.key, model, prompt, system, temperature,
                    max_output_tokens, json_mode, timeout_s,
                )
            except urllib.error.HTTPError as exc:
                body = gh._error_body(exc)
                if exc.code == 429:
                    lim.record_rejected(model, "429")
                    rotations += 1
                    kind = gh._classify_429(body)
                    if kind == "daily":
                        pool.exhausted.add((lim.idx, model))
                        print(f"  [429-DAY]  {lim.label} model={model} "
                              f"-> next key/model", flush=True)
                    else:
                        cooldown = gh._retry_after(
                            exc, 60.0 if kind == "tpm" else gh.BASE_BACKOFF_S)
                        lim.set_cooldown(model, cooldown)
                        print(f"  [429-{kind.upper()}] {lim.label} model={model} "
                              f"cooldown {cooldown:.0f}s+jitter", flush=True)
                    last_exc = exc
                    continue
                if exc.code in {500, 502, 503, 504}:
                    lim.record_rejected(model, str(exc.code))
                    genuine_attempts += 1
                    backoff = _failover_backoff(genuine_attempts)
                    if not _failover_sleep(backoff, failover_deadline):
                        print(f"  [{exc.code}] {lim.label} model={model} "
                              f"attempt={genuine_attempts}/{gh.MAX_RETRIES} "
                              f"failover budget exhausted -> next model",
                              flush=True)
                        last_exc = exc
                        break
                    print(f"  [{exc.code}] {lim.label} model={model} "
                          f"attempt={genuine_attempts}/{gh.MAX_RETRIES} "
                          f"sleeping {backoff:.1f}s", flush=True)
                    last_exc = exc
                    continue
                if exc.code in {400, 404}:
                    lim.record_rejected(model, str(exc.code))
                    print(f"  [{exc.code}] {lim.label} model={model}: "
                          f"{body[:160]}", flush=True)
                    last_exc = exc
                    break
                raise
            except (TimeoutError, ConnectionError, OSError) as exc:
                lim.record_rejected(model, "net")
                genuine_attempts += 1
                backoff = _failover_backoff(genuine_attempts)
                if not _failover_sleep(backoff, failover_deadline):
                    print(f"  [timeout] {lim.label} model={model} "
                          f"attempt={genuine_attempts}/{gh.MAX_RETRIES} "
                          f"failover budget exhausted -> next model: {exc}",
                          flush=True)
                    last_exc = exc
                    break
                print(f"  [timeout] {lim.label} model={model} "
                      f"attempt={genuine_attempts}/{gh.MAX_RETRIES} "
                      f"sleeping {backoff:.1f}s: {exc}", flush=True)
                last_exc = exc
                continue
            except json.JSONDecodeError as exc:
                lim.record_rejected(model, "json")
                genuine_attempts += 1
                print(f"  [bad JSON] {lim.label} model={model} "
                      f"attempt={genuine_attempts}: {exc}", flush=True)
                last_exc = exc
                if genuine_attempts < gh.MAX_RETRIES and not _failover_sleep(
                        RETRY_JSON_SLEEP_S, failover_deadline):
                    print(f"  [bad JSON] {lim.label} model={model} "
                          f"failover budget exhausted -> next model",
                          flush=True)
                    break
                continue
            except Exception as exc:  # noqa: BLE001 - malformed 200 etc.
                lim.record_rejected(model, "err")
                genuine_attempts += 1
                backoff = _failover_backoff(genuine_attempts)
                if not _failover_sleep(backoff, failover_deadline):
                    print(f"  [err] {lim.label} model={model} "
                          f"attempt={genuine_attempts}: {exc} "
                          f"-> next model", flush=True)
                    last_exc = exc
                    break
                last_exc = exc
                continue

            lim.record_success(model, usage.get("totalTokenCount", 0))
            finish = usage.get("finishReason")
            if finish and finish != "STOP":
                print(f"  [finish] model={model} finishReason={finish}",
                      flush=True)
            return {
                "text": text,
                "backend_used": "gemini",
                "model": model,
                "tokens": _normalise_usage_gemini(usage),
                "finish_reason": finish,
            }

    raise RuntimeError(f"gemini generation failed for all models: {last_exc}")


# ── LM Studio fallback ───────────────────────────────────────────────────────

def _lm_studio_config():
    import config  # local import: keeps module import cheap & test-friendly
    return config.LM_STUDIO_BASE_URL.rstrip("/"), config.LLM_MODEL_NAME


def _lm_studio_chat(messages: list[dict], max_tokens: int,
                    temperature: float, timeout_s: int,
                    json_mode: bool = False) -> tuple[str, dict]:
    """OpenAI-style chat completion against local LM Studio."""
    base, model = _lm_studio_config()
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage") or {}
    return text, {
        "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }


def _lm_studio_generate(prompt: str, system: str | None,
                        temperature: float, max_output_tokens: int,
                        timeout_s: int, json_mode: bool,
                        token_budget: int) -> dict:
    max_output_tokens, _est = _apply_budget(
        prompt, system, max_output_tokens, token_budget)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    text, tokens = _lm_studio_chat(
        messages, max_output_tokens, temperature, timeout_s, json_mode)
    _base, model = _lm_studio_config()
    return {
        "text": text,
        "backend_used": "lm_studio",
        "model": model,
        "tokens": tokens,
    }


# ── Public API ───────────────────────────────────────────────────────────────

def generate(prompt: str, system: str | None = None, *,
             temperature: float = 0.2,
             max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
             token_budget: int = DEFAULT_TOKEN_BUDGET,
             timeout_s: int = DEFAULT_TIMEOUT_S,
             prefer_model: str | None = None,
             json_mode: bool = False,
             allow_fallback: bool = True) -> dict:
    """Generate text. Returns metadata dict; never raises for backend
    failure when ``allow_fallback`` is True (LM Studio is tried last).

    Returned keys: ``text``, ``backend_used`` ("gemini"|"lm_studio"),
    ``model``, ``tokens`` {input_tokens, output_tokens, total_tokens},
    and ``fallback_reason`` when the local backend served the request.
    """
    _apply_budget(prompt, system, max_output_tokens, token_budget)  # early ValueError
    last_exc: Exception | None = None
    for rnd in range(STORM_RETRY_ROUNDS + 1):
        try:
            return _gemini_generate(
                prompt, system=system, temperature=temperature,
                max_output_tokens=max_output_tokens, json_mode=json_mode,
                timeout_s=timeout_s, prefer_model=prefer_model,
                token_budget=token_budget)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if rnd < STORM_RETRY_ROUNDS:
                print(f"  [storm] all Gemini models failed ({str(exc)[:120]}); "
                      f"retrying in {STORM_BACKOFF_S:.0f}s", flush=True)
                time.sleep(STORM_BACKOFF_S)
    if not _local_fallback_enabled(allow_fallback):
        raise GeminiUnavailable(
            f"Gemini unavailable (local fallback disabled): {last_exc}"
        ) from last_exc
    print(f"  [fallback] Gemini unavailable ({last_exc}); "
          f"using LM Studio", flush=True)
    result = _lm_studio_generate(
        prompt, system, temperature, max_output_tokens,
        LM_STUDIO_TIMEOUT_S, json_mode, token_budget)
    result["fallback_reason"] = str(last_exc)[:300]
    return result


# ── Structured JSON output ───────────────────────────────────────────────────

class StructuredParseError(ValueError):
    """Raised when a structured completion cannot be parsed as JSON."""


def _parse_json_object(raw: str) -> dict:
    """Tolerant JSON extraction: strips think-tags/fences, takes the outer
    braces, and repairs simple truncation (ported semantics of
    gemini_harness._parse_json_response, kept local so tests need no harness)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned,
                         flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        candidate = cleaned[cleaned.find("{"):] if "{" in cleaned else cleaned
        s = re.sub(r",\s*\"[^\"]*$", "", candidate.strip())
        s = re.sub(r",\s*$", "", s)
        opens = s.count("{") - s.count("}")
        arr_opens = s.count("[") - s.count("]")
        s = s + "]" * max(0, arr_opens) + "}" * max(0, opens)
        try:
            return json.loads(s)
        except json.JSONDecodeError as exc:
            raise StructuredParseError(
                f"could not parse structured output as JSON: {exc}") from exc


def generate_structured(prompt: str, system: str | None = None, *,
                        schema: dict | None = None,
                        temperature: float = 0.2,
                        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                        token_budget: int = DEFAULT_TOKEN_BUDGET,
                        timeout_s: int = DEFAULT_TIMEOUT_S,
                        prefer_model: str | None = None,
                        allow_fallback: bool = True) -> dict:
    """JSON-mode generation. Returns the generate() metadata dict plus a
    ``data`` key holding the parsed JSON object.

    Raises StructuredParseError if the model output is not parseable JSON.
    """
    sys_prompt = system or ""
    instr = (
        "Return ONLY a single valid JSON object (no markdown fences, no "
        "commentary)."
    )
    if schema:
        instr += " It must conform to this JSON schema:\n" + json.dumps(
            schema, ensure_ascii=True)
    full_system = (sys_prompt + "\n\n" + instr).strip() if sys_prompt else instr
    result = generate(
        prompt, system=full_system, temperature=temperature,
        max_output_tokens=max_output_tokens, token_budget=token_budget,
        timeout_s=timeout_s, prefer_model=prefer_model, json_mode=True,
        allow_fallback=allow_fallback)
    try:
        result["data"] = _parse_json_object(result["text"])
    except StructuredParseError as exc:
        # Preserve backend metadata so callers can still flag fallback
        # contamination even though the call failed.
        exc.backend_used = result.get("backend_used")
        exc.model = result.get("model")
        raise
    return result


# ── Streaming ────────────────────────────────────────────────────────────────

def _sse_lines(resp) -> Iterator[str]:
    """Yield SSE 'data:' payloads from a streaming HTTP response."""
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            yield line[5:].strip()


def _stream_gemini(prompt: str, system: str | None,
                   temperature: float, max_output_tokens: int,
                   timeout_s: int, prefer_model: str | None,
                   token_budget: int) -> Iterator[dict]:
    """Stream Gemini via streamGenerateContent?alt=sse.

    Yields {"type": "delta", "text": ...} events then a final
    {"type": "done", ...} event carrying backend/model/token metadata.
    Raises on transport/HTTP failure so the caller can fall back.
    """
    gh = _get_harness()
    pool = _get_pool()
    max_output_tokens, est_input = _apply_budget(
        prompt, system, max_output_tokens, token_budget)
    models = _model_order(prefer_model, gh.MODELS)
    est_tokens = est_input + max_output_tokens
    last_exc: Exception | None = None
    failover_deadline = time.monotonic() + FAILOVER_WAIT_BUDGET_S
    user_text = prompt if not system else f"{system}\n\n{prompt}"

    for model in models:
        try:
            lim, wait = pool.pick(model, est_tokens)
        except gh.NoKeysAvailable as exc:
            last_exc = exc
            continue
        if wait > 0:
            if not _failover_sleep(wait, failover_deadline):
                last_exc = TimeoutError(
                    f"pool wait {wait:.1f}s exceeds failover budget")
                continue
        url = (f"{gh.API_BASE}/{model}:streamGenerateContent"
               f"?alt=sse&key={lim.key}")
        payload = {
            "contents": [{"parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            body = gh._error_body(exc)
            if exc.code == 429:
                lim.record_rejected(model, "429")
                kind = gh._classify_429(body)
                if kind == "daily":
                    pool.exhausted.add((lim.idx, model))
                else:
                    lim.set_cooldown(
                        model, gh._retry_after(
                            exc, 60.0 if kind == "tpm" else gh.BASE_BACKOFF_S))
            else:
                lim.record_rejected(model, str(exc.code))
            last_exc = exc
            continue
        except (TimeoutError, ConnectionError, OSError) as exc:
            lim.record_rejected(model, "net")
            last_exc = exc
            continue

        full_parts: list[str] = []
        usage: dict = {}
        finish: str | None = None
        inband_error = None
        try:
            with resp:
                for data in _sse_lines(resp):
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        # M14: Gemini can send HTTP 200, stream part of the
                        # answer, then an in-band error chunk and close.
                        inband_error = chunk["error"]
                        break
                    if chunk.get("usageMetadata"):
                        usage = chunk["usageMetadata"]
                    for cand in chunk.get("candidates") or []:
                        if cand.get("finishReason"):
                            finish = cand["finishReason"]
                        for part in (cand.get("content") or {}).get("parts") or []:
                            if part.get("thought"):
                                continue
                            delta = part.get("text")
                            if delta:
                                full_parts.append(delta)
                                yield {"type": "delta", "text": delta}
        except (TimeoutError, ConnectionError, OSError) as exc:
            lim.record_rejected(model, "net")
            if not full_parts:
                last_exc = exc
                continue
            raise StreamInterrupted(
                f"stream interrupted after {len(''.join(full_parts))} "
                f"chars: {exc}") from exc

        if inband_error is not None or finish is None:
            if inband_error is not None:
                code = (inband_error.get("code")
                        if isinstance(inband_error, dict) else None)
                status = (inband_error.get("status")
                          if isinstance(inband_error, dict) else None)
                reason = f"in-band stream error {code} {status}"
                lim.record_rejected(model, str(code or "inband"))
            else:
                reason = "stream ended without finishReason"
                lim.record_rejected(model, "eof")
            if not full_parts:
                print(f"  [stream] {lim.label} model={model} {reason} "
                      f"before first token -> next model", flush=True)
                last_exc = RuntimeError(reason)
                continue
            print(f"  [stream] {lim.label} model={model} {reason} after "
                  f"{len(''.join(full_parts))} chars -> interrupted",
                  flush=True)
            raise StreamInterrupted(
                f"{reason} after {len(''.join(full_parts))} chars")

        tokens = _normalise_usage_gemini(usage)
        lim.record_success(model, tokens["total_tokens"])
        yield {
            "type": "done",
            "text": "".join(full_parts),
            "backend_used": "gemini",
            "model": model,
            "tokens": tokens,
            "finish_reason": finish,
        }
        return

    raise RuntimeError(f"gemini stream failed for all models: {last_exc}")


def _stream_lm_studio(prompt: str, system: str | None,
                      temperature: float, max_output_tokens: int,
                      timeout_s: int, token_budget: int) -> Iterator[dict]:
    max_output_tokens, _est = _apply_budget(
        prompt, system, max_output_tokens, token_budget)
    base, model = _lm_studio_config()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_output_tokens,
        "temperature": temperature,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    full_parts: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for data in _sse_lines(resp):
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    full_parts.append(delta)
                    yield {"type": "delta", "text": delta}
    tokens = {
        "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }
    yield {
        "type": "done",
        "text": "".join(full_parts),
        "backend_used": "lm_studio",
        "model": model,
        "tokens": tokens,
    }


def stream(prompt: str, system: str | None = None, *,
           temperature: float = 0.2,
           max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
           token_budget: int = DEFAULT_TOKEN_BUDGET,
           timeout_s: int = DEFAULT_TIMEOUT_S,
           prefer_model: str | None = None,
           allow_fallback: bool = True) -> Iterator[dict]:
    """Stream a completion.

    Yields ``{"type": "delta", "text": ...}`` events followed by one
    ``{"type": "done", "text": <full>, "backend_used": ...,
    "model": ..., "tokens": {...}, "finish_reason": ...}`` event.

    A mid-stream failure yields ``{"type": "error", "interrupted": True}``
    (never a silent backend switch). When Gemini fails BEFORE the first
    token, one storm-retry round is attempted; then LM Studio is used only
    if local fallback is enabled, else ``{"type": "error",
    "interrupted": False}`` is yielded.
    """
    _apply_budget(prompt, system, max_output_tokens, token_budget)
    yielded = False
    last_exc: Exception | None = None
    for rnd in range(STORM_RETRY_ROUNDS + 1):
        try:
            for event in _stream_gemini(
                    prompt, system, temperature, max_output_tokens, timeout_s,
                    prefer_model, token_budget):
                if event.get("type") == "delta":
                    yielded = True
                yield event
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if yielded:
                yield {"type": "error", "error": str(exc)[:300],
                       "interrupted": True}
                return
            if rnd < STORM_RETRY_ROUNDS:
                print(f"  [storm] all Gemini stream models failed "
                      f"({str(exc)[:120]}); retrying in "
                      f"{STORM_BACKOFF_S:.0f}s", flush=True)
                time.sleep(STORM_BACKOFF_S)
    if not _local_fallback_enabled(allow_fallback):
        yield {"type": "error",
               "error": f"Gemini unavailable: {last_exc}"[:300],
               "interrupted": False}
        return
    print(f"  [fallback] Gemini stream unavailable ({last_exc}); "
          f"using LM Studio", flush=True)
    yield from _stream_lm_studio(
        prompt, system, temperature, max_output_tokens,
        LM_STUDIO_TIMEOUT_S, token_budget)
