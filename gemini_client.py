# gemini_client.py
"""Milestone-1 Gemini client for eval workloads.

Wraps d:/abc/gemini_harness.py (_get_pool / KeyPool / MODELS) but sends
CUSTOM payloads (free-form prompts) instead of the harness's hardcoded
job-description SYSTEM_PROMPT. call_gemini() is intentionally NOT used.

This is eval-only infrastructure; Milestone 4a will replace it with the
proper agent/llm_client.py wrapper.

All print() output is ASCII-only (Windows cp1252 safety).
"""

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
HARNESS_DIR = r"d:\abc"
KEYS_PATH = os.path.join(HARNESS_DIR, ".gemini_keys")

_pool = None
_harness = None

# Healthy fast models first so 503/timeout-prone models do not stall calls.
PREFERRED_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"]


def _model_order(preferred_model: str, models: list) -> list:
    """[preferred] + remaining PREFERRED_MODELS + the rest of ``models``.

    M14: Gemma models are dropped from failover (leaked reasoning text);
    they are only used when explicitly requested as ``preferred_model``."""
    ordered = [preferred_model]
    ordered += [m for m in PREFERRED_MODELS if m != preferred_model]
    ordered += [m for m in models
                if m not in ordered and not str(m).startswith("gemma")]
    return ordered


def _supports_json_mode(model: str) -> bool:
    """Gemma models reject responseMimeType='application/json'; callers
    still get JSON via the prompt instruction + tolerant parsing."""
    return not model.startswith("gemma")


# Milestone 9: cap total retry/backoff sleeping per call so a 503/timeout
# storm fails over to the next key/model (Gemma-first) instead of sleeping
# through the harness's 15s/30s/60s ladder. Mirrors agent/llm_client.py.
FAILOVER_WAIT_BUDGET_S = 10.0
FAILOVER_BACKOFF_BASE_S = 1.0
FAILOVER_BACKOFF_MAX_S = 3.0
FAILOVER_BACKOFF_JITTER_S = 0.5

# Milestone 14: one bounded retry round of the whole model list when every
# model fails (503 storm), mirroring agent/llm_client.py.
STORM_RETRY_ROUNDS = 1
STORM_BACKOFF_S = 6.0


def _failover_sleep(seconds: float, deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0 or seconds > remaining:
        return False
    time.sleep(seconds)
    return True


def _failover_backoff(attempt: int) -> float:
    base = min(FAILOVER_BACKOFF_BASE_S * 2 ** (attempt - 1),
               FAILOVER_BACKOFF_MAX_S)
    return base + random.uniform(0.0, FAILOVER_BACKOFF_JITTER_S)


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


def _call_model(api_key: str, model: str, prompt: str,
                temperature: float, max_output_tokens: int,
                json_mode: bool) -> tuple[str, int, str | None]:
    """Single generateContent call with a custom payload.
    Returns (text, tokens, finish_reason)."""
    gh = _harness
    url = f"{gh.API_BASE}/{model}:generateContent?key={api_key}"
    gen_config = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if json_mode and _supports_json_mode(model):
        gen_config["responseMimeType"] = "application/json"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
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
    tokens = body.get("usageMetadata", {}).get("totalTokenCount", 0)
    return text, int(tokens), candidates[0].get("finishReason")


def gemini_generate(prompt: str, preferred_model: str,
                    temperature: float = 0.2,
                    max_output_tokens: int = 1024,
                    json_mode: bool = False,
                    max_rotations: int = 24,
                    pin_model: bool = False) -> dict:
    """Generate text via the Gemini pool with a custom prompt.

    Returns dict: {"text", "model", "tokens", "finish_reason"}.
    M14: when every model fails, waits STORM_BACKOFF_S and retries the
    whole model list once before raising RuntimeError.
    M15: when ``pin_model=True``, ONLY ``preferred_model`` is attempted
    (still rotating across keys + storm retry); never silently fails over
    to a different model.
    """
    last_exc = None
    for rnd in range(STORM_RETRY_ROUNDS + 1):
        try:
            return _gemini_generate_once(
                prompt, preferred_model, temperature, max_output_tokens,
                json_mode, max_rotations, pin_model=pin_model)
        except RuntimeError as exc:
            last_exc = exc
            if rnd < STORM_RETRY_ROUNDS:
                print(f"  [storm] all Gemini models failed "
                      f"({str(exc)[:120]}); retrying in "
                      f"{STORM_BACKOFF_S:.0f}s", flush=True)
                time.sleep(STORM_BACKOFF_S)
    raise last_exc


def _gemini_generate_once(prompt: str, preferred_model: str,
                          temperature: float = 0.2,
                          max_output_tokens: int = 1024,
                          json_mode: bool = False,
                          max_rotations: int = 24,
                          pin_model: bool = False) -> dict:
    """Generate text via the Gemini pool with a custom prompt.

    Tries ``preferred_model`` first, then the remaining MODELS in order as
    quota fallback (the actually-used model is reported back). Mirrors the
    429-rotation / cooldown accounting of gemini_harness.call_gemini but with
    an arbitrary prompt payload.

    Returns dict: {"text": str, "model": str, "tokens": int}.
    Raises RuntimeError if every model/key is exhausted or errors persist.
    """
    gh = _load_harness()
    pool = _pool
    models = ([preferred_model] if pin_model
              else _model_order(preferred_model, gh.MODELS))
    last_exc = None
    est_tokens = len(prompt) // 4 + max_output_tokens + 256
    failover_deadline = time.monotonic() + FAILOVER_WAIT_BUDGET_S

    for model in models:
        rotations = 0
        genuine_attempts = 0
        while genuine_attempts < gh.MAX_RETRIES and rotations < max_rotations:
            try:
                lim, wait = pool.pick(model, est_tokens)
            except gh.NoKeysAvailable as exc:
                print(f"  [exhausted] {exc}", flush=True)
                last_exc = exc
                break
            if wait > 0:
                if not _failover_sleep(wait, failover_deadline):
                    print(f"  [wait-skip] pool wait {wait:4.1f}s exceeds "
                          f"failover budget -> next model", flush=True)
                    last_exc = TimeoutError(
                        f"pool wait {wait:.1f}s exceeds failover budget")
                    break
                if wait >= 5.0:
                    print(f"  [wait] {wait:4.1f}s  {lim.label} model={model}", flush=True)
            try:
                text, tokens, finish = _call_model(
                    lim.key, model, prompt, temperature, max_output_tokens, json_mode
                )
            except urllib.error.HTTPError as exc:
                body = gh._error_body(exc)
                if exc.code == 429:
                    lim.record_rejected(model, "429")
                    rotations += 1
                    kind = gh._classify_429(body)
                    if kind == "daily":
                        pool.exhausted.add((lim.idx, model))
                        print(f"  [429-DAY]  {lim.label} model={model} -> next key/model",
                              flush=True)
                    else:
                        cooldown = gh._retry_after(
                            exc, 60.0 if kind == "tpm" else gh.BASE_BACKOFF_S
                        )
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
                    print(f"  [{exc.code}] {lim.label} model={model}: {body[:160]}",
                          flush=True)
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
                        3.0, failover_deadline):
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

            lim.record_success(model, tokens)
            if finish and finish != "STOP":
                print(f"  [finish] model={model} finishReason={finish}",
                      flush=True)
            return {"text": text, "model": model, "tokens": tokens,
                    "finish_reason": finish}

    raise RuntimeError(f"gemini_generate failed for all models: {last_exc}")


def get_daily_stats() -> dict:
    gh = _load_harness()
    return gh.get_daily_stats()
