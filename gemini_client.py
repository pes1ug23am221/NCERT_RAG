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
import sys
import time
import urllib.error
import urllib.request

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
HARNESS_DIR = r"d:\abc"
KEYS_PATH = os.path.join(HARNESS_DIR, ".gemini_keys")

_pool = None
_harness = None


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
                json_mode: bool) -> tuple[str, int]:
    """Single generateContent call with a custom payload. Returns (text, tokens)."""
    gh = _harness
    url = f"{gh.API_BASE}/{model}:generateContent?key={api_key}"
    gen_config = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if json_mode:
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
    with urllib.request.urlopen(req, timeout=90) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    parts = body["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    tokens = body.get("usageMetadata", {}).get("totalTokenCount", 0)
    return text.strip(), int(tokens)


def gemini_generate(prompt: str, preferred_model: str,
                    temperature: float = 0.2,
                    max_output_tokens: int = 1024,
                    json_mode: bool = False,
                    max_rotations: int = 24) -> dict:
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
    models = [preferred_model] + [m for m in gh.MODELS if m != preferred_model]
    last_exc = None
    est_tokens = len(prompt) // 4 + max_output_tokens + 256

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
                if wait >= 5.0:
                    print(f"  [wait] {wait:4.1f}s  {lim.label} model={model}", flush=True)
                time.sleep(wait)
            try:
                text, tokens = _call_model(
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
                    backoff = min(gh.BASE_BACKOFF_S * 2 ** (genuine_attempts - 1),
                                  gh.MAX_BACKOFF_S)
                    print(f"  [{exc.code}] {lim.label} model={model} "
                          f"attempt={genuine_attempts}/{gh.MAX_RETRIES} "
                          f"sleeping {backoff}s", flush=True)
                    time.sleep(backoff)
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
                backoff = min(gh.BASE_BACKOFF_S * 2 ** (genuine_attempts - 1),
                              gh.MAX_BACKOFF_S)
                print(f"  [timeout] {lim.label} model={model} "
                      f"attempt={genuine_attempts}/{gh.MAX_RETRIES} "
                      f"sleeping {backoff}s: {exc}", flush=True)
                time.sleep(backoff)
                last_exc = exc
                continue
            except json.JSONDecodeError as exc:
                lim.record_rejected(model, "json")
                genuine_attempts += 1
                print(f"  [bad JSON] {lim.label} model={model} "
                      f"attempt={genuine_attempts}: {exc}", flush=True)
                last_exc = exc
                if genuine_attempts < gh.MAX_RETRIES:
                    time.sleep(3)
                continue

            lim.record_success(model, tokens)
            return {"text": text, "model": model, "tokens": tokens}

    raise RuntimeError(f"gemini_generate failed for all models: {last_exc}")


def get_daily_stats() -> dict:
    gh = _load_harness()
    return gh.get_daily_stats()
