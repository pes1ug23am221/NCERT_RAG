# agent/env_keys.py
"""Portable Gemini key & pool loader (.env / env vars + optional local harness).

Allows anyone cloning the repository to run out-of-the-box with standard
``GEMINI_API_KEY`` / ``GEMINI_API_KEYS`` in the environment or ``.env``,
while seamlessly reusing ``d:/abc/gemini_harness.py`` + ``.gemini_keys``
when present. Keys are NEVER printed or returned in error messages.

Provides a shared ``POOL_LOCK`` so multi-threaded eval (``--workers N``)
can safely share a single key pool across threads.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEGACY_HARNESS_DIR = os.getenv("GEMINI_HARNESS_DIR", r"d:\abc")
LEGACY_KEYS_PATH = os.getenv(
    "GEMINI_KEYS_FILE", os.path.join(LEGACY_HARNESS_DIR, ".gemini_keys"))

POOL_LOCK = threading.Lock()
_ENV_LOADED = False


def load_dotenv(path: str | None = None) -> None:
    """Minimal stdlib .env loader (no python-dotenv dependency required)."""
    global _ENV_LOADED
    if _ENV_LOADED and path is None:
        return
    env_path = path or os.path.join(BASE_DIR, ".env")
    if os.path.isfile(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for raw in f:
                    ln = raw.strip()
                    if not ln or ln.startswith("#") or "=" not in ln:
                        continue
                    k, v = ln.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and k not in os.environ:
                        os.environ[k] = v
        except OSError:
            pass
    if path is None:
        _ENV_LOADED = True


def load_gemini_keys() -> list[str]:
    """Resolve Gemini API keys from env/.env first, then optional key file."""
    load_dotenv()
    keys: list[str] = []
    multi = os.getenv("GEMINI_API_KEYS", "").strip()
    if multi:
        for part in re.split(r"[,;\r\n]+", multi):
            k = part.strip()
            if k and k not in keys:
                keys.append(k)
    single = os.getenv("GEMINI_API_KEY", "").strip()
    if single and single not in keys:
        keys.append(single)
    if not keys and LEGACY_KEYS_PATH and os.path.isfile(LEGACY_KEYS_PATH):
        with open(LEGACY_KEYS_PATH, "r", encoding="utf-8") as f:
            for ln in f:
                k = ln.strip()
                if k and not k.startswith("#") and k not in keys:
                    keys.append(k)
    return keys


# ── Standalone fallback harness (used when d:/abc/gemini_harness.py is absent)

class _StandaloneNoKeysAvailable(RuntimeError):
    pass


class _StandaloneLimiter:
    def __init__(self, idx: int, key: str):
        self.idx = idx
        self.key = key
        self.label = f"key{idx}[...{key[-6:]}]" if len(key) >= 6 else f"key{idx}"
        self._cooldowns: dict[str, float] = {}
        self.usage: dict[str, int] = {}

    def set_cooldown(self, model: str, seconds: float) -> None:
        self._cooldowns[model] = max(
            self._cooldowns.get(model, 0.0), time.monotonic() + float(seconds))

    def wait_time(self, model: str) -> float:
        return max(0.0, self._cooldowns.get(model, 0.0) - time.monotonic())

    def record_rejected(self, model: str, code: str) -> None:
        pass

    def record_success(self, model: str, tokens: int = 0) -> None:
        self.usage[model] = self.usage.get(model, 0) + 1


class _StandalonePool:
    def __init__(self, keys: list[str]):
        self.limiters = [_StandaloneLimiter(i, k) for i, k in enumerate(keys)]
        self.exhausted: set[tuple[int, str]] = set()
        self._rr = 0

    def pick(self, model: str, est_tokens: int = 0):
        avail = [
            lim for lim in self.limiters
            if (lim.idx, model) not in self.exhausted
        ]
        if not avail:
            raise _StandaloneNoKeysAvailable(f"all keys exhausted for {model}")
        # Rotate round-robin among keys with minimal cooldown wait
        n = len(avail)
        start = self._rr % n
        ordered = avail[start:] + avail[:start]
        self._rr += 1
        best = min(ordered, key=lambda l: l.wait_time(model))
        return best, best.wait_time(model)


class StandaloneHarness:
    """Drop-in minimal harness when external gemini_harness.py is not present."""

    API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
    MODELS = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ]
    MAX_RETRIES = 3
    MAX_ROTATIONS = 12
    BASE_BACKOFF_S = 2.0
    MAX_BACKOFF_S = 30.0
    NoKeysAvailable = _StandaloneNoKeysAvailable

    def __init__(self):
        self._pool: _StandalonePool | None = None

    def init_pool(self, keys: list[str]):
        self._pool = _StandalonePool(keys)
        return self._pool

    def _get_pool(self):
        if self._pool is None:
            raise RuntimeError("pool not initialised")
        return self._pool

    def get_daily_stats(self) -> dict:
        if self._pool is None:
            return {}
        return {lim.label: dict(lim.usage) for lim in self._pool.limiters}

    @staticmethod
    def _error_body(exc, limit: int = 1500) -> str:
        try:
            return exc.read().decode("utf-8", errors="replace")[:limit]
        except Exception:
            return str(exc)[:limit]

    @staticmethod
    def _classify_429(body: str) -> str:
        low = (body or "").lower()
        if "perday" in low or "daily" in low or "rpd" in low:
            return "daily"
        if "token" in low or "tpm" in low:
            return "tpm"
        return "rpm"

    @staticmethod
    def _retry_after(exc, default: float = 10.0) -> float:
        try:
            ra = exc.headers.get("Retry-After")
            if ra is not None:
                return float(ra)
        except Exception:
            pass
        return float(default)

    @staticmethod
    def _parse_json_response(text: str):
        raw = (text or "").strip()
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
        try:
            return json.loads(raw)
        except Exception:
            i, j = raw.find("{"), raw.rfind("}")
            if i != -1 and j > i:
                return json.loads(raw[i:j + 1])
            raise


def load_harness_and_pool():
    """Return ``(harness, pool)`` using external gemini_harness if available,
    otherwise the built-in StandaloneHarness with env/.env keys."""
    keys = load_gemini_keys()
    if not keys:
        raise RuntimeError(
            "No Gemini API keys found. Set GEMINI_API_KEY in .env or the "
            "environment (see .env.example)."
        )
    ext_file = os.path.join(LEGACY_HARNESS_DIR, "gemini_harness.py")
    if os.path.isfile(ext_file):
        if LEGACY_HARNESS_DIR not in sys.path:
            sys.path.insert(0, LEGACY_HARNESS_DIR)
        import gemini_harness  # noqa: E402
        gemini_harness.init_pool(keys)
        return gemini_harness, gemini_harness._get_pool()
    h = StandaloneHarness()
    pool = h.init_pool(keys)
    return h, pool
