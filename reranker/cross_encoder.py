# reranker/cross_encoder.py
"""Warm-loaded cross-encoder singleton (Milestone 3).

The model is loaded LAZILY on first use and cached for the lifetime of the
process, so ``sentence-transformers``/``torch`` import cost and model load
happen exactly once. All inference runs on CPU.

If the model cannot be loaded (missing dependency, no network for the first
download, etc.) ``get_reranker()`` raises; callers should catch and fall
back to the un-reranked RRF order so the pipeline stays backward-compatible.
"""

import os
import sys
import threading

import config

_model = None
_load_attempted = False
_load_error = None
_load_count = 0
_LOCK = threading.Lock()


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def get_reranker():
    """Return the shared CrossEncoder instance, loading it on first call."""
    global _model, _load_attempted, _load_error, _load_count
    if _model is not None:
        return _model
    with _LOCK:
        if _model is not None:
            return _model
        if _load_attempted:
            if _load_error is not None:
                raise _load_error
            raise RuntimeError("cross-encoder unavailable")
        _load_attempted = True
        try:
            # Keep torch CPU thread count modest; the eval box shares the CPU
            # with LM Studio.
            try:
                import torch
                torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
            except Exception:
                pass
            from sentence_transformers import CrossEncoder
            name = getattr(config, "RERANKER_MODEL",
                           "cross-encoder/ms-marco-MiniLM-L-6-v2")
            max_length = int(getattr(config, "RERANKER_MAX_LENGTH", 512))
            _model = CrossEncoder(name, device="cpu", max_length=max_length)
            _load_count += 1
            print(f"[RERANK] loaded cross-encoder '{name}' on CPU "
                  f"(max_length={max_length})", flush=True)
            return _model
        except Exception as exc:  # noqa: BLE001 - degrade gracefully upstream
            _load_error = exc
            print(f"[WARN] {_ascii('cross-encoder load failed:')} {_ascii(exc)}",
                  flush=True)
            raise


def load_count() -> int:
    """Number of times the cross-encoder weights were loaded this process."""
    return _load_count


def warmup():
    """Run one tiny prediction so the first real query pays no warmup cost."""
    model = get_reranker()
    with _LOCK:
        model.predict([("warmup", "warmup")], batch_size=1, show_progress_bar=False)


def _truncate(text, max_chars):
    text = (text or "").strip()
    if max_chars and len(text) > max_chars:
        return text[:max_chars]
    return text


def score_pairs(query, texts, batch_size=None):
    """Score a list of candidate texts against ``query``.

    Returns a list of floats (higher = more relevant), same order as ``texts``.
    """
    model = get_reranker()
    bs = int(batch_size or getattr(config, "RERANKER_BATCH_SIZE", 32))
    max_chars = int(getattr(config, "RERANKER_MAX_CHARS", 6000))
    pairs = [(query, _truncate(t, max_chars)) for t in texts]
    if not pairs:
        return []
    with _LOCK:
        scores = model.predict(pairs, batch_size=bs, show_progress_bar=False)
    return [float(s) for s in scores]
