# verify_m0.py
"""Milestone 0 environment & resource preflight check (READ-ONLY).

Verifies data files, index files, LM Studio endpoints, the existing RAG
pipeline smoke test, the Gemini harness, and required Python packages.
Does NOT modify any RAG code or rebuild any index. All print() output is
strictly ASCII-only for Windows cp1252 console safety.
"""

import hashlib
import importlib.util
import json
import os
import sys
import time
import urllib.request
import urllib.error

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

FAILURES = []


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}")


def _fail(msg):
    print(f"[FAIL] {_ascii(msg)}")
    FAILURES.append(str(msg))


def _info(msg):
    print(f"[INFO] {_ascii(msg)}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_json(url, payload, timeout=60):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ── 1. Data & index files ────────────────────────────────────────────────────

def check_data_files():
    print("\n=== 1. DATA & INDEX FILES ===")

    metadata_path = os.path.join(BASE_DIR, "data", "metadata.json")
    books_dir = os.path.join(BASE_DIR, "data", "books")
    required = [
        (metadata_path, "data/metadata.json"),
        (os.path.join(BASE_DIR, "faiss_store", "index.faiss"), "faiss_store/index.faiss"),
        (os.path.join(BASE_DIR, "faiss_store", "chunk_store.json"), "faiss_store/chunk_store.json"),
        (os.path.join(BASE_DIR, "bm25_search", "bm25_index.json"), "bm25_search/bm25_index.json"),
        (os.path.join(BASE_DIR, "data", "embeddings.npy"), "data/embeddings.npy"),
    ]
    for path, label in required:
        if os.path.isfile(path):
            _ok(f"exists: {label} ({os.path.getsize(path):,} bytes)")
        else:
            _fail(f"missing: {label}")

    if os.path.isdir(books_dir):
        pdf_count = 0
        for _root, _dirs, files in os.walk(books_dir):
            pdf_count += sum(1 for f in files if f.lower().endswith(".pdf"))
        _ok(f"exists: data/books/ ({pdf_count} PDFs)")
    else:
        _fail("missing: data/books/")

    # metadata.json book count
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        n = len(meta)
        if n == 76:
            _ok(f"data/metadata.json contains {n} books (expected 76)")
        else:
            _fail(f"data/metadata.json contains {n} books (expected 76)")
    except Exception as exc:
        _fail(f"could not parse data/metadata.json: {exc}")


# ── 2. Baseline SHA-256 hashes ───────────────────────────────────────────────

def check_hashes():
    print("\n=== 2. BASELINE SHA-256 HASHES ===")
    for rel in ("faiss_store/index.faiss", "bm25_search/bm25_index.json"):
        path = os.path.join(BASE_DIR, rel)
        if os.path.isfile(path):
            _ok(f"{rel} sha256={_sha256(path)}")
        else:
            _fail(f"cannot hash missing file: {rel}")


# ── 3. LM Studio endpoints ───────────────────────────────────────────────────

def check_lm_studio():
    print("\n=== 3. LM STUDIO ENDPOINTS ===")
    import config
    base = config.LM_STUDIO_BASE_URL.rstrip("/")

    # Embedding model: expect 768-d vector
    try:
        resp = _http_json(
            f"{base}/embeddings",
            {"model": "text-embedding-nomic-embed-text-v1.5", "input": "ping"},
            timeout=120,
        )
        data = resp.get("data") or []
        if data and "embedding" in data[0]:
            dim = len(data[0]["embedding"])
            if dim == 768:
                _ok(f"embedding model OK: text-embedding-nomic-embed-text-v1.5 ({dim}d)")
            else:
                _fail(f"embedding dim mismatch: got {dim}, expected 768")
        else:
            _fail(f"unexpected embeddings response: {str(resp)[:200]}")
    except Exception as exc:
        _fail(f"embedding endpoint failed: {exc}")

    # LLM chat model
    try:
        resp = _http_json(
            f"{base}/chat/completions",
            {
                "model": "qwen/qwen3-4b",
                "messages": [{"role": "user", "content": "Reply with the word OK."}],
                "max_tokens": 512,
                "temperature": 0.0,
            },
            timeout=120,
        )
        choices = resp.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = (msg.get("content") or "").strip()
        if content:
            _ok(f"LLM model OK: qwen/qwen3-4b (reply: {content[:40]!r})")
        else:
            _fail(f"empty chat response: {str(resp)[:200]}")
    except Exception as exc:
        _fail(f"chat endpoint failed: {exc}")


# ── 4. Existing RAG smoke test ───────────────────────────────────────────────

def check_rag_smoke():
    print("\n=== 4. RAG QUERY SMOKE TEST ===")
    try:
        import rag_pipeline
        t0 = time.time()
        result = None
        answer = ""
        sources = []
        # qwen3-4b is a thinking model: reasoning tokens can consume the
        # whole MAX_TOKENS_RESPONSE budget (empty content) or exceed the
        # 120s HTTP timeout. Retry up to 3 attempts before declaring failure.
        for attempt in range(1, 4):
            try:
                result = rag_pipeline.rag_query("What is Ohm's law?")
                answer = (result.get("answer") or "").strip()
                sources = result.get("sources") or []
            except Exception as exc:
                _info(f"rag_query attempt {attempt} raised: {exc}")
                answer, sources = "", []
            if answer and sources:
                break
            if attempt < 3:
                _info(f"rag_query attempt {attempt} unusable; retrying...")
        elapsed = time.time() - t0
        if answer and sources:
            _ok(f"rag_query returned non-empty answer ({len(answer)} chars) and {len(sources)} sources in {elapsed:.1f}s")
            _info(f"answer preview: {answer[:120]!r}")
            top = sources[0]
            _info(f"top source: {top.get('source_filename')} (score={top.get('score')})")
        else:
            _fail(f"rag_query returned empty answer or no sources (answer={len(answer)} chars, sources={len(sources)})")
    except Exception as exc:
        _fail(f"rag_query smoke test raised: {exc}")


# ── 5. Gemini harness ────────────────────────────────────────────────────────

def check_gemini_harness():
    print("\n=== 5. GEMINI HARNESS ===")
    harness_path = r"d:\abc\gemini_harness.py"
    keys_path = r"d:\abc\.gemini_keys"

    if not os.path.isfile(harness_path):
        _fail(f"missing harness: {harness_path}")
        return
    _ok(f"harness exists: {harness_path}")

    if not os.path.isfile(keys_path):
        _fail(f"missing keys file: {keys_path}")
        return

    # Count non-empty lines WITHOUT printing key contents
    try:
        with open(keys_path, "r", encoding="utf-8") as f:
            keys = [ln.strip() for ln in f if ln.strip()]
        _ok(f".gemini_keys detected ({len(keys)} key(s))")
    except Exception as exc:
        _fail(f"could not read .gemini_keys: {exc}")
        return

    try:
        abc_dir = os.path.dirname(harness_path)
        if abc_dir not in sys.path:
            sys.path.insert(0, abc_dir)
        import gemini_harness

        gemini_harness.init_pool(keys)
        stats = gemini_harness.get_daily_stats()
        _ok("get_daily_stats() returned:")
        print(json.dumps(stats, indent=2, sort_keys=True))
    except Exception as exc:
        _fail(f"gemini harness check failed: {exc}")


# ── 6. Python packages ───────────────────────────────────────────────────────

def check_packages():
    print("\n=== 6. PYTHON PACKAGES ===")
    packages = [
        "faiss", "numpy", "pypdf", "rank_bm25", "requests",
        "pymupdf", "pymupdf4llm", "sentence_transformers",
    ]
    for name in packages:
        spec = importlib.util.find_spec(name)
        if spec is None:
            _info(f"{name}: NOT INSTALLED (needed for later milestones)" if name in ("pymupdf", "pymupdf4llm", "sentence_transformers") else f"{name}: NOT INSTALLED")
            if name in ("faiss", "numpy", "pypdf", "rank_bm25", "requests"):
                _fail(f"required package missing: {name}")
            continue
        try:
            mod = __import__(name)
            ver = getattr(mod, "__version__", "unknown")
        except Exception:
            ver = "unknown"
        _ok(f"{name}: installed (version {ver})")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  MILESTONE 0 PRE-FLIGHT CHECK  (read-only)")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_data_files()
    check_hashes()
    check_lm_studio()
    check_rag_smoke()
    check_gemini_harness()
    check_packages()

    print("\n" + "=" * 62)
    if FAILURES:
        print(f"  RESULT: {len(FAILURES)} CHECK(S) FAILED")
        for f in FAILURES:
            print(f"    - {f}")
        print("=" * 62)
        sys.exit(1)
    print("  RESULT: ALL CHECKS PASSED")
    print("=" * 62)
    sys.exit(0)


if __name__ == "__main__":
    main()
