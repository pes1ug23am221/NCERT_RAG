# config.py

"""Configuration constants for the RAG pipeline.
Replace paths and parameters as needed for your environment.
"""

import os

# ---- Base directory (repo root) ----
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ---- LM Studio ----
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")

# ---- Paths ----
RAW_DOCS_DIR = os.getenv(
    "RAW_DOCS_DIR",
    os.path.join(BASE_DIR, "data", "books")
)

# Vector store paths (in faiss_store/)
def _resolve_path(primary: str, fallback: str) -> str:
    return primary if os.path.exists(primary) else (fallback if os.path.exists(fallback) else primary)

INDEX_PATH = os.getenv(
    "INDEX_PATH",
    _resolve_path(
        os.path.join(BASE_DIR, "faiss_store", "index.faiss"),
        os.path.join(BASE_DIR, "index.faiss")
    )
)
METADATA_PATH = os.getenv(
    "METADATA_PATH",
    _resolve_path(
        os.path.join(BASE_DIR, "faiss_store", "chunk_store.json"),
        os.path.join(BASE_DIR, "chunk_store.json")
    )
)
BM25_INDEX_PATH = os.getenv(
    "BM25_INDEX_PATH",
    _resolve_path(
        os.path.join(BASE_DIR, "bm25_search", "bm25_index.json"),
        os.path.join(BASE_DIR, "bm25_index.json")
    )
)

EMBEDDINGS_CACHE_PATH = os.path.join(BASE_DIR, "data", "embeddings.npy")

# ---- Chunking ----
CHUNK_SIZE_TOKENS    = 200
CHUNK_OVERLAP_TOKENS = 50
TOKENIZER_NAME       = "simple"

# ---- Embedding model ----
EMBEDDING_PROVIDER   = "local"
EMBEDDING_MODEL_NAME = os.getenv("LM_STUDIO_EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
EMBEDDING_DIM        = 768
EMBED_BATCH_SIZE     = 32

# Number of parallel HTTP workers for embedding.
# 4 workers provides peak throughput (~195 chunks/sec) on RTX 3050.
EMBED_WORKERS: int = int(os.getenv("EMBED_WORKERS", "4"))

# ---- FAISS ----
FAISS_INDEX_TYPE     = "IndexFlatIP"   # cosine via inner product on normalised vecs
NORMALIZE_EMBEDDINGS = True

# ---- Retrieval ----
TOP_K               = 5
DEFAULT_SEARCH_MODE = "hybrid"   # "hybrid" | "semantic" | "keyword"
HYBRID_ALPHA        = 0.5        # semantic weight (0 = pure keyword, 1 = pure semantic)
RRF_K               = 60         # Reciprocal Rank Fusion constant

# ---- Milestone 3: cross-encoder rerank + page expansion ----
RERANK_ENABLED          = True
RERANKER_MODEL          = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
RERANK_CANDIDATES       = 30     # top RRF candidates scored by cross-encoder
RERANK_KEEP_CHUNKS      = 5      # chunks kept after stage-1 rerank
RERANK_TOP_K            = 5      # minimum results returned after rerank
RERANKER_MAX_LENGTH     = 512    # cross-encoder token window
RERANKER_BATCH_SIZE     = 32
RERANKER_MAX_CHARS      = 6000   # char cap per candidate text
EXPANSION_ENABLED       = True
EXPANSION_PAGE_WINDOW   = 1      # +/- pages around each hit's pdf_idx
EXPANSION_MAX_RESULTS   = 40

# ---- Milestone 4b/8: agentic pipeline ----
AGENT_SUFFICIENCY_THRESHOLD = -1.65  # legacy single floor (pre-M8, kept for compat)
# Milestone 8 pooled-gating thresholds, calibrated on eval_tune_v2.json via
# ROC (see scripts/tune_m8.py -> tuning_roc_m8.md). pooled_max >= ACCEPT ->
# answer; [REJECT, ACCEPT) -> one Gemini sufficiency check; < REJECT ->
# retry once then refuse.
AGENT_ACCEPT_THRESHOLD     = -1.6397
AGENT_REJECT_THRESHOLD     = -6.3698
AGENT_RETRIEVAL_K         = 10      # hybrid_search k per standalone query
AGENT_CONTEXT_K           = 5       # page-level excerpts fed to the answer LLM

# ---- Keyword Search (BM25) ----
BM25_K1 = 1.5
BM25_B  = 0.75

# ---- Generation / LLM ----
LLM_PROVIDER          = "local"
LLM_MODEL_NAME        = os.getenv("LM_STUDIO_LLM_MODEL", "qwen/qwen3-4b")
MAX_TOKENS_RESPONSE   = 512
PROMPT_TEMPLATE_PATH  = None   # defined in generation/prompt_template.py

# ---- Eval ----
EVAL_TOP_K = 5
