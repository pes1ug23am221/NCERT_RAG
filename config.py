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
EMBEDDING_PROVIDER   = os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
EMBEDDING_MODEL_NAME = os.getenv("LM_STUDIO_EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
HF_EMBEDDING_MODEL   = os.getenv("HF_EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5")
EMBEDDING_DIM        = 768
EMBED_BATCH_SIZE     = 32

# Number of parallel HTTP workers for embedding.
# 4 workers provides peak throughput (~195 chunks/sec) on RTX 3050.
EMBED_WORKERS: int = int(os.getenv("EMBED_WORKERS", "4"))

# ---- FAISS ----
FAISS_INDEX_TYPE     = "IndexFlatIP"   # cosine via inner product on normalised vecs
NORMALIZE_EMBEDDINGS = True

# ---- Retrieval ----
TOP_K               = 12
DEFAULT_SEARCH_MODE = "hybrid"   # "hybrid" | "semantic" | "keyword"
HYBRID_ALPHA        = 0.5        # semantic weight (0 = pure keyword, 1 = pure semantic)
RRF_K               = 60         # Reciprocal Rank Fusion constant

# ---- Milestone 3: cross-encoder rerank + page expansion ----
RERANK_ENABLED          = True
RERANKER_MODEL          = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
RERANK_CANDIDATES       = 30     # top RRF candidates scored by cross-encoder
RERANK_KEEP_CHUNKS      = 12     # chunks kept after stage-1 rerank (M11: no top-5 truncation)
RERANK_TOP_K            = 12     # minimum results returned after rerank
RERANKER_MAX_LENGTH     = 512    # cross-encoder token window
RERANKER_BATCH_SIZE     = 32
RERANKER_MAX_CHARS      = 6000   # char cap per candidate text
EXPANSION_ENABLED       = True
EXPANSION_PAGE_WINDOW   = 1      # +/- pages around each hit's pdf_idx
EXPANSION_MAX_RESULTS   = 40

# ---- Milestone 11: agentic pipeline ----
# The Milestone-8 TinyBERT ACCEPT/REJECT veto was removed in M11: reranker
# scores no longer gate or refuse queries. The ONLY pre-LLM skip fires when
# BOTH dense cosine similarity and the BM25 score are near zero.
NEAR_ZERO_DENSE_SCORE    = 0.05   # max semantic (cosine) score considered ~0
NEAR_ZERO_BM25_SCORE     = 0.5    # max keyword (BM25) score considered ~0
ANSWER_CONTEXT_K         = 12     # page-level excerpts fed to the answer LLM
ANSWER_TOKEN_BUDGET      = 40000  # 12 verbatim pages need >8k prompt tokens
# M17 dev ablation (eval_test_v2.json): k=12 beat k=24 on Page Hit@12
# (exact 0.878 vs 0.854, w1/w3 0.976 vs 0.951) and cut retrieval time ~2x.
AGENT_RETRIEVAL_K        = 12      # hybrid_search k per standalone query
# M19 accuracy-first agentic loop (Speculative Book Union + Reranked Union
# + 2-Pass Draft-and-Verify generation, ignoring latency/token cost).
AGENT_ACCURACY_FIRST     = True

# ---- Keyword Search (BM25) ----
BM25_K1 = 1.5
BM25_B  = 0.75

# ---- Generation / LLM ----
LLM_PROVIDER          = "local"
LLM_MODEL_NAME        = os.getenv("LM_STUDIO_LLM_MODEL", "qwen/qwen3-4b")
MAX_TOKENS_RESPONSE   = 512
PROMPT_TEMPLATE_PATH  = None   # defined in generation/prompt_template.py

# ---- Milestone 14: Gemini-only generation ----
# When False (default) NO chat/LLM generation ever falls back to the local
# LM Studio model: Gemini failures raise GeminiUnavailable instead.
# LM Studio is still used for query EMBEDDINGS (required by index.faiss).
ALLOW_LOCAL_LLM_FALLBACK = os.getenv(
    "ALLOW_LOCAL_LLM_FALLBACK", "0").strip().lower() in {"1", "true", "yes"}
# Backend used by rag_pipeline.rag_query(): "gemini" (default) or "local".
RAG_BACKEND = os.getenv("RAG_BACKEND", "gemini").strip().lower()
RAG_MAX_OUTPUT_TOKENS = 2048

# ---- Eval ----
EVAL_TOP_K = 5
