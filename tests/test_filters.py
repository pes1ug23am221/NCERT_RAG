# test_filters.py
"""Milestone 2 unit tests (stdlib unittest, no LM Studio required).

Proves:
  1. Filtered semantic (FAISS) search returns k results when k chunks match,
     even when the unfiltered top-k contains ZERO matches (oversampling /
     full-scan guarantee).
  2. Filtered BM25 keyword search behaves the same way.
  3. hybrid_search() accepts filters and returns only matching chunks.
  4. rag_query() remains backward-compatible (same signature/return shape)
     and works with and without filters.

Run:  .venv/Scripts/python.exe -m unittest tests.test_filters -v
"""

import json
import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import numpy as np  # noqa: E402

import config  # noqa: E402
import metadata_filters  # noqa: E402
import rag_pipeline  # noqa: E402
import embeddings as emb_mod  # noqa: E402
import faiss_store.vector_store as vector_store  # noqa: E402
import bm25_search.keyword_search as keyword_search  # noqa: E402
from generation import generate  # noqa: E402

DIM = 32

# Two real book_ids / relative_paths from data/metadata.json for book_id filter
with open(os.path.join(BASE_DIR, "data", "metadata.json"), encoding="utf-8") as f:
    _META = json.load(f)
BOOK_A = _META[0]           # class 6 book
BOOK_B = _META[10]          # different class/subject


def _make_chunks():
    """Build synthetic chunks: 8 'Physics' class-10 chunks whose embeddings are
    ORTHOGONAL to the query direction (so unfiltered top-k never contains
    them), plus filler chunks aligned with the query."""
    chunks = []
    rng = np.random.RandomState(0)
    # query direction
    qdir = np.zeros(DIM, dtype=np.float32)
    qdir[0] = 1.0

    # 12 filler chunks aligned with query (will dominate unfiltered top-k)
    for i in range(12):
        v = qdir + 0.01 * rng.randn(DIM).astype(np.float32)
        chunks.append({
            "doc_id": BOOK_B["relative_path"],
            "chunk_id": f"fill_{i}",
            "source_filename": BOOK_B["filename"],
            "chunk_text": f"filler solar system planet orbit gravity {i}",
            "position": i,
            "class": BOOK_B["class"],
            "class_label": BOOK_B["class_label"],
            "subject": BOOK_B["subject"],
            "title": BOOK_B["title"],
            "stream": BOOK_B["stream"],
            "pdf_idx": i,
            "printed_label": str(i + 1),
            "_emb": v,
        })
    # 8 target chunks with a DIFFERENT subject, orthogonal-ish embeddings
    for i in range(8):
        v = np.zeros(DIM, dtype=np.float32)
        v[1 + (i % 4)] = 1.0  # disjoint from query dim 0
        v += 0.01 * rng.randn(DIM).astype(np.float32)
        chunks.append({
            "doc_id": BOOK_A["relative_path"],
            "chunk_id": f"tgt_{i}",
            "source_filename": BOOK_A["filename"],
            "chunk_text": f"photosynthesis chlorophyll sunlight leaf {i}",
            "position": i,
            "class": BOOK_A["class"],
            "class_label": BOOK_A["class_label"],
            "subject": "Biology",
            "title": "Target Book",
            "stream": "Science",
            "pdf_idx": 100 + i,
            "printed_label": str(100 + i),
            "_emb": v,
        })
    return chunks, qdir


class FilterTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Milestone-3 rerank/expansion is tested separately; pin it off here
        # so these tests exercise the pure M2 filter path.
        cls._saved_rerank = config.RERANK_ENABLED
        config.RERANK_ENABLED = False
        cls.chunks, cls.qdir = _make_chunks()
        embs = np.stack([c.pop("_emb") for c in cls.chunks]).astype(np.float32)
        # fresh module state
        vector_store._index = None
        vector_store._chunk_store = []
        vector_store.create_index(DIM)
        vector_store.add_chunks(cls.chunks, embs)
        # rag_pipeline checks ``faiss_store._index`` on the PACKAGE; pin the
        # synthetic index there so hybrid_search does not reload real indices.
        import faiss_store
        faiss_store._index = vector_store._index
        keyword_search._bm25_index = None
        keyword_search._chunks = []
        keyword_search.create_index(cls.chunks)

    @classmethod
    def tearDownClass(cls):
        config.RERANK_ENABLED = cls._saved_rerank

    def tearDown(self):
        # restore patched functions
        emb_mod.embed_query = self._orig_embed_query
        generate.generate_answer = self._orig_gen_answer

    def setUp(self):
        self._orig_embed_query = emb_mod.embed_query
        self._orig_gen_answer = generate.generate_answer


class TestSemanticFilters(FilterTestBase):
    def test_unfiltered_topk_has_no_targets(self):
        res = vector_store.search(self.qdir.copy(), k=5)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(r["subject"] != "Biology" for r in res))

    def test_filtered_returns_k_when_k_matches(self):
        # subject filter matches exactly the 8 target chunks; k=5 < 8
        res = vector_store.search(
            self.qdir.copy(), k=5, filters={"subject": "Biology"})
        self.assertEqual(len(res), 5)
        self.assertTrue(all(r["subject"] == "Biology" for r in res))
        self.assertTrue(all(r["book_id"] == BOOK_A["book_id"] for r in res))

    def test_narrow_filter_returns_all_matches(self):
        # book_id filter -> exactly the 8 target chunks; ask k=10 (>matches)
        res = vector_store.search(
            self.qdir.copy(), k=10,
            filters={"book_id": BOOK_A["book_id"]})
        self.assertEqual(len(res), 8)

    def test_class_filter_variants(self):
        for fv in (BOOK_A["class"], str(BOOK_A["class"]),
                   BOOK_A["class_label"]):
            res = vector_store.search(
                self.qdir.copy(), k=4, filters={"class": fv})
            self.assertEqual(len(res), 4, f"class filter {fv!r}")
            self.assertTrue(
                all(r["class_label"] == BOOK_A["class_label"] for r in res))

    def test_combined_filters(self):
        res = vector_store.search(
            self.qdir.copy(), k=5,
            filters={"subject": "Biology", "stream": "Science",
                     "book_id": BOOK_A["book_id"]})
        self.assertEqual(len(res), 5)

    def test_no_match_returns_empty(self):
        res = vector_store.search(
            self.qdir.copy(), k=5, filters={"subject": "NoSuchSubject"})
        self.assertEqual(res, [])

    def test_result_fields_present(self):
        res = vector_store.search(self.qdir.copy(), k=1)
        r = res[0]
        for f in ("class_label", "subject", "title", "stream",
                  "pdf_idx", "printed_label", "book_id"):
            self.assertIn(f, r)


class TestBM25Filters(FilterTestBase):
    def test_bm25_filtered_returns_k(self):
        res = keyword_search.search(
            "photosynthesis chlorophyll leaf", k=4,
            filters={"subject": "Biology"})
        self.assertEqual(len(res), 4)
        self.assertTrue(all(r["subject"] == "Biology" for r in res))

    def test_bm25_unfiltered_baseline(self):
        res = keyword_search.search("photosynthesis chlorophyll leaf", k=20)
        self.assertGreaterEqual(len(res), 8)


class TestHybridAndRagQuery(FilterTestBase):
    def _patch_embed(self):
        emb_mod.embed_query = lambda q: self.qdir.copy()

    def test_hybrid_filtered(self):
        self._patch_embed()
        res = rag_pipeline.hybrid_search(
            "photosynthesis", k=5, mode="hybrid",
            filters={"subject": "Biology"})
        self.assertEqual(len(res), 5)
        self.assertTrue(all(r["subject"] == "Biology" for r in res))
        for f in ("pdf_idx", "printed_label", "book_id"):
            self.assertIn(f, res[0])

    def test_rag_query_backward_compatible(self):
        self._patch_embed()
        generate.generate_answer = lambda prompt: "mock answer"
        old_backend = config.RAG_BACKEND
        config.RAG_BACKEND = "local"
        try:
            out = rag_pipeline.rag_query("What is photosynthesis?")
        finally:
            config.RAG_BACKEND = old_backend
        self.assertEqual(set(out.keys()),
                         {"answer", "sources", "query", "search_mode"})
        self.assertEqual(out["answer"], "mock answer")
        self.assertEqual(out["query"], "What is photosynthesis?")
        self.assertEqual(len(out["sources"]), config.TOP_K)

    def test_rag_query_with_filters(self):
        self._patch_embed()
        generate.generate_answer = lambda prompt: "mock answer"
        old_backend = config.RAG_BACKEND
        config.RAG_BACKEND = "local"
        try:
            out = rag_pipeline.rag_query(
                "What is photosynthesis?", k=4,
                filters={"subject": "Biology"})
        finally:
            config.RAG_BACKEND = old_backend
        self.assertEqual(len(out["sources"]), 4)
        self.assertTrue(
            all(s["subject"] == "Biology" for s in out["sources"]))


if __name__ == "__main__":
    unittest.main()
