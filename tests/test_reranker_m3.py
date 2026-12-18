# test_reranker_m3.py
"""Milestone 3 unit tests (stdlib unittest, no LM Studio required).

Proves:
  1. The cross-encoder is loaded EXACTLY ONCE per process (warm-load
     singleton) no matter how many times it is requested.
  2. Every expanded context string produced by ``rerank_and_expand`` is an
     EXACT substring of the verbatim page text stored in
     ``data/pages/{book_id}.jsonl`` -- i.e. expansion never paraphrases.
  3. ``rerank_and_expand`` returns a deterministic, bounded result list and
     degrades gracefully when expansion finds no page-store coverage.

Run:  .venv/Scripts/python.exe -m unittest tests.test_reranker_m3 -v
"""

import json
import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import config  # noqa: E402
import reranker  # noqa: E402
from reranker import cross_encoder, page_store  # noqa: E402

STORE_PATH = os.path.join(BASE_DIR, "faiss_store", "chunk_store.json")


def _load_chunks_for_book(book_id, n=40):
    with open(STORE_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    out = [dict(c) for c in chunks if c.get("book_id") == book_id][:n]
    return out


class TestCrossEncoderLoadOnce(unittest.TestCase):
    def test_loads_once_per_process(self):
        before = cross_encoder.load_count()
        m1 = cross_encoder.get_reranker()
        cross_encoder.warmup()
        scores1 = cross_encoder.score_pairs(
            "what is photosynthesis", ["plants make food", "cars have wheels"])
        m2 = cross_encoder.get_reranker()
        scores2 = cross_encoder.score_pairs(
            "what is photosynthesis", ["plants make food", "cars have wheels"])
        self.assertIs(m1, m2, "get_reranker() must return the same instance")
        self.assertEqual(cross_encoder.load_count(), before + 1,
                         "cross-encoder weights must be loaded exactly once")
        self.assertEqual(len(scores1), 2)
        self.assertEqual(len(scores2), 2)
        # determinism: identical inputs -> identical scores
        self.assertEqual(scores1, scores2)


class TestVerbatimExpansion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # pick a book with a healthy page store
        cls.book_id = "ncert_class06_science_curiosity"
        cls.chunks = _load_chunks_for_book(cls.book_id, n=40)
        if len(cls.chunks) < config.RERANK_CANDIDATES:
            # fall back to any chunks with pdf_idx coverage
            with open(STORE_PATH, encoding="utf-8") as f:
                allc = json.load(f)
            cls.chunks = [dict(c) for c in allc
                          if c.get("book_id") == cls.book_id][:40]
        assert cls.chunks, "no chunks found for test book"

    def test_every_expanded_context_is_verbatim_substring(self):
        fused = [dict(c, score=1.0 / (i + 1), search_type="hybrid")
                 for i, c in enumerate(self.chunks)]
        results = reranker.rerank_and_expand(
            "How do plants make their food?", fused, k=5)
        self.assertGreater(len(results), 0)
        n_expanded = 0
        for res in results:
            if not res.get("expanded_page"):
                continue
            n_expanded += 1
            book_id = page_store.book_id_for_chunk(res)
            rec = page_store.get_page_for_book(book_id, res.get("pdf_idx"))
            self.assertIsNotNone(rec,
                                 f"page {res.get('pdf_idx')} missing for {book_id}")
            page_text = rec["text"]
            # EXACT substring guarantee: expanded context is unmodified raw
            # page text pulled from data/pages/{book_id}.jsonl
            self.assertIn(res["chunk_text"], page_text)
            self.assertEqual(res["pdf_idx"], rec["pdf_idx"])
        self.assertGreater(n_expanded, 0,
                           "expected at least one expanded page result")

    def test_result_shape_and_bounds(self):
        fused = [dict(c, score=1.0 / (i + 1), search_type="hybrid")
                 for i, c in enumerate(self.chunks)]
        results = reranker.rerank_and_expand("test query", fused, k=7)
        n_out = max(7, config.RERANK_TOP_K)
        self.assertLessEqual(len(results), min(n_out, config.EXPANSION_MAX_RESULTS))
        for r in results:
            for f in ("chunk_text", "source_filename", "pdf_idx", "book_id"):
                self.assertIn(f, r)

    def test_graceful_fallback_without_page_store(self):
        # chunks whose doc_id maps to no book -> expansion yields nothing,
        # must fall back to reranked chunk-level results of length k
        fake = [{
            "doc_id": "No/Such/Book.pdf",
            "chunk_id": f"fake_{i}",
            "source_filename": "fake.pdf",
            "chunk_text": f"unique token alpha beta gamma delta {i}",
            "pdf_idx": 1000 + i,
            "printed_label": str(i),
            "book_id": "",
            "score": 1.0 / (i + 1),
            "search_type": "hybrid",
        } for i in range(config.RERANK_CANDIDATES)]
        results = reranker.rerank_and_expand("alpha beta", fake, k=5)
        # M11: output length is max(k, RERANK_TOP_K) capped by candidates.
        expected = min(max(5, config.RERANK_TOP_K), len(fake))
        self.assertEqual(len(results), expected)
        self.assertTrue(all(not r.get("expanded_page") for r in results))
        self.assertTrue(all("chunk_text" in r for r in results))


if __name__ == "__main__":
    unittest.main()
