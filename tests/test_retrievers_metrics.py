import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_retrieval_audit.metrics import (average_precision, evaluate_run,
                                         ndcg_at_k, precision_at_k,
                                         recall_at_k, reciprocal_rank)
from rag_retrieval_audit.models import AuditError, Chunk, Hit
from rag_retrieval_audit.retrievers import (BM25Retriever, HybridRetriever,
                                            TfidfRetriever, hits_to_doc_run,
                                            reciprocal_rank_fusion)


def chunk(cid, doc, text):
    return Chunk(cid, doc, text, 0, 0, len(text), "fixed")


CHUNKS = [
    chunk("a#0", "a", "the cat sat on the mat cat"),
    chunk("b#0", "b", "dogs bark loudly at night"),
    chunk("c#0", "c", "cat and dog are common pets"),
    chunk("d#0", "d", "quantum computers use qubits"),
]


class RetrieverTests(unittest.TestCase):
    def test_bm25_ranks_term_dense_doc_first(self):
        hits = BM25Retriever(CHUNKS).search("cat", top_k=3)
        self.assertEqual(hits[0].doc_id, "a")  # tf=2 beats tf=1
        self.assertEqual([h.rank for h in hits], list(range(1, len(hits) + 1)))
        self.assertNotIn("d", [h.doc_id for h in hits])

    def test_tfidf_cosine_bounds_and_ranking(self):
        hits = TfidfRetriever(CHUNKS).search("cat mat", top_k=4)
        self.assertEqual(hits[0].doc_id, "a")
        self.assertTrue(all(0 < h.score <= 1.0 + 1e-9 for h in hits))

    def test_hybrid_returns_fused_hits(self):
        hits = HybridRetriever(CHUNKS).search("cat dog", top_k=3)
        self.assertTrue(hits)
        self.assertIn(hits[0].doc_id, {"a", "c"})

    def test_rrf_hand_computed(self):
        r1 = [Hit("x#0", "x", 9.0, 1), Hit("y#0", "y", 8.0, 2)]
        r2 = [Hit("y#0", "y", 0.9, 1), Hit("x#0", "x", 0.8, 2)]
        fused = reciprocal_rank_fusion([r1, r2], rrf_k=60)
        # symmetric ranks -> equal scores, tie broken by chunk_id
        self.assertAlmostEqual(fused[0].score, 1 / 61 + 1 / 62)
        self.assertEqual([h.chunk_id for h in fused], ["x#0", "y#0"])
        weighted = reciprocal_rank_fusion([r1, r2], rrf_k=60, weights=[2.0, 1.0])
        self.assertEqual(weighted[0].chunk_id, "x#0")

    def test_retriever_input_validation(self):
        with self.assertRaises(AuditError):
            BM25Retriever([])
        retriever = BM25Retriever(CHUNKS)
        for bad_top_k in (0, -1):
            with self.assertRaises(AuditError):
                retriever.search("cat", top_k=bad_top_k)
        with self.assertRaises(AuditError):
            retriever.search("   ")
        with self.assertRaises(AuditError):
            reciprocal_rank_fusion([], rrf_k=0)

    def test_unknown_terms_return_no_hits(self):
        self.assertEqual(BM25Retriever(CHUNKS).search("zebra"), [])
        self.assertEqual(TfidfRetriever(CHUNKS).search("zebra"), [])

    def test_hits_to_doc_run_dedupes(self):
        hits = [Hit("a#0", "a", 3, 1), Hit("a#1", "a", 2, 2), Hit("b#0", "b", 1, 3)]
        self.assertEqual(hits_to_doc_run(hits), ["a", "b"])


class MetricTests(unittest.TestCase):
    # ranked: d2 (grade1) rank1, dx unjudged rank2, d1 (grade2) rank3, d3 grade1 missing
    RANKED = ["d2", "dx", "d1"]
    QREL = {"d1": 2.0, "d2": 1.0, "d3": 1.0}

    def test_recall_precision_hit_hand_values(self):
        self.assertAlmostEqual(recall_at_k(self.RANKED, self.QREL, 1), 1 / 3)
        self.assertAlmostEqual(recall_at_k(self.RANKED, self.QREL, 3), 2 / 3)
        self.assertAlmostEqual(precision_at_k(self.RANKED, self.QREL, 3), 2 / 3)
        self.assertAlmostEqual(precision_at_k(self.RANKED, self.QREL, 5), 2 / 5)

    def test_mrr_and_average_precision_hand_values(self):
        self.assertAlmostEqual(reciprocal_rank(self.RANKED, self.QREL), 1.0)
        self.assertAlmostEqual(reciprocal_rank(["dx", "d1"], self.QREL), 0.5)
        # AP = (1/1 + 2/3) / 3 relevant
        self.assertAlmostEqual(average_precision(self.RANKED, self.QREL),
                               (1.0 + 2 / 3) / 3)

    def test_ndcg_hand_value(self):
        dcg = (2**1 - 1) / math.log2(2) + 0 + (2**2 - 1) / math.log2(4)
        idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3) \
            + (2**1 - 1) / math.log2(4)
        self.assertAlmostEqual(ndcg_at_k(self.RANKED, self.QREL, 3), dcg / idcg)
        self.assertAlmostEqual(ndcg_at_k(["d1", "d2", "d3"], self.QREL, 3), 1.0)

    def test_metric_validation(self):
        with self.assertRaises(AuditError):
            recall_at_k(self.RANKED, self.QREL, 0)
        with self.assertRaises(AuditError):
            recall_at_k(self.RANKED, {"d1": 0.0}, 3)
        with self.assertRaises(AuditError):
            ndcg_at_k(self.RANKED, {}, 3)

    def test_evaluate_run_aggregate_and_skipped(self):
        result = evaluate_run(
            {"q1": ["d1", "d2"], "q2": ["dx"]},
            {"q1": {"d1": 1.0, "d2": 1.0}, "q2": {"d9": 0.0}}, ks=(1, 2))
        self.assertEqual(result["num_queries"], 1)
        self.assertEqual(result["skipped_queries"], ["q2"])
        self.assertAlmostEqual(result["aggregate"]["recall@2"], 1.0)
        self.assertAlmostEqual(result["aggregate"]["mrr"], 1.0)
        with self.assertRaises(AuditError):
            evaluate_run({}, {"q1": {"d1": 0.0}})

    def test_duplicate_docs_in_run_counted_once(self):
        self.assertAlmostEqual(recall_at_k(["d1", "d1", "d1"], {"d1": 1.0, "d2": 1.0}, 3),
                               0.5)


if __name__ == "__main__":
    unittest.main()
