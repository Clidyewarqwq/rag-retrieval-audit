import unittest

from rag_retrieval_audit import (Chunk, Document, EventBus, FusionConfig,
                                 PluginRegistry, Query, audit_citations, fuse,
                                 tune_fusion, verify_chunk_offsets)
from rag_retrieval_audit.core.plugins import RegistryError
from rag_retrieval_audit.models import AuditError, Hit


def hit(cid, doc, score, rank):
    return Hit(chunk_id=cid, doc_id=doc, score=score, rank=rank)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.a = [hit("c1", "d1", 10.0, 1), hit("c2", "d2", 5.0, 2)]
        self.b = [hit("c2", "d2", 0.9, 1), hit("c3", "d3", 0.1, 2)]

    def test_all_strategies_rank_shared_hit_first_or_present(self):
        for strategy in ("rrf", "combsum", "combmnz", "borda"):
            out = fuse([self.a, self.b], FusionConfig(strategy=strategy))
            self.assertEqual({h.chunk_id for h in out}, {"c1", "c2", "c3"})
            self.assertEqual([h.rank for h in out], [1, 2, 3])

    def test_alpha_extremes_pick_one_side(self):
        out = fuse([self.a, self.b], FusionConfig(alpha=1.0))
        self.assertEqual(out[0].chunk_id, "c1")
        out = fuse([self.a, self.b], FusionConfig(alpha=0.0))
        self.assertEqual(out[0].chunk_id, "c2")

    def test_invalid_config(self):
        for cfg in (FusionConfig(strategy="nope"), FusionConfig(alpha=2),
                    FusionConfig(rrf_k=0)):
            with self.assertRaises(AuditError):
                fuse([self.a], cfg)
        with self.assertRaises(AuditError):
            fuse([])

    def test_tune_fusion_holdout(self):
        chunks, queries, qrels = [], [], {}
        topics = ["apple orchard fruit", "rocket orbit space", "ocean wave tide",
                  "mountain snow peak", "river delta flood", "desert dune sand",
                  "forest pine moss", "volcano lava ash"]
        for i, text in enumerate(topics):
            chunks.append(Chunk(f"c{i}", f"d{i}", text + " common words here",
                                0, 0, len(text), "fixed"))
            queries.append(Query(f"q{i}", text.split()[0]))
            qrels[f"q{i}"] = {f"d{i}": 2}
        result = tune_fusion(chunks, queries, qrels)
        self.assertTrue(result["holdout"])
        self.assertEqual(result["num_train"] + result["num_validation"], 8)
        self.assertIn("validation", result["best"])
        self.assertGreater(len(result["trials"]), 10)
        self.assertEqual(set(result["validation_baselines"]),
                         {"bm25_only", "tfidf_only", "rrf_default"})

    def test_tune_small_set_flags_no_holdout(self):
        chunks = [Chunk("c0", "d0", "apple fruit", 0, 0, 11, "fixed")]
        result = tune_fusion(chunks, [Query("q0", "apple")], {"q0": {"d0": 1}})
        self.assertFalse(result["holdout"])
        self.assertIn("overfitting", result["note"])


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.docs = [Document("d1", "Plants convert sunlight into glucose."),
                     Document("d2", "Rockets reach orbit with thrust.")]
        self.chunks = [Chunk("c1", "d1", self.docs[0].text, 0, 0,
                             len(self.docs[0].text), "fixed"),
                       Chunk("c2", "d2", self.docs[1].text, 0, 0,
                             len(self.docs[1].text), "fixed")]

    def test_good_answer_passes(self):
        r = audit_citations(
            "Plants convert sunlight into glucose [d1#c1].",
            self.chunks, retrieved_ids=["c1"])
        self.assertEqual(r["verdict"], "pass")
        self.assertEqual(r["citation_coverage"], 1.0)
        self.assertEqual(r["citation_precision"], 1.0)

    def test_invented_and_unretrieved_and_uncited_flagged(self):
        r = audit_citations(
            "Plants convert sunlight into glucose [d9]. "
            "Rockets reach orbit with thrust [d2]. "
            "The moon is made of cheese.",
            self.chunks, retrieved_ids=["c1"])
        self.assertEqual(r["verdict"], "review")
        problems = [p for c in r["citations"] for p in c["problems"]]
        self.assertIn("unknown_source", problems)
        self.assertIn("not_in_retrieved_set", problems)
        self.assertEqual(len(r["uncited_claims"]), 1)

    def test_numeric_bibliography_and_low_support(self):
        r = audit_citations("Quantum bananas dance silently [1].",
                            self.chunks, bibliography=["d1"])
        self.assertIn("low_lexical_support", r["citations"][0]["problems"])

    def test_offset_verification(self):
        self.assertEqual(verify_chunk_offsets(self.chunks, self.docs), [])
        bad = [Chunk("cx", "d1", "wrong text", 0, 0, 5, "fixed"),
               Chunk("cy", "nope", "x", 0, 0, 1, "fixed")]
        probs = verify_chunk_offsets(bad, self.docs)
        self.assertEqual({p["problem"] for p in probs},
                         {"offset_mismatch", "unknown_document"})


class CoreTests(unittest.TestCase):
    def test_event_bus_isolates_handler_errors(self):
        bus = EventBus()
        seen = []
        bus.subscribe("x", lambda e: (_ for _ in ()).throw(RuntimeError("boom")))
        bus.subscribe("x", lambda e: seen.append(e.payload["v"]))
        bus.subscribe("*", lambda e: seen.append("wild"))
        errors = bus.publish("x", v=7)
        self.assertEqual(len(errors), 1)
        self.assertEqual(seen, [7, "wild"])

    def test_registry_duplicate_and_unknown(self):
        reg = PluginRegistry("demo")
        reg.register("a", 1)
        with self.assertRaises(RegistryError):
            reg.register("a", 2)
        self.assertEqual(reg.register("a", 2, replace=True), 2)
        with self.assertRaises(RegistryError):
            reg.get("missing")


if __name__ == "__main__":
    unittest.main()


class ProvenanceRegressionTests(unittest.TestCase):
    def test_chunk_offsets_slice_indexed_text_exactly(self):
        from rag_retrieval_audit import ChunkConfig, chunk_corpus, indexed_text
        docs = [Document("d1", "  First sentence here. Second one follows.  ",
                         title="My Title"),
                Document("d2", "Alpha beta.\n\nGamma delta.", title="")]
        for strategy in ("fixed", "sentence", "paragraph"):
            chunks = chunk_corpus(docs, ChunkConfig(strategy=strategy,
                                                    chunk_size=40, overlap=0))
            self.assertEqual(verify_chunk_offsets(chunks, docs), [], strategy)
            for c in chunks:
                doc = next(d for d in docs if d.doc_id == c.doc_id)
                self.assertEqual(indexed_text(doc)[c.start:c.end], c.text)
