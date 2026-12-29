import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_retrieval_audit.chunking import ChunkConfig, chunk_corpus, chunk_document
from rag_retrieval_audit.loaders import load_documents, load_qrels, load_queries
from rag_retrieval_audit.models import AuditError, Document


class ChunkingTests(unittest.TestCase):
    def test_fixed_window_overlap_and_provenance(self):
        doc = Document("d1", "abcdefghij" * 10)
        chunks = chunk_document(doc, ChunkConfig("fixed", 30, 10))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.doc_id == "d1" for c in chunks))
        self.assertEqual([c.chunk_id for c in chunks],
                         [f"d1#{i}" for i in range(len(chunks))])
        # consecutive windows step by size - overlap
        self.assertEqual(chunks[1].start - chunks[0].start, 20)
        self.assertLessEqual(max(len(c.text) for c in chunks), 30)

    def test_sentence_chunking_keeps_sentences_whole(self):
        doc = Document("d1", "First sentence here. Second one follows! Third?")
        chunks = chunk_document(doc, ChunkConfig("sentence", 25, 0))
        self.assertTrue(all(len(c.text) <= 25 for c in chunks))
        joined = " ".join(c.text for c in chunks)
        for fragment in ("First sentence here.", "Second one follows!", "Third?"):
            self.assertIn(fragment, joined)

    def test_paragraph_chunking(self):
        doc = Document("d1", "Para one is here.\n\nPara two follows.\n\nPara three ends.")
        chunks = chunk_document(doc, ChunkConfig("paragraph", 20, 0))
        self.assertEqual(len(chunks), 3)
        self.assertIn("Para two", chunks[1].text)

    def test_long_sentence_falls_back_to_fixed(self):
        doc = Document("d1", "word " * 100)
        chunks = chunk_document(doc, ChunkConfig("sentence", 50, 10))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text) <= 50 for c in chunks))

    def test_invalid_configs_raise(self):
        doc = Document("d1", "some text")
        for cfg in (ChunkConfig("nope"), ChunkConfig("fixed", 0),
                    ChunkConfig("fixed", 10, 10), ChunkConfig("fixed", 10, -1)):
            with self.assertRaises(AuditError):
                chunk_document(doc, cfg)

    def test_empty_document_and_corpus_raise(self):
        with self.assertRaises(AuditError):
            chunk_document(Document("d1", "   "))
        with self.assertRaises(AuditError):
            chunk_corpus([])

    def test_title_is_indexed(self):
        chunks = chunk_document(Document("d1", "body text", title="UniqueTitle"),
                                ChunkConfig("fixed", 500, 0))
        self.assertIn("UniqueTitle", chunks[0].text)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_jsonl_corpus_with_aliases(self):
        path = self.write("c.jsonl", json.dumps({"id": "a", "text": "hello"}) + "\n"
                          + json.dumps({"doc_id": "b", "content": "world", "src": "x"}) + "\n")
        docs = load_documents(path)
        self.assertEqual([d.doc_id for d in docs], ["a", "b"])
        self.assertEqual(docs[1].metadata, {"src": "x"})

    def test_load_txt_directory(self):
        (self.dir / "alpha.txt").write_text("alpha body")
        (self.dir / "beta.md").write_text("beta body")
        docs = load_documents(self.dir)
        self.assertEqual([d.doc_id for d in docs], ["alpha", "beta"])

    def test_missing_field_and_duplicate_and_empty_raise(self):
        with self.assertRaises(AuditError):
            load_documents(self.write("bad.jsonl", '{"doc_id": "a"}\n'))
        with self.assertRaises(AuditError):
            load_documents(self.write("dup.jsonl",
                                      '{"doc_id":"a","text":"x"}\n{"doc_id":"a","text":"y"}\n'))
        with self.assertRaises(AuditError):
            load_documents(self.write("empty.jsonl", "\n"))
        with self.assertRaises(AuditError):
            load_documents(self.dir / "missing.jsonl")

    def test_load_queries_and_qrels_jsonl_and_tsv(self):
        queries = load_queries(self.write(
            "q.jsonl", '{"query_id":"q1","text":"hello world"}\n'))
        self.assertEqual(queries[0].query_id, "q1")
        qrels = load_qrels(self.write(
            "r.jsonl", '{"query_id":"q1","doc_id":"a","relevance":2}\n'))
        self.assertEqual(qrels, {"q1": {"a": 2.0}})
        trec = load_qrels(self.write("r.tsv", "q1\t0\ta\t2\nq1\t0\tb\t0\n"))
        self.assertEqual(trec["q1"], {"a": 2.0, "b": 0.0})

    def test_qrels_without_positive_judgments_raise(self):
        with self.assertRaises(AuditError):
            load_qrels(self.write("r.tsv", "q1 a 0\n"))


if __name__ == "__main__":
    unittest.main()
