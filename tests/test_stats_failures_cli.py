import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_retrieval_audit.cli import main
from rag_retrieval_audit.failures import failure_analysis
from rag_retrieval_audit.models import AuditError, Query
from rag_retrieval_audit.pipeline import audit_documents, compare_reports
from rag_retrieval_audit.stats import bootstrap_ci, paired_compare
from rag_retrieval_audit import demo_data


class StatsTests(unittest.TestCase):
    def test_bootstrap_deterministic_with_seed(self):
        values = [0.1, 0.4, 0.9, 0.2, 0.7]
        first = bootstrap_ci(values, n_resamples=500, seed=7)
        second = bootstrap_ci(values, n_resamples=500, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first["ci_low"], first["mean"])
        self.assertLessEqual(first["mean"], first["ci_high"])

    def test_bootstrap_constant_values(self):
        result = bootstrap_ci([0.5] * 10, n_resamples=100, seed=1)
        self.assertEqual((result["ci_low"], result["ci_high"]), (0.5, 0.5))

    def test_bootstrap_validation(self):
        for kwargs in ({"n_resamples": 0}, {"confidence": 1.0}):
            with self.assertRaises(AuditError):
                bootstrap_ci([1.0], **kwargs)
        with self.assertRaises(AuditError):
            bootstrap_ci([])

    def test_paired_compare_wins_losses_ties(self):
        result = paired_compare({"q1": 0.5, "q2": 0.5, "q3": 0.5},
                                {"q1": 0.8, "q2": 0.2, "q3": 0.5}, seed=3)
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (1, 1, 1))
        self.assertAlmostEqual(result["mean_diff"], 0.0)
        with self.assertRaises(AuditError):
            paired_compare({"q1": 1.0}, {"q2": 1.0})


class FailureAndPipelineTests(unittest.TestCase):
    def test_failure_slices_and_zero_recall(self):
        per_query = {"q1": {"recall@5": 0.0, "mrr": 0.0},
                     "q2": {"recall@5": 1.0, "mrr": 1.0}}
        queries = [Query("q1", "short query"), Query("q2", "a much longer query with many words inside it here")]
        qrels = {"q1": {"a": 1.0}, "q2": {"a": 1.0, "b": 1.0}}
        result = failure_analysis(per_query, queries, qrels)
        self.assertEqual(result["zero_recall_queries"], ["q1"])
        self.assertIn("short(<=3 tokens)", result["by_query_length"])
        self.assertEqual(result["by_relevant_count"]["2-3 relevant"]["num_queries"], 1.0)

    def test_demo_pipeline_end_to_end(self):
        report = audit_documents(demo_data.DOCUMENTS, demo_data.QUERIES,
                                 demo_data.QRELS, ks=(1, 3, 5),
                                 bootstrap_resamples=200)
        self.assertEqual(report["num_queries"], 10)
        self.assertGreater(report["aggregate"]["recall@5"], 0.5)
        self.assertEqual(report["failures"]["zero_recall_queries"], ["q10"])
        self.assertIn("recall@5", report["bootstrap"])

    def test_compare_reports(self):
        kwargs = dict(ks=(5,), bootstrap_resamples=100)
        a = audit_documents(demo_data.DOCUMENTS, demo_data.QUERIES, demo_data.QRELS, **kwargs)
        b = audit_documents(demo_data.DOCUMENTS, demo_data.QUERIES, demo_data.QRELS, **kwargs)
        comparison = compare_reports(a, b)
        stats = comparison["metrics"]["recall@5"]
        self.assertEqual(stats["ties"], 10)
        self.assertAlmostEqual(stats["mean_diff"], 0.0)


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_demo_command(self):
        code, out, _ = self.run_cli(["demo", "--bootstrap", "100"])
        self.assertEqual(code, 0)
        self.assertIn("recall@5", out)
        self.assertIn("q10", out)

    def test_index_then_eval_roundtrip(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            index = str(Path(tmp) / "index.json")
            code, _, _ = self.run_cli([
                "index", "--corpus", str(root / "examples/corpus.jsonl"),
                "--out", index, "--chunk-strategy", "sentence",
                "--chunk-size", "220", "--overlap", "0"])
            self.assertEqual(code, 0)
            out_json = str(Path(tmp) / "report.json")
            code, out, _ = self.run_cli([
                "eval", "--index", index,
                "--queries", str(root / "examples/queries.jsonl"),
                "--qrels", str(root / "examples/qrels.jsonl"),
                "--bootstrap", "100", "--out-json", out_json])
            self.assertEqual(code, 0)
            payload = json.loads(Path(out_json).read_text())
            self.assertIn("aggregate", payload)
            self.assertIn("Aggregate metrics", out)

    def test_compare_command(self):
        root = Path(__file__).resolve().parents[1]
        code, out, _ = self.run_cli([
            "compare", "--corpus", str(root / "examples/corpus.jsonl"),
            "--queries", str(root / "examples/queries.jsonl"),
            "--qrels", str(root / "examples/qrels.jsonl"),
            "--bootstrap", "100", "--chunk-size-a", "220", "--overlap-a", "0",
            "--chunk-strategy-a", "sentence",
            "--chunk-size-b", "220", "--overlap-b", "0",
            "--chunk-strategy-b", "sentence"])
        self.assertEqual(code, 0)
        self.assertIn("W/L/T", out)

    def test_cli_error_paths_return_2(self):
        cases = [
            ["eval", "--corpus", "/nonexistent.jsonl", "--queries", "q", "--qrels", "r"],
            ["demo", "--bootstrap", "0"],
            ["eval", "--queries", "q", "--qrels", "r", "--top-k", "0"],
            ["eval", "--queries", "q", "--qrels", "r", "--ks", "0,5"],
            ["index", "--corpus", "/nonexistent", "--out", "/tmp/x.json",
             "--chunk-size", "10", "--overlap", "10"],
        ]
        for argv in cases:
            code, _, err = self.run_cli(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
