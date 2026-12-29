"""End-to-end audit pipeline: chunk -> retrieve -> evaluate -> analyze."""
from __future__ import annotations

from typing import Any

from .chunking import ChunkConfig, chunk_corpus
from .failures import failure_analysis
from .metrics import evaluate_run
from .models import AuditError, Chunk, Document, Qrels, Query
from .retrievers import RetrieverConfig, build_retriever, hits_to_doc_run
from .stats import bootstrap_report, paired_compare


def run_audit(chunks: list[Chunk], queries: list[Query], qrels: Qrels, *,
              retriever: RetrieverConfig | None = None,
              ks: tuple[int, ...] = (1, 3, 5, 10),
              bootstrap_resamples: int = 1000, seed: int = 42) -> dict[str, Any]:
    retriever = retriever or RetrieverConfig()
    retriever.validate()
    if not queries:
        raise AuditError("empty query set")
    engine = build_retriever(chunks, retriever)
    # Retrieve enough chunks that doc-level dedup can still fill max(ks).
    pool = max(retriever.top_k, max(ks) * 5, 50)
    run: dict[str, list[str]] = {}
    chunk_hits: dict[str, list[dict[str, Any]]] = {}
    for query in queries:
        hits = engine.search(query.text, pool)
        run[query.query_id] = hits_to_doc_run(hits)
        chunk_hits[query.query_id] = [h.to_dict() for h in hits[:retriever.top_k]]
    evaluation = evaluate_run(run, qrels, ks)
    return {
        "config": {"retriever": retriever.kind, "top_k": retriever.top_k,
                   "rrf_k": retriever.rrf_k, "ks": list(ks), "seed": seed},
        "num_chunks": len(chunks),
        "num_documents": len({c.doc_id for c in chunks}),
        "aggregate": evaluation["aggregate"],
        "bootstrap": bootstrap_report(evaluation["per_query"],
                                      n_resamples=bootstrap_resamples, seed=seed),
        "per_query": evaluation["per_query"],
        "num_queries": evaluation["num_queries"],
        "skipped_queries": evaluation["skipped_queries"],
        "failures": failure_analysis(evaluation["per_query"], queries, qrels),
        "run": run,
        "chunk_hits": chunk_hits,
    }


def audit_documents(docs: list[Document], queries: list[Query], qrels: Qrels, *,
                    chunking: ChunkConfig | None = None, **kwargs: Any) -> dict[str, Any]:
    chunking = chunking or ChunkConfig()
    chunks = chunk_corpus(docs, chunking)
    report = run_audit(chunks, queries, qrels, **kwargs)
    report["config"].update({"chunk_strategy": chunking.strategy,
                             "chunk_size": chunking.chunk_size,
                             "overlap": chunking.overlap})
    return report


def compare_reports(report_a: dict[str, Any], report_b: dict[str, Any], *,
                    seed: int = 42) -> dict[str, Any]:
    """Paired per-metric comparison of two audit reports (B vs A)."""
    metrics = sorted(set(report_a["aggregate"]) & set(report_b["aggregate"]))
    if not metrics:
        raise AuditError("reports share no metrics to compare")
    return {
        "config_a": report_a["config"], "config_b": report_b["config"],
        "metrics": {
            name: paired_compare(
                {q: pq[name] for q, pq in report_a["per_query"].items()},
                {q: pq[name] for q, pq in report_b["per_query"].items()},
                seed=seed)
            for name in metrics
        },
    }
