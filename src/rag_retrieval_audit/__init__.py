"""rag-retrieval-audit: dependency-free RAG retrieval quality auditing."""

from .chunking import ChunkConfig, chunk_corpus, chunk_document
from .loaders import load_documents, load_qrels, load_queries
from .metrics import evaluate_run, per_query_metrics
from .models import AuditError, Chunk, Document, Hit, Query
from .pipeline import audit_documents, compare_reports, run_audit
from .retrievers import (BM25Retriever, HybridRetriever, RetrieverConfig,
                         TfidfRetriever, build_retriever, reciprocal_rank_fusion)
from .stats import bootstrap_ci, paired_compare

__version__ = "0.1.0"

__all__ = [
    "AuditError", "BM25Retriever", "Chunk", "ChunkConfig", "Document", "Hit",
    "HybridRetriever", "Query", "RetrieverConfig", "TfidfRetriever",
    "audit_documents", "bootstrap_ci", "build_retriever", "chunk_corpus",
    "chunk_document", "compare_reports", "evaluate_run", "load_documents",
    "load_qrels", "load_queries", "paired_compare", "per_query_metrics",
    "reciprocal_rank_fusion", "run_audit", "__version__",
]
