"""rag-retrieval-audit: dependency-free RAG retrieval quality auditing."""

from .citations import audit_citations, split_claims, verify_chunk_offsets
from .chunking import ChunkConfig, chunk_corpus, chunk_document, indexed_text
from .core import Event, EventBus, PluginRegistry
from .fusion import (STRATEGIES as FUSION_STRATEGIES, FusedRetriever,
                     FusionConfig, fuse, fusion_registry, tune_fusion)
from .loaders import load_documents, load_qrels, load_queries
from .metrics import evaluate_run, per_query_metrics
from .models import AuditError, Chunk, Document, Hit, Query
from .pipeline import audit_documents, compare_reports, run_audit
from .retrievers import (BM25Retriever, HybridRetriever, RetrieverConfig,
                         TfidfRetriever, build_retriever, reciprocal_rank_fusion)
from .stats import bootstrap_ci, paired_compare

__version__ = "0.2.0"

__all__ = [
    "AuditError", "BM25Retriever", "Event", "EventBus", "FUSION_STRATEGIES",
    "FusedRetriever", "FusionConfig", "PluginRegistry", "audit_citations",
    "fuse", "fusion_registry", "indexed_text", "split_claims", "tune_fusion",
    "verify_chunk_offsets", "Chunk", "ChunkConfig", "Document", "Hit",
    "HybridRetriever", "Query", "RetrieverConfig", "TfidfRetriever",
    "audit_documents", "bootstrap_ci", "build_retriever", "chunk_corpus",
    "chunk_document", "compare_reports", "evaluate_run", "load_documents",
    "load_qrels", "load_queries", "paired_compare", "per_query_metrics",
    "reciprocal_rank_fusion", "run_audit", "__version__",
]
