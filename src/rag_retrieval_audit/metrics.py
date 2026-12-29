"""Ranking metrics computed per query, then macro-averaged.

Relevance is graded (grade > 0 is relevant). Unjudged documents count as
non-relevant, matching TREC/BEIR convention. nDCG uses exponential gain
``2**grade - 1`` discounted by ``log2(rank + 1)``.
"""
from __future__ import annotations

import math
from statistics import mean
from typing import Any

from .models import AuditError, Qrels, Run


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise AuditError(f"k must be a positive integer, got {k!r}")


def dedupe(ranked: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for doc_id in ranked:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def _relevant(qrel: dict[str, float]) -> set[str]:
    return {d for d, g in qrel.items() if g > 0}


def recall_at_k(ranked: list[str], qrel: dict[str, float], k: int) -> float:
    _validate_k(k)
    rel = _relevant(qrel)
    if not rel:
        raise AuditError("recall is undefined for a query with no relevant documents")
    return len(set(dedupe(ranked)[:k]) & rel) / len(rel)


def precision_at_k(ranked: list[str], qrel: dict[str, float], k: int) -> float:
    _validate_k(k)
    rel = _relevant(qrel)
    return len(set(dedupe(ranked)[:k]) & rel) / k


def hit_at_k(ranked: list[str], qrel: dict[str, float], k: int) -> float:
    _validate_k(k)
    rel = _relevant(qrel)
    return 1.0 if set(dedupe(ranked)[:k]) & rel else 0.0


def reciprocal_rank(ranked: list[str], qrel: dict[str, float]) -> float:
    rel = _relevant(qrel)
    for rank, doc_id in enumerate(dedupe(ranked), 1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def average_precision(ranked: list[str], qrel: dict[str, float]) -> float:
    rel = _relevant(qrel)
    if not rel:
        raise AuditError("average precision is undefined with no relevant documents")
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(dedupe(ranked), 1):
        if doc_id in rel:
            hits += 1
            total += hits / rank
    return total / len(rel)


def dcg_at_k(ranked: list[str], qrel: dict[str, float], k: int) -> float:
    _validate_k(k)
    return sum((2.0 ** qrel.get(doc_id, 0.0) - 1.0) / math.log2(rank + 1)
               for rank, doc_id in enumerate(dedupe(ranked)[:k], 1))


def ndcg_at_k(ranked: list[str], qrel: dict[str, float], k: int) -> float:
    _validate_k(k)
    ideal = sorted(qrel.values(), reverse=True)
    idcg = sum((2.0 ** g - 1.0) / math.log2(rank + 1)
               for rank, g in enumerate(ideal[:k], 1) if g > 0)
    if idcg == 0:
        raise AuditError("nDCG is undefined for a query with no relevant documents")
    return dcg_at_k(ranked, qrel, k) / idcg


def per_query_metrics(ranked: list[str], qrel: dict[str, float],
                      ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    for k in ks:
        _validate_k(k)
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, qrel, k)
        out[f"precision@{k}"] = precision_at_k(ranked, qrel, k)
        out[f"hit_rate@{k}"] = hit_at_k(ranked, qrel, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, qrel, k)
    out["mrr"] = reciprocal_rank(ranked, qrel)
    out["map"] = average_precision(ranked, qrel)  # per-query AP; mean is MAP
    return out


def evaluate_run(run: Run, qrels: Qrels,
                 ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, Any]:
    """Evaluate a doc-level run against qrels.

    Queries without positive judgments are skipped and reported; if every
    query is skipped an AuditError is raised instead of returning NaNs.
    """
    if not ks:
        raise AuditError("at least one k value is required")
    for k in ks:
        _validate_k(k)
    per_query: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    for qid, qrel in sorted(qrels.items()):
        if not _relevant(qrel):
            skipped.append(qid)
            continue
        per_query[qid] = per_query_metrics(run.get(qid, []), qrel, ks)
    if not per_query:
        raise AuditError("no queries with positive relevance judgments to evaluate")
    names = list(next(iter(per_query.values())).keys())
    aggregate = {name: mean(pq[name] for pq in per_query.values()) for name in names}
    return {
        "aggregate": aggregate,
        "per_query": per_query,
        "num_queries": len(per_query),
        "skipped_queries": skipped,
        "ks": list(ks),
    }
