"""Failure analysis: zero-recall queries and metric slices."""
from __future__ import annotations

from statistics import mean
from typing import Any

from .models import Qrels, Query
from .tokenize import tokenize


def _slice(per_query: dict[str, dict[str, float]], groups: dict[str, list[str]],
           metric: str) -> dict[str, dict[str, float]]:
    out = {}
    for name, qids in groups.items():
        present = [q for q in qids if q in per_query and metric in per_query[q]]
        if present:
            out[name] = {"num_queries": float(len(present)),
                         f"mean_{metric}": mean(per_query[q][metric] for q in present)}
    return out


def failure_analysis(per_query: dict[str, dict[str, float]], queries: list[Query],
                     qrels: Qrels, *, recall_metric: str | None = None) -> dict[str, Any]:
    """List zero-recall queries and slice a recall metric by query shape."""
    if recall_metric is None:
        candidates = [m for m in next(iter(per_query.values()), {}) if m.startswith("recall@")]
        recall_metric = max(candidates, key=lambda m: int(m.split("@")[1])) if candidates else "mrr"
    zero_recall = sorted(qid for qid, pq in per_query.items()
                         if pq.get(recall_metric, 0.0) == 0.0)
    by_length: dict[str, list[str]] = {"short(<=3 tokens)": [], "medium(4-8)": [], "long(>8)": []}
    for query in queries:
        n = len(tokenize(query.text))
        bucket = "short(<=3 tokens)" if n <= 3 else "medium(4-8)" if n <= 8 else "long(>8)"
        by_length[bucket].append(query.query_id)
    by_relevant: dict[str, list[str]] = {"1 relevant": [], "2-3 relevant": [], "4+ relevant": []}
    for qid, qrel in qrels.items():
        n = sum(1 for g in qrel.values() if g > 0)
        if n == 0:
            continue
        bucket = "1 relevant" if n == 1 else "2-3 relevant" if n <= 3 else "4+ relevant"
        by_relevant[bucket].append(qid)
    worst = sorted(per_query.items(), key=lambda kv: (kv[1].get(recall_metric, 0.0),
                                                      kv[1].get("mrr", 0.0), kv[0]))[:10]
    return {
        "recall_metric": recall_metric,
        "zero_recall_queries": zero_recall,
        "zero_recall_count": len(zero_recall),
        "worst_queries": [{"query_id": qid, recall_metric: pq.get(recall_metric, 0.0),
                           "mrr": pq.get("mrr", 0.0)} for qid, pq in worst],
        "by_query_length": _slice(per_query, by_length, recall_metric),
        "by_relevant_count": _slice(per_query, by_relevant, recall_metric),
    }
