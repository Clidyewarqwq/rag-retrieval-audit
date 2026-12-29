"""Hybrid-retrieval fusion strategies and hyper-parameter tuning.

Strategies
----------
rrf        reciprocal rank fusion, score = sum(w / (k + rank))
combsum    min-max normalised scores, weighted sum
combmnz    combsum multiplied by the number of rankings containing the hit
borda      weighted Borda count over each ranking's length

``tune_fusion`` grid-searches (strategy, alpha, rrf_k) on a train split of
the queries and reports the winner on a disjoint validation split, so the
reported gain is not just the grid overfitting the tuning queries. With too
few queries for a split it tunes and evaluates on the same set and says so
(``holdout: false``) instead of pretending otherwise.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from .core.plugins import PluginRegistry
from .metrics import evaluate_run
from .models import AuditError, Chunk, Hit, Qrels, Query
from .retrievers import BM25Retriever, TfidfRetriever, hits_to_doc_run

STRATEGIES = ("rrf", "combsum", "combmnz", "borda")


@dataclass(frozen=True)
class FusionConfig:
    strategy: str = "rrf"
    alpha: float = 0.5        # weight of the first ranking; 1-alpha for rest split evenly
    rrf_k: int = 60

    def validate(self) -> None:
        if self.strategy not in STRATEGIES:
            raise AuditError(f"unknown fusion strategy {self.strategy!r}; "
                             f"choose one of {', '.join(STRATEGIES)}")
        if not 0.0 <= self.alpha <= 1.0:
            raise AuditError(f"alpha must be in [0, 1], got {self.alpha}")
        if self.rrf_k <= 0:
            raise AuditError(f"rrf_k must be > 0, got {self.rrf_k}")

    def weights(self, n: int) -> list[float]:
        if n <= 0:
            raise AuditError("need at least one ranking to fuse")
        if n == 1:
            return [1.0]
        rest = (1.0 - self.alpha) / (n - 1)
        return [self.alpha] + [rest] * (n - 1)

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "alpha": self.alpha, "rrf_k": self.rrf_k}


def _minmax(hits: list[Hit]) -> dict[str, float]:
    if not hits:
        return {}
    lo = min(h.score for h in hits)
    hi = max(h.score for h in hits)
    if hi == lo:
        return {h.chunk_id: 1.0 for h in hits}
    return {h.chunk_id: (h.score - lo) / (hi - lo) for h in hits}


def fuse(rankings: Sequence[list[Hit]], config: FusionConfig | None = None) -> list[Hit]:
    """Fuse ranked hit lists into one ranking (ties broken by chunk_id)."""
    config = config or FusionConfig()
    config.validate()
    rankings = [list(r) for r in rankings]
    if not rankings:
        raise AuditError("need at least one ranking to fuse")
    weights = config.weights(len(rankings))
    scores: dict[str, float] = defaultdict(float)
    presence: dict[str, int] = defaultdict(int)
    doc_of: dict[str, str] = {}
    for weight, ranking in zip(weights, rankings):
        norm = _minmax(ranking) if config.strategy in ("combsum", "combmnz") else {}
        for hit in ranking:
            doc_of[hit.chunk_id] = hit.doc_id
            presence[hit.chunk_id] += 1
            if config.strategy == "rrf":
                scores[hit.chunk_id] += weight / (config.rrf_k + hit.rank)
            elif config.strategy in ("combsum", "combmnz"):
                scores[hit.chunk_id] += weight * norm[hit.chunk_id]
            else:  # borda
                scores[hit.chunk_id] += weight * (len(ranking) - hit.rank + 1)
    if config.strategy == "combmnz":
        for cid in scores:
            scores[cid] *= presence[cid]
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [Hit(chunk_id=cid, doc_id=doc_of[cid], score=score, rank=rank)
            for rank, (cid, score) in enumerate(ordered, 1)]


class FusedRetriever:
    """BM25 + TF-IDF (or any two retrievers) fused with a FusionConfig."""

    name = "fused"

    def __init__(self, chunks: list[Chunk], config: FusionConfig | None = None,
                 *, candidate_multiplier: int = 5, use_stopwords: bool = False,
                 retrievers: Sequence[Any] | None = None) -> None:
        self.config = config or FusionConfig()
        self.config.validate()
        self.chunks = list(chunks)
        if not self.chunks:
            raise AuditError("cannot build a retriever over zero chunks")
        self.candidate_multiplier = max(1, candidate_multiplier)
        self._retrievers = list(retrievers) if retrievers else [
            BM25Retriever(chunks, use_stopwords=use_stopwords),
            TfidfRetriever(chunks, use_stopwords=use_stopwords),
        ]

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        if top_k <= 0:
            raise AuditError(f"top_k must be positive, got {top_k}")
        pool = min(len(self.chunks), top_k * self.candidate_multiplier)
        return fuse([r.search(query, pool) for r in self._retrievers],
                    self.config)[:top_k]


# Plugin surface: third parties can register extra fusion strategies by name.
fusion_registry: PluginRegistry[Any] = PluginRegistry("fusion")
for _name in STRATEGIES:
    fusion_registry.register(_name, _name)


def _split(queries: list[Query], holdout_ratio: float) -> tuple[list[Query], list[Query]]:
    ordered = sorted(queries, key=lambda q: q.query_id)
    if len(ordered) < 6 or holdout_ratio <= 0:
        return ordered, ordered
    n_val = max(1, round(len(ordered) * holdout_ratio))
    # Deterministic stride split keeps both halves spread over query ids.
    val = ordered[:: max(2, len(ordered) // n_val)][:n_val]
    val_ids = {q.query_id for q in val}
    train = [q for q in ordered if q.query_id not in val_ids]
    return train, val


def tune_fusion(chunks: list[Chunk], queries: list[Query], qrels: Qrels, *,
                strategies: Sequence[str] = STRATEGIES,
                alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
                rrf_ks: Sequence[int] = (10, 30, 60, 120),
                metric: str = "ndcg@5", ks: tuple[int, ...] = (1, 3, 5, 10),
                holdout_ratio: float = 0.34, pool: int = 50) -> dict[str, Any]:
    """Grid-search fusion hyper-parameters; report train + validation scores.

    Candidate rankings are computed once per query and reused across the
    whole grid, so tuning cost is fusion+metrics only.
    """
    if not queries:
        raise AuditError("empty query set")
    bm25 = BM25Retriever(chunks)
    tfidf = TfidfRetriever(chunks)
    pool = min(len(chunks), pool)
    cached = {q.query_id: [bm25.search(q.text, pool), tfidf.search(q.text, pool)]
              for q in queries}
    train, val = _split(list(queries), holdout_ratio)
    holdout = train is not val and {q.query_id for q in train} != {q.query_id for q in val}

    def score(cfg: FusionConfig, subset: list[Query]) -> float:
        run = {q.query_id: hits_to_doc_run(fuse(cached[q.query_id], cfg))
               for q in subset}
        sub_qrels = {q.query_id: qrels[q.query_id] for q in subset
                     if q.query_id in qrels}
        agg = evaluate_run(run, sub_qrels, ks)["aggregate"]
        if metric not in agg:
            raise AuditError(f"unknown metric {metric!r}; have {sorted(agg)}")
        return agg[metric]

    trials: list[dict[str, Any]] = []
    grid = [FusionConfig(s, a, k) for s, a, k in
            itertools.product(strategies, alphas, rrf_ks)
            if s == "rrf" or k == rrf_ks[0]]  # rrf_k only matters for rrf
    for cfg in grid:
        trials.append({**cfg.to_dict(), "train": round(score(cfg, train), 6)})
    trials.sort(key=lambda t: (-t["train"], t["strategy"], t["alpha"], t["rrf_k"]))
    best = trials[0]
    best_cfg = FusionConfig(best["strategy"], best["alpha"], best["rrf_k"])
    baselines = {name: round(score(FusionConfig(alpha=a), val), 6)
                 for name, a in (("bm25_only", 1.0), ("tfidf_only", 0.0),
                                 ("rrf_default", 0.5))}
    return {
        "metric": metric,
        "holdout": holdout,
        "num_queries": len(queries),
        "num_train": len(train),
        "num_validation": len(val),
        "best": {**best, "validation": round(score(best_cfg, val), 6)},
        "validation_baselines": baselines,
        "trials": trials,
        "note": ("winner selected on train, scored on disjoint validation"
                 if holdout else
                 "too few queries for a holdout split: train == validation, "
                 "treat the gain as an upper bound (overfitting risk)"),
    }
