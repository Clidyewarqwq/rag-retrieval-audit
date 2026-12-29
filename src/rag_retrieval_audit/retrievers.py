"""BM25, TF-IDF cosine, and RRF hybrid retrievers over chunks."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .models import AuditError, Chunk, Hit
from .tokenize import DEFAULT_STOPWORDS, tokenize

RETRIEVERS = ("bm25", "tfidf", "hybrid")


def _validate_top_k(top_k: int) -> None:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise AuditError(f"top_k must be a positive integer, got {top_k!r}")


class _Base:
    name = "base"

    def __init__(self, chunks: list[Chunk], *, use_stopwords: bool = False) -> None:
        if not chunks:
            raise AuditError("cannot build a retriever over zero chunks (empty corpus?)")
        self.chunks = list(chunks)
        self._stop = DEFAULT_STOPWORDS if use_stopwords else None
        self._tokens = [tokenize(c.text, stopwords=self._stop) for c in self.chunks]
        self._tf = [Counter(t) for t in self._tokens]
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._df = df
        self._postings: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self._tf):
            for term in tf:
                self._postings[term].append(i)

    def _query_tokens(self, query: str) -> list[str]:
        if not query or not query.strip():
            raise AuditError("query text must not be empty")
        return tokenize(query, stopwords=self._stop)

    def _rank(self, scores: dict[int, float], top_k: int) -> list[Hit]:
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], self.chunks[kv[0]].chunk_id))
        return [Hit(chunk_id=self.chunks[i].chunk_id, doc_id=self.chunks[i].doc_id,
                    score=score, rank=rank)
                for rank, (i, score) in enumerate(ordered[:top_k], 1) if score > 0]

    def search(self, query: str, top_k: int = 10) -> list[Hit]:  # pragma: no cover
        raise NotImplementedError


class BM25Retriever(_Base):
    """Okapi BM25 with the non-negative (Lucene-style) IDF variant."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75,
                 use_stopwords: bool = False) -> None:
        super().__init__(chunks, use_stopwords=use_stopwords)
        if k1 <= 0:
            raise AuditError(f"bm25 k1 must be > 0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise AuditError(f"bm25 b must be in [0, 1], got {b}")
        self.k1, self.b = k1, b
        self._avg_len = sum(len(t) for t in self._tokens) / len(self._tokens) or 1.0
        n = len(self.chunks)
        self._idf = {t: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                     for t, df in self._df.items()}

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        _validate_top_k(top_k)
        scores: dict[int, float] = defaultdict(float)
        for term in self._query_tokens(query):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i in self._postings[term]:
                tf = self._tf[i][term]
                length_norm = 1.0 - self.b + self.b * len(self._tokens[i]) / self._avg_len
                scores[i] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * length_norm)
        return self._rank(dict(scores), top_k)


class TfidfRetriever(_Base):
    """Sublinear TF-IDF vectors with cosine similarity."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk], *, use_stopwords: bool = False) -> None:
        super().__init__(chunks, use_stopwords=use_stopwords)
        n = len(self.chunks)
        self._idf = {t: math.log((1.0 + n) / (1.0 + df)) + 1.0
                     for t, df in self._df.items()}
        self._vectors = [self._vectorize(tf) for tf in self._tf]
        self._norms = [math.sqrt(sum(w * w for w in v.values())) or 1.0
                       for v in self._vectors]

    def _vectorize(self, tf: Counter[str]) -> dict[str, float]:
        return {t: (1.0 + math.log(c)) * self._idf.get(t, 0.0)
                for t, c in tf.items() if t in self._idf}

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        _validate_top_k(top_k)
        qvec = self._vectorize(Counter(self._query_tokens(query)))
        qnorm = math.sqrt(sum(w * w for w in qvec.values()))
        if qnorm == 0:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term, qw in qvec.items():
            for i in self._postings.get(term, []):
                scores[i] += qw * self._vectors[i][term]
        scores = {i: s / (qnorm * self._norms[i]) for i, s in scores.items()}
        return self._rank(scores, top_k)


def reciprocal_rank_fusion(rankings: list[list[Hit]], *, rrf_k: int = 60,
                           weights: list[float] | None = None) -> list[Hit]:
    """Fuse ranked hit lists: score = sum(w / (rrf_k + rank))."""
    if rrf_k <= 0:
        raise AuditError(f"rrf_k must be > 0, got {rrf_k}")
    if weights is not None and len(weights) != len(rankings):
        raise AuditError("weights must have one entry per ranking")
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = defaultdict(float)
    doc_of: dict[str, str] = {}
    for weight, ranking in zip(weights, rankings):
        for hit in ranking:
            fused[hit.chunk_id] += weight / (rrf_k + hit.rank)
            doc_of[hit.chunk_id] = hit.doc_id
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [Hit(chunk_id=cid, doc_id=doc_of[cid], score=score, rank=rank)
            for rank, (cid, score) in enumerate(ordered, 1)]


class HybridRetriever(_Base):
    """BM25 + TF-IDF fused with reciprocal rank fusion."""

    name = "hybrid"

    def __init__(self, chunks: list[Chunk], *, rrf_k: int = 60,
                 bm25_weight: float = 1.0, tfidf_weight: float = 1.0,
                 candidate_multiplier: int = 5, use_stopwords: bool = False) -> None:
        if rrf_k <= 0:
            raise AuditError(f"rrf_k must be > 0, got {rrf_k}")
        if bm25_weight < 0 or tfidf_weight < 0 or (bm25_weight == 0 and tfidf_weight == 0):
            raise AuditError("hybrid weights must be >= 0 and not both zero")
        # Skip _Base tokenization cost duplication is fine; keep chunk list only.
        self.chunks = list(chunks)
        if not self.chunks:
            raise AuditError("cannot build a retriever over zero chunks (empty corpus?)")
        self.rrf_k = rrf_k
        self.weights = [bm25_weight, tfidf_weight]
        self.candidate_multiplier = max(1, candidate_multiplier)
        self._bm25 = BM25Retriever(chunks, use_stopwords=use_stopwords)
        self._tfidf = TfidfRetriever(chunks, use_stopwords=use_stopwords)

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        _validate_top_k(top_k)
        if not query or not query.strip():
            raise AuditError("query text must not be empty")
        pool = min(len(self.chunks), top_k * self.candidate_multiplier)
        rankings = [self._bm25.search(query, pool), self._tfidf.search(query, pool)]
        return reciprocal_rank_fusion(rankings, rrf_k=self.rrf_k,
                                      weights=self.weights)[:top_k]


@dataclass(frozen=True)
class RetrieverConfig:
    kind: str = "hybrid"
    top_k: int = 10
    rrf_k: int = 60
    use_stopwords: bool = False

    def validate(self) -> None:
        if self.kind not in RETRIEVERS:
            raise AuditError(f"unknown retriever {self.kind!r}; choose one of {', '.join(RETRIEVERS)}")
        _validate_top_k(self.top_k)


def build_retriever(chunks: list[Chunk], config: RetrieverConfig | None = None):
    config = config or RetrieverConfig()
    config.validate()
    if config.kind == "bm25":
        return BM25Retriever(chunks, use_stopwords=config.use_stopwords)
    if config.kind == "tfidf":
        return TfidfRetriever(chunks, use_stopwords=config.use_stopwords)
    return HybridRetriever(chunks, rrf_k=config.rrf_k, use_stopwords=config.use_stopwords)


def hits_to_doc_run(hits: list[Hit]) -> list[str]:
    """Deduplicate chunk hits to a doc-level ranking (first occurrence wins)."""
    seen: set[str] = set()
    docs: list[str] = []
    for hit in hits:
        if hit.doc_id not in seen:
            seen.add(hit.doc_id)
            docs.append(hit.doc_id)
    return docs
