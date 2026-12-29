# rag-retrieval-audit

A dependency-free Python tool for auditing the **retrieval stage** of a RAG
pipeline before you blame the LLM. It chunks your corpus, runs lexical
retrievers, scores them against relevance judgments (qrels), and tells you
which queries fail and whether a configuration change actually helped —
with bootstrap confidence intervals instead of vibes.

Pure standard library, Python >= 3.10. No API keys, no embeddings service,
no network.

## Why

Retrieval failures and generation failures need different fixes. Frameworks
such as RAGAS score the whole pipeline (often with an LLM judge), BEIR
benchmarks retrievers on public datasets, and ranx evaluates ranking runs.
This tool fills the small, local gap: *your* corpus, *your* chunking choices,
*your* qrels, reproducible numbers in one command.

## Features

- **Loading**: corpus as JSONL / JSON / `.txt` / `.md` file or a directory of
  text files; queries as JSONL; qrels as JSONL or TSV (including TREC style).
- **Chunking**: fixed window with overlap, sentence-aware packing, and
  paragraph packing — every chunk keeps `doc_id`, chunk index, and character
  offsets for provenance.
- **Retrievers**: BM25 (Okapi, non-negative IDF), sublinear TF-IDF cosine,
  and a hybrid that fuses both with reciprocal rank fusion (RRF).
- **Metrics**: Recall@k, Precision@k, HitRate@k, MRR, MAP, nDCG@k
  (graded relevance, exponential gain), macro-averaged with per-query detail.
- **Statistics**: seeded percentile-bootstrap 95% CIs for every metric, and
  paired A/B comparison (win/loss/tie per query, mean difference with CI).
- **Failure analysis**: zero-recall query list, worst queries, and metric
  slices by query length and by number of relevant documents.
- **Reports**: JSON (full per-query data, runs, chunk hits) and Markdown.

## Install

```bash
git clone <this-repo>
cd rag-retrieval-audit
pip install .          # or just use PYTHONPATH=src, there are no dependencies
```

## Quick start

Run the bundled synthetic demo (12 documents, 10 queries, one deliberately
unanswerable):

```bash
PYTHONPATH=src python -m rag_retrieval_audit demo
```

Real output (abridged):

```text
Demo: synthetic corpus (12 documents, 10 queries, 1 deliberately unanswerable) — sentence chunking + hybrid retrieval

# Retrieval Audit Report

- Retriever: `hybrid` (top_k=5)
- Chunking: `sentence` (size=220, overlap=0)
- Documents: 12  |  Chunks: 12  |  Queries evaluated: 10

## Aggregate metrics (macro-averaged, bootstrap 95% CI)

| Metric | Mean | CI low | CI high |
|---|---:|---:|---:|
| recall@1 | 0.4333 | 0.3333 | 0.5000 |
| recall@3 | 0.5833 | 0.3833 | 0.7833 |
| recall@5 | 0.6333 | 0.4167 | 0.8333 |
| precision@5 | 0.2600 | 0.1800 | 0.3400 |
| hit_rate@5 | 0.9000 | 0.7000 | 1.0000 |
| ndcg@5 | 0.7976 | 0.5976 | 0.9279 |
| mrr | 0.9000 | 0.7000 | 1.0000 |
| map | 0.6183 | 0.4100 | 0.8100 |

## Failure analysis

- Zero-recall queries (recall@5): 1 — q10
```

Evaluate your own data (see `examples/` for the file formats):

```bash
PYTHONPATH=src python -m rag_retrieval_audit eval \
  --corpus examples/corpus.jsonl \
  --queries examples/queries.jsonl \
  --qrels examples/qrels.jsonl \
  --retriever hybrid --chunk-strategy sentence --chunk-size 220 --overlap 0 \
  --out-json report.json --out-md report.md
```

Compare two configurations on the same queries (paired by query):

```bash
PYTHONPATH=src python -m rag_retrieval_audit compare \
  --corpus examples/corpus.jsonl \
  --queries examples/queries.jsonl \
  --qrels examples/qrels.jsonl \
  --retriever-a bm25 --retriever-b hybrid \
  --chunk-strategy-a fixed --chunk-size-a 500 --overlap-a 50 \
  --chunk-strategy-b sentence --chunk-size-b 220 --overlap-b 0
```

Or chunk once and reuse the index:

```bash
PYTHONPATH=src python -m rag_retrieval_audit index \
  --corpus examples/corpus.jsonl --out index.json \
  --chunk-strategy sentence --chunk-size 220 --overlap 0
PYTHONPATH=src python -m rag_retrieval_audit eval \
  --index index.json --queries examples/queries.jsonl --qrels examples/qrels.jsonl
```

### Input formats

```jsonl
{"doc_id": "photosynthesis", "title": "Photosynthesis", "text": "..."}
{"query_id": "q1", "text": "how do plants convert sunlight into glucose"}
{"query_id": "q1", "doc_id": "photosynthesis", "relevance": 2}
```

Relevance grades are graded: `0` = judged non-relevant, higher = more
relevant. Unjudged documents count as non-relevant (TREC/BEIR convention).

### Library use

```python
from rag_retrieval_audit import audit_documents, ChunkConfig, RetrieverConfig
from rag_retrieval_audit import load_documents, load_queries, load_qrels

report = audit_documents(
    load_documents("examples/corpus.jsonl"),
    load_queries("examples/queries.jsonl"),
    load_qrels("examples/qrels.jsonl"),
    chunking=ChunkConfig(strategy="sentence", chunk_size=220, overlap=0),
    retriever=RetrieverConfig(kind="hybrid", top_k=5),
    ks=(1, 3, 5),
)
print(report["aggregate"], report["failures"]["zero_recall_queries"])
```

## Hybrid fusion tuning

`fuse()` combines any ranked lists with `rrf`, `combsum`, `combmnz` or
`borda` strategies and an `alpha` weight for the first ranking.
`tune_fusion()` grid-searches strategy/alpha/rrf_k on a train split of
your queries and scores the winner on a disjoint validation split, so the
reported gain is not just the grid overfitting the tuning set. With too
few queries for a holdout it says so (`holdout: false`) instead of
pretending.

```bash
PYTHONPATH=src python -m rag_retrieval_audit tune \
  --corpus examples/corpus.jsonl --queries examples/queries.jsonl \
  --qrels examples/qrels.jsonl --chunk-strategy sentence \
  --chunk-size 220 --overlap 0 --metric ndcg@5
# best (train-selected): strategy/alpha/rrf_k + validation score,
# validation baselines for bm25_only / tfidf_only / rrf_default, all trials
```

## Citation provenance audit

Check a generated answer against the chunks it claims to cite: invented
ids, citations to sources that were never retrieved, uncited claim
sentences, and citations whose chunk text does not lexically support the
sentence are all flagged. Chunk offsets are verified against the indexed
document text (`indexed_text(doc)[start:end] == chunk.text`).

```bash
PYTHONPATH=src python -m rag_retrieval_audit cite-audit \
  --corpus examples/corpus.jsonl \
  --answer-text "Photosynthesis converts sunlight into glucose [photosynthesis]." \
  --chunk-strategy sentence --chunk-size 220 --overlap 0
# verdict: pass, citation_coverage 1.0, offset_problems []
# exit code 1 when the verdict is "review" (CI-friendly)
```

Markers: `[doc_id]`, `[doc_id#chunk_id]`, `[chunk_id]`, or numeric `[1]`
with `--bibliography id1,id2`. Support is lexical token overlap, not
entailment — flags are review prompts, not proof of hallucination.

## Architecture

```text
src/rag_retrieval_audit/
  core/          EventBus + PluginRegistry (see docs/)
  fusion.py      fusion strategies + holdout tuning
  citations.py   citation provenance audit
  models.py      Document / Chunk / Query / Hit, AuditError
  loaders.py     JSONL/JSON/TXT/dir corpus, queries, qrels (JSONL/TSV/TREC)
  chunking.py    fixed / sentence / paragraph strategies with offsets
  tokenize.py    unicode word tokenizer, optional English stopwords
  retrievers.py  BM25, TF-IDF cosine, RRF hybrid
  metrics.py     Recall/Precision/HitRate@k, MRR, MAP, nDCG@k
  stats.py       seeded bootstrap CIs, paired comparison
  failures.py    zero-recall list, length/relevant-count slices
  pipeline.py    chunk -> retrieve -> evaluate -> analyze
  report.py      Markdown rendering
  cli.py         index / eval / compare / demo subcommands
  demo_data.py   synthetic corpus used by `demo` (mirrored in examples/)
```

Chunk hits are deduplicated to a document-level ranking (first occurrence
wins) before scoring, so qrels stay at document granularity while chunking
choices still affect the result.

## Metric definitions

All metrics are computed per query and macro-averaged. For a ranked list
truncated at `k` and the set of relevant documents (grade > 0):

- **Recall@k** = relevant found in top-k / total relevant.
- **Precision@k** = relevant found in top-k / k.
- **HitRate@k** = 1 if any relevant document is in the top-k, else 0.
- **MRR** = mean of 1/rank of the first relevant document.
- **MAP** = mean average precision; AP averages precision at each relevant
  rank, divided by the total number of relevant documents.
- **nDCG@k** = DCG@k / IDCG@k with gain `2^grade - 1` and discount
  `log2(rank + 1)`.

Bootstrap CIs resample queries with replacement (default 1000 resamples,
seed 42) and report the percentile interval of the mean, so identical
inputs always produce identical intervals.

## Limitations

- Lexical retrieval only — no dense embeddings or cross-encoder reranking.
  It audits chunking and lexical baselines; pair it with your production
  retriever's runs for semantic search.
- The tokenizer splits on unicode word boundaries; unsegmented CJK text
  becomes long tokens and retrieves poorly.
- In-memory index; intended for corpora up to roughly 10^5 chunks.
- Metrics are only as good as your qrels. Unjudged-but-relevant documents
  depress scores, especially Precision@k.
- Small query sets give wide bootstrap intervals — that is the point:
  do not over-read a 0.02 gain on 20 queries.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # 48 tests
```

## License

MIT — see [LICENSE](LICENSE).

## Support

If this tool saved you a debugging session, tips are welcome:

- TRC20 (USDT): `TTdkQmdTAsDrD5cFfNEP3iV3W8T7P7sphG`
