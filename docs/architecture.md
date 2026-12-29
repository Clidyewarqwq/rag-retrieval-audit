# Architecture

Layout follows a Go-monorepo style: small packages with one job, a `core`
package everything may depend on, and no upward imports.

```text
src/rag_retrieval_audit/
  core/          events.py (EventBus) + plugins.py (PluginRegistry)
  models.py      Document / Chunk / Query / Hit
  loaders.py     corpus / queries / qrels IO
  chunking.py    fixed / sentence / paragraph, offsets kept for provenance
  retrievers.py  BM25, TF-IDF, RRF hybrid
  fusion.py      fusion strategies + holdout grid-search tuning
  citations.py   citation provenance audit for generated answers
  metrics.py     Recall/Precision/MRR/MAP/nDCG
  stats.py       bootstrap CIs, paired comparison
  failures.py    failure slicing
  pipeline.py    chunk -> retrieve -> evaluate -> analyze
  report.py cli.py
docs/            this file + plugins.md
examples/ tests/
```

Dependency rule: leaf modules import `core` and `models`; `pipeline`/`cli`
compose them. Cross-cutting hooks (logging, metrics export) subscribe to
the `EventBus` instead of being threaded through call sites. Extension
points register by name in a `PluginRegistry` (see plugins.md) and can be
loaded from packaging entry points.
