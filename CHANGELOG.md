# Changelog

## 0.2.0 - 2026-12-29

- Hybrid fusion: `rrf`/`combsum`/`combmnz`/`borda` strategies with alpha
  weighting, `FusedRetriever`, and `tune_fusion` grid search with a
  train/validation holdout split (CLI: `tune`).
- Citation provenance audit: invented/unretrieved citations, uncited
  claims, lexical support scoring, chunk-offset verification
  (CLI: `cite-audit`, exit 1 on review verdict).
- Fixed chunk offsets: they now slice `indexed_text(doc)` exactly
  (title-prepend and whitespace-strip shifts accounted for).
- `core/` package with `EventBus` and `PluginRegistry`; `docs/`
  architecture and plugin guides.

## 0.1.0 - 2026-12-29

- Initial release.
- Document loading from JSONL/JSON/TXT/Markdown files or directories.
- Fixed-window, sentence-aware, and paragraph chunking with doc/chunk provenance.
- BM25, TF-IDF cosine, and RRF hybrid retrievers.
- Recall@k, Precision@k, HitRate@k, MRR, MAP, and nDCG@k with per-query results.
- Bootstrap confidence intervals (seeded, reproducible) and paired
  configuration comparison with win/loss/tie counts.
- Failure analysis: zero-recall queries and slices by query length and
  relevant-document count.
- CLI subcommands: `index`, `eval`, `compare`, `demo`; JSON and Markdown reports.
