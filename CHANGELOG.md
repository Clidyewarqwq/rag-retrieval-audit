# Changelog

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
