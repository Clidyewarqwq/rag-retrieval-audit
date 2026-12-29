"""Markdown rendering of audit and comparison reports."""
from __future__ import annotations

from typing import Any


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "# Retrieval Audit Report", "",
        f"- Retriever: `{cfg['retriever']}` (top_k={cfg['top_k']})",
    ]
    if "chunk_strategy" in cfg:
        lines.append(f"- Chunking: `{cfg['chunk_strategy']}` "
                     f"(size={cfg['chunk_size']}, overlap={cfg['overlap']})")
    lines += [
        f"- Documents: {report['num_documents']}  |  Chunks: {report['num_chunks']}"
        f"  |  Queries evaluated: {report['num_queries']}",
        "", "## Aggregate metrics (macro-averaged, bootstrap 95% CI)", "",
        "| Metric | Mean | CI low | CI high |", "|---|---:|---:|---:|",
    ]
    for name, value in report["aggregate"].items():
        ci = report.get("bootstrap", {}).get(name, {})
        lines.append(f"| {name} | {_fmt(value)} | {_fmt(ci.get('ci_low', value))} "
                     f"| {_fmt(ci.get('ci_high', value))} |")
    failures = report.get("failures", {})
    lines += ["", "## Failure analysis", "",
              f"- Zero-recall queries ({failures.get('recall_metric', 'recall')}): "
              f"{failures.get('zero_recall_count', 0)}"
              + (f" — {', '.join(failures['zero_recall_queries'])}"
                 if failures.get("zero_recall_queries") else "")]
    for title, key in (("By query length", "by_query_length"),
                       ("By relevant-document count", "by_relevant_count")):
        slices = failures.get(key, {})
        if slices:
            lines += ["", f"### {title}", "", "| Slice | Queries | Mean recall |",
                      "|---|---:|---:|"]
            for name, stats in slices.items():
                mean_recall = next((v for k2, v in stats.items()
                                    if k2.startswith("mean_")), 0.0)
                lines.append(f"| {name} | {int(stats['num_queries'])} | {_fmt(mean_recall)} |")
    lines.append("")
    return "\n".join(lines)


def render_compare_markdown(comparison: dict[str, Any]) -> str:
    lines = ["# Configuration Comparison (B vs A, paired by query)", "",
             f"- A: `{comparison['config_a']}`", f"- B: `{comparison['config_b']}`", "",
             "| Metric | Mean A | Mean B | Mean diff | Diff 95% CI | W/L/T |",
             "|---|---:|---:|---:|---|---:|"]
    for name, stats in comparison["metrics"].items():
        lines.append(
            f"| {name} | {_fmt(stats['mean_a'])} | {_fmt(stats['mean_b'])} "
            f"| {stats['mean_diff']:+.4f} "
            f"| [{stats['diff_ci_low']:+.4f}, {stats['diff_ci_high']:+.4f}] "
            f"| {stats['wins']}/{stats['losses']}/{stats['ties']} |")
    lines.append("")
    return "\n".join(lines)
