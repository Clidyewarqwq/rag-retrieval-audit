"""Command line interface: index / eval / compare / demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import demo_data
from .chunking import STRATEGIES, ChunkConfig, chunk_corpus
from .citations import audit_citations, verify_chunk_offsets
from .fusion import STRATEGIES as FUSION_STRATEGIES, tune_fusion
from .loaders import load_documents, load_qrels, load_queries
from .models import AuditError, Chunk
from .pipeline import audit_documents, compare_reports, run_audit
from .report import render_compare_markdown, render_markdown
from .retrievers import RETRIEVERS, RetrieverConfig

INDEX_FORMAT = "rag-retrieval-audit/index@1"


def _parse_ks(raw: str) -> tuple[int, ...]:
    try:
        ks = tuple(int(part) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise AuditError(f"--ks must be comma-separated integers, got {raw!r}") from exc
    if not ks or any(k <= 0 for k in ks):
        raise AuditError(f"--ks values must all be > 0, got {raw!r}")
    return tuple(sorted(set(ks)))


def _chunk_config(args: argparse.Namespace, suffix: str = "") -> ChunkConfig:
    cfg = ChunkConfig(
        strategy=getattr(args, f"chunk_strategy{suffix}"),
        chunk_size=getattr(args, f"chunk_size{suffix}"),
        overlap=getattr(args, f"overlap{suffix}"))
    cfg.validate()
    return cfg


def _write_outputs(payload: dict[str, Any], markdown: str,
                   out_json: str | None, out_md: str | None) -> None:
    if out_json:
        Path(out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_json}")
    if out_md:
        Path(out_md).write_text(markdown, encoding="utf-8")
        print(f"wrote {out_md}")


def _load_index(path: str) -> list[Chunk]:
    p = Path(path)
    if not p.exists():
        raise AuditError(f"index file does not exist: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditError(f"{p}: invalid JSON: {exc.msg}") from exc
    rows = data.get("chunks") if isinstance(data, dict) else None
    if not rows:
        raise AuditError(f"{p}: not a rag-retrieval-audit index (missing 'chunks')")
    return [Chunk.from_dict(row) for row in rows]


def _cmd_index(args: argparse.Namespace) -> int:
    docs = load_documents(args.corpus)
    cfg = _chunk_config(args)
    chunks = chunk_corpus(docs, cfg)
    payload = {"format": INDEX_FORMAT,
               "config": {"chunk_strategy": cfg.strategy, "chunk_size": cfg.chunk_size,
                          "overlap": cfg.overlap},
               "num_documents": len(docs), "num_chunks": len(chunks),
               "chunks": [c.to_dict() for c in chunks]}
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"indexed {len(docs)} documents -> {len(chunks)} chunks "
          f"({cfg.strategy}, size={cfg.chunk_size}, overlap={cfg.overlap})")
    print(f"wrote {args.out}")
    return 0


def _eval_report(args: argparse.Namespace, *, retriever_kind: str,
                 chunk_cfg: ChunkConfig | None) -> dict[str, Any]:
    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels)
    retriever = RetrieverConfig(kind=retriever_kind, top_k=args.top_k,
                                use_stopwords=args.stopwords)
    common = dict(retriever=retriever, ks=_parse_ks(args.ks),
                  bootstrap_resamples=args.bootstrap, seed=args.seed)
    if getattr(args, "index", None):
        if chunk_cfg is not None:
            raise AuditError("--index cannot be combined with chunking options")
        return run_audit(_load_index(args.index), queries, qrels, **common)
    if not getattr(args, "corpus", None):
        raise AuditError("provide either --corpus or --index")
    docs = load_documents(args.corpus)
    return audit_documents(docs, queries, qrels, chunking=chunk_cfg or ChunkConfig(),
                           **common)


def _cmd_eval(args: argparse.Namespace) -> int:
    report = _eval_report(args, retriever_kind=args.retriever,
                          chunk_cfg=None if args.index else _chunk_config(args))
    markdown = render_markdown(report)
    print(markdown)
    _write_outputs(report, markdown, args.out_json, args.out_md)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if args.index:
        raise AuditError("compare needs --corpus so each side can use its own chunking")
    report_a = _eval_report(args, retriever_kind=args.retriever_a,
                            chunk_cfg=_chunk_config(args, "_a"))
    report_b = _eval_report(args, retriever_kind=args.retriever_b,
                            chunk_cfg=_chunk_config(args, "_b"))
    comparison = compare_reports(report_a, report_b, seed=args.seed)
    payload = {"comparison": comparison, "report_a": report_a, "report_b": report_b}
    markdown = render_compare_markdown(comparison)
    print(markdown)
    _write_outputs(payload, markdown, args.out_json, args.out_md)
    return 0


def _cmd_tune(args):
    docs=load_documents(args.corpus); chunks=chunk_corpus(docs,_chunk_config(args))
    result=tune_fusion(chunks,load_queries(args.queries),load_qrels(args.qrels),
        strategies=tuple(args.strategies.split(",")),
        alphas=tuple(float(x) for x in args.alphas.split(",")),
        rrf_ks=tuple(int(x) for x in args.rrf_ks.split(",")),
        metric=args.metric)
    print(json.dumps(result,indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return 0

def _cmd_cite(args):
    docs=load_documents(args.corpus); chunks=chunk_corpus(docs,_chunk_config(args))
    answer=Path(args.answer).read_text(encoding="utf-8") if args.answer else args.answer_text
    retrieved=[x.strip() for x in args.retrieved.split(",") if x.strip()] or None
    bib=[x.strip() for x in args.bibliography.split(",") if x.strip()] or None
    result=audit_citations(answer,chunks,retrieved_ids=retrieved,bibliography=bib,
                           min_support=args.min_support)
    result["offset_problems"]=verify_chunk_offsets(chunks,docs)
    print(json.dumps(result,indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return 0 if result["verdict"]=="pass" and not result["offset_problems"] else 1

def _cmd_demo(args: argparse.Namespace) -> int:
    report = audit_documents(
        demo_data.DOCUMENTS, demo_data.QUERIES, demo_data.QRELS,
        chunking=ChunkConfig(strategy="sentence", chunk_size=220, overlap=0),
        retriever=RetrieverConfig(kind=args.retriever, top_k=5),
        ks=(1, 3, 5), bootstrap_resamples=args.bootstrap, seed=args.seed)
    markdown = render_markdown(report)
    print("Demo: synthetic corpus (12 documents, 10 queries, 1 deliberately "
          "unanswerable) — sentence chunking + "
          f"{args.retriever} retrieval\n")
    print(markdown)
    _write_outputs(report, markdown, args.out_json, args.out_md)
    return 0


def _add_chunk_args(parser: argparse.ArgumentParser, suffix: str = "",
                    label: str = "") -> None:
    parser.add_argument(f"--chunk-strategy{suffix.replace('_', '-')}",
                        dest=f"chunk_strategy{suffix}", choices=STRATEGIES,
                        default="fixed", help=f"chunking strategy{label}")
    parser.add_argument(f"--chunk-size{suffix.replace('_', '-')}",
                        dest=f"chunk_size{suffix}", type=int, default=500)
    parser.add_argument(f"--overlap{suffix.replace('_', '-')}",
                        dest=f"overlap{suffix}", type=int, default=50)


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", help="corpus .jsonl/.json/.txt/.md or directory")
    parser.add_argument("--index", help="index JSON produced by the index command")
    parser.add_argument("--queries", required=True, help="queries .jsonl")
    parser.add_argument("--qrels", required=True, help="qrels .jsonl or TSV")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--ks", default="1,3,5,10", help="metric cutoffs, e.g. 1,3,5,10")
    parser.add_argument("--bootstrap", type=int, default=1000,
                        help="bootstrap resamples for confidence intervals")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stopwords", action="store_true",
                        help="drop a small English stopword list")
    parser.add_argument("--out-json")
    parser.add_argument("--out-md")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-retrieval-audit",
        description="Audit RAG retrieval quality: chunking, BM25/TF-IDF/hybrid "
                    "retrieval, ranking metrics, bootstrap CIs, failure slices.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="chunk a corpus into an index JSON file")
    p_index.add_argument("--corpus", required=True)
    p_index.add_argument("--out", required=True)
    _add_chunk_args(p_index)
    p_index.set_defaults(func=_cmd_index)

    p_eval = sub.add_parser("eval", help="evaluate one configuration")
    _add_eval_args(p_eval)
    p_eval.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    _add_chunk_args(p_eval)
    p_eval.set_defaults(func=_cmd_eval)

    p_cmp = sub.add_parser("compare", help="paired comparison of two configurations")
    _add_eval_args(p_cmp)
    p_cmp.add_argument("--retriever-a", choices=RETRIEVERS, default="bm25")
    p_cmp.add_argument("--retriever-b", choices=RETRIEVERS, default="hybrid")
    _add_chunk_args(p_cmp, "_a", " for configuration A")
    _add_chunk_args(p_cmp, "_b", " for configuration B")
    p_cmp.set_defaults(func=_cmd_compare)

    p_demo = sub.add_parser("demo", help="run the bundled synthetic demo")
    p_demo.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    p_demo.add_argument("--bootstrap", type=int, default=1000)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--out-json")
    p_demo.add_argument("--out-md")
    p_demo.set_defaults(func=_cmd_demo)

    p_tune=sub.add_parser("tune",help="grid-search hybrid fusion (strategy/alpha/rrf_k) with holdout validation")
    p_tune.add_argument("--corpus",required=True); p_tune.add_argument("--queries",required=True)
    p_tune.add_argument("--qrels",required=True); p_tune.add_argument("--metric",default="ndcg@5")
    p_tune.add_argument("--strategies",default=",".join(FUSION_STRATEGIES))
    p_tune.add_argument("--alphas",default="0,0.25,0.5,0.75,1")
    p_tune.add_argument("--rrf-ks",default="10,30,60,120"); p_tune.add_argument("--out-json")
    _add_chunk_args(p_tune); p_tune.set_defaults(func=_cmd_tune)

    p_cite=sub.add_parser("cite-audit",help="audit answer citations against corpus chunks (exit 1 on review verdict)")
    p_cite.add_argument("--corpus",required=True)
    grp=p_cite.add_mutually_exclusive_group(required=True)
    grp.add_argument("--answer",help="file containing the generated answer")
    grp.add_argument("--answer-text")
    p_cite.add_argument("--retrieved",default="",help="comma-separated retrieved doc/chunk ids")
    p_cite.add_argument("--bibliography",default="",help="comma-separated ids for numeric [1] markers")
    p_cite.add_argument("--min-support",type=float,default=0.25); p_cite.add_argument("--out-json")
    _add_chunk_args(p_cite); p_cite.set_defaults(func=_cmd_cite)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "top_k", 1) <= 0:
            raise AuditError(f"--top-k must be > 0, got {args.top_k}")
        if getattr(args, "bootstrap", 1) <= 0:
            raise AuditError(f"--bootstrap must be > 0, got {args.bootstrap}")
        return args.func(args)
    except AuditError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
