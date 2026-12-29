"""Load documents, queries, and qrels from JSONL/JSON/TXT/TSV inputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .models import AuditError, Document, Qrels, Query


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise AuditError(f"{path}:{lineno}: expected a JSON object")
        rows.append(row)
    return rows


def _require(row: dict[str, Any], names: tuple[str, ...], where: str) -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    raise AuditError(f"{where}: missing required field (one of {', '.join(names)})")


def _documents_from_rows(rows: Iterable[dict[str, Any]], source: str) -> list[Document]:
    docs: list[Document] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, 1):
        where = f"{source} record {i}"
        doc_id = str(_require(row, ("doc_id", "id", "_id"), where))
        text = str(_require(row, ("text", "content", "body"), where))
        if doc_id in seen:
            raise AuditError(f"{where}: duplicate doc_id {doc_id!r}")
        seen.add(doc_id)
        known = {"doc_id", "id", "_id", "text", "content", "body", "title"}
        docs.append(Document(
            doc_id=doc_id, text=text, title=str(row.get("title", "")),
            metadata={k: v for k, v in row.items() if k not in known},
        ))
    if not docs:
        raise AuditError(f"empty corpus: no documents found in {source}")
    return docs


def load_documents(path: str | Path) -> list[Document]:
    """Load a corpus from a .jsonl/.json/.txt file or a directory of .txt/.md."""
    p = Path(path)
    if not p.exists():
        raise AuditError(f"corpus path does not exist: {p}")
    if p.is_dir():
        files = sorted([*p.glob("*.txt"), *p.glob("*.md")])
        if not files:
            raise AuditError(f"empty corpus: no .txt/.md files in directory {p}")
        docs = []
        for f in files:
            text = f.read_text(encoding="utf-8").strip()
            if not text:
                raise AuditError(f"empty document file: {f}")
            docs.append(Document(doc_id=f.stem, text=text, title=f.stem))
        ids = [d.doc_id for d in docs]
        if len(set(ids)) != len(ids):
            raise AuditError("duplicate doc_id derived from file names in corpus directory")
        return docs
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        return _documents_from_rows(_read_jsonl(p), str(p))
    if suffix == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise AuditError(f"{p}: invalid JSON: {exc.msg}") from exc
        if isinstance(data, dict):
            rows = [{"doc_id": k, **(v if isinstance(v, dict) else {"text": v})}
                    for k, v in data.items()]
        elif isinstance(data, list):
            rows = data
        else:
            raise AuditError(f"{p}: expected a JSON list or object of documents")
        return _documents_from_rows(rows, str(p))
    if suffix in (".txt", ".md"):
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            raise AuditError(f"empty corpus: {p} has no text")
        return [Document(doc_id=p.stem, text=text, title=p.stem)]
    raise AuditError(f"unsupported corpus format {suffix!r}; use .jsonl, .json, .txt, .md, or a directory")


def load_queries(path: str | Path) -> list[Query]:
    p = Path(path)
    if not p.exists():
        raise AuditError(f"queries path does not exist: {p}")
    rows = _read_jsonl(p) if p.suffix.lower() == ".jsonl" else None
    if rows is None:
        raise AuditError("queries must be a .jsonl file with query_id/id and text/query fields")
    queries: list[Query] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, 1):
        where = f"{p} record {i}"
        qid = str(_require(row, ("query_id", "id", "qid"), where))
        text = str(_require(row, ("text", "query", "question"), where))
        if qid in seen:
            raise AuditError(f"{where}: duplicate query_id {qid!r}")
        seen.add(qid)
        queries.append(Query(query_id=qid, text=text))
    if not queries:
        raise AuditError(f"empty query set: no queries found in {p}")
    return queries


def load_qrels(path: str | Path) -> Qrels:
    """Load qrels from JSONL or TSV.

    JSONL rows: {"query_id": ..., "doc_id": ..., "relevance": 2}
    TSV rows:   query_id <TAB> doc_id <TAB> grade
                query_id <TAB> 0 <TAB> doc_id <TAB> grade   (TREC style)
    """
    p = Path(path)
    if not p.exists():
        raise AuditError(f"qrels path does not exist: {p}")
    qrels: Qrels = {}

    def add(qid: str, doc_id: str, grade: float, where: str) -> None:
        if grade < 0:
            raise AuditError(f"{where}: relevance grade must be >= 0, got {grade}")
        qrels.setdefault(qid, {})[doc_id] = grade

    if p.suffix.lower() == ".jsonl":
        for i, row in enumerate(_read_jsonl(p), 1):
            where = f"{p} record {i}"
            qid = str(_require(row, ("query_id", "qid"), where))
            doc_id = str(_require(row, ("doc_id", "id"), where))
            raw = _require(row, ("relevance", "grade", "label", "score"), where)
            try:
                grade = float(raw)
            except (TypeError, ValueError) as exc:
                raise AuditError(f"{where}: relevance is not a number: {raw!r}") from exc
            add(qid, doc_id, grade, where)
    else:
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.replace("\t", " ").split()
            where = f"{p}:{lineno}"
            try:
                if len(parts) == 3:
                    qid, doc_id, grade = parts[0], parts[1], float(parts[2])
                elif len(parts) == 4:  # TREC: qid iter docid grade
                    qid, doc_id, grade = parts[0], parts[2], float(parts[3])
                else:
                    raise AuditError(f"{where}: expected 3 or 4 columns, got {len(parts)}")
            except ValueError as exc:
                raise AuditError(f"{where}: relevance grade is not a number") from exc
            add(qid, doc_id, grade, where)
    if not qrels or not any(g > 0 for docs in qrels.values() for g in docs.values()):
        raise AuditError(f"empty qrels: no positive relevance judgments in {p}")
    return qrels
