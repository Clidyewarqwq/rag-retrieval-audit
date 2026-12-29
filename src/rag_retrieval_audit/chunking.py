"""Chunking strategies that preserve doc_id and character-offset provenance."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import AuditError, Chunk, Document

STRATEGIES = ("fixed", "sentence", "paragraph")
_SENTENCE_RE = re.compile(r"[^.!?。！？\n]+[.!?。！？]*\s*")


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str = "fixed"
    chunk_size: int = 500   # characters
    overlap: int = 50       # characters (fixed) / sentences are never split

    def validate(self) -> None:
        if self.strategy not in STRATEGIES:
            raise AuditError(
                f"unknown chunk strategy {self.strategy!r}; choose one of {', '.join(STRATEGIES)}")
        if self.chunk_size <= 0:
            raise AuditError(f"chunk_size must be > 0, got {self.chunk_size}")
        if self.overlap < 0:
            raise AuditError(f"overlap must be >= 0, got {self.overlap}")
        if self.overlap >= self.chunk_size:
            raise AuditError(
                f"overlap ({self.overlap}) must be smaller than chunk_size ({self.chunk_size})")


def _fixed_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    spans, start, n = [], 0, len(text)
    step = size - overlap
    while start < n:
        end = min(start + size, n)
        if text[start:end].strip():
            spans.append((start, end))
        if end == n:
            break
        start += step
    return spans


def _pack_spans(units: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    """Greedily pack consecutive unit spans into chunks of at most `size` chars."""
    spans: list[tuple[int, int]] = []
    cur_start = cur_end = None
    for start, end in units:
        if cur_start is None:
            cur_start, cur_end = start, end
        elif end - cur_start <= size:
            cur_end = end
        else:
            spans.append((cur_start, cur_end))  # type: ignore[arg-type]
            cur_start, cur_end = start, end
    if cur_start is not None:
        spans.append((cur_start, cur_end))  # type: ignore[arg-type]
    return spans


def _sentence_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    for match in _SENTENCE_RE.finditer(text):
        start, end = match.span()
        if not text[start:end].strip():
            continue
        if end - start > size:  # a single over-long sentence falls back to fixed windows
            units.extend((start + s, start + e)
                         for s, e in _fixed_spans(text[start:end], size, overlap))
        else:
            units.append((start, end))
    return _pack_spans(units, size)


def _paragraph_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    pos = 0
    for para in re.split(r"\n\s*\n", text):
        start = text.find(para, pos) if para else pos
        if start < 0:
            start = pos
        end = start + len(para)
        pos = end
        if not para.strip():
            continue
        if end - start > size:
            units.extend((start + s, start + e)
                         for s, e in _fixed_spans(text[start:end], size, overlap))
        else:
            units.append((start, end))
    return _pack_spans(units, size)


def indexed_text(doc: Document) -> str:
    """Text chunk offsets refer to: title + body when the title adds terms
    not already in the body, otherwise the body itself. Provenance checks
    must slice this text, not doc.text alone."""
    if doc.title and doc.title not in doc.text[:200]:
        return f"{doc.title}\n{doc.text}"
    return doc.text


def chunk_document(doc: Document, config: ChunkConfig | None = None) -> list[Chunk]:
    config = config or ChunkConfig()
    config.validate()
    text = doc.text
    if not text.strip():
        raise AuditError(f"document {doc.doc_id!r} has empty text")
    full = indexed_text(doc)
    if config.strategy == "fixed":
        spans = _fixed_spans(full, config.chunk_size, config.overlap)
    elif config.strategy == "sentence":
        spans = _sentence_spans(full, config.chunk_size, config.overlap)
    else:
        spans = _paragraph_spans(full, config.chunk_size, config.overlap)
    chunks = []
    for i, (start, end) in enumerate(spans):
        raw = full[start:end]
        piece = raw.strip()
        if not piece:
            continue
        # Adjust offsets for stripped whitespace so that
        # indexed_text(doc)[start:end] == chunk.text exactly.
        start += len(raw) - len(raw.lstrip())
        end = start + len(piece)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#{len(chunks)}", doc_id=doc.doc_id, text=piece,
            index=len(chunks), start=start, end=end, strategy=config.strategy))
    if not chunks:
        raise AuditError(f"document {doc.doc_id!r} produced no chunks")
    return chunks


def chunk_corpus(docs: list[Document], config: ChunkConfig | None = None) -> list[Chunk]:
    if not docs:
        raise AuditError("empty corpus: cannot chunk zero documents")
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, config))
    return chunks
