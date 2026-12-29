"""Core data models and errors."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class AuditError(ValueError):
    """Raised for invalid input or configuration (user-facing)."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int
    start: int
    end: int
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        try:
            return cls(
                chunk_id=str(data["chunk_id"]), doc_id=str(data["doc_id"]),
                text=str(data["text"]), index=int(data["index"]),
                start=int(data["start"]), end=int(data["end"]),
                strategy=str(data.get("strategy", "unknown")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AuditError(f"invalid chunk record: {data!r}") from exc


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# query_id -> {doc_id: relevance grade}; grades > 0 mean relevant.
Qrels = dict[str, dict[str, float]]
# query_id -> ranked doc_ids (deduplicated)
Run = dict[str, list[str]]
