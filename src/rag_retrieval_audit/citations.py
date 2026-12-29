"""Citation provenance audit for generated answers.

Checks, per answer:
- every citation marker resolves to a real chunk/document (no invented ids)
- cited sources were actually in the retrieved set (no citing unseen text)
- claim sentences carry citations (coverage), and uncited claims are listed
- cited chunk text lexically supports its sentence (token-overlap score);
  low support flags a citation that does not back the claim it decorates
- chunk offsets really slice the claimed text out of the source document

Supported markers: ``[doc_id]``, ``[doc_id#chunk_id]``, ``[chunk_id]`` and
numeric ``[1]`` resolved through a ``bibliography`` list of ids. Support is
a lexical heuristic, not entailment — treat flags as review prompts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .chunking import indexed_text
from .models import AuditError, Chunk, Document
from .tokenize import DEFAULT_STOPWORDS, tokenize

_MARKER = re.compile(r"\[([^\[\]\s][^\[\]]*?)\]")
_SENTENCE = re.compile(r"[^.!?。！？\n]+[.!?。！？]?")


@dataclass
class Citation:
    marker: str
    sentence: str
    resolved_id: str | None
    doc_id: str | None
    chunk_id: str | None
    in_retrieved: bool | None
    support: float | None
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"marker": self.marker, "sentence": self.sentence,
                "resolved_id": self.resolved_id, "doc_id": self.doc_id,
                "chunk_id": self.chunk_id, "in_retrieved": self.in_retrieved,
                "support": None if self.support is None else round(self.support, 4),
                "problems": list(self.problems)}


def split_claims(answer: str) -> list[str]:
    """Sentences that make a claim (contain a letter/digit, length > 2)."""
    out = []
    for raw in _SENTENCE.findall(answer or ""):
        s = raw.strip()
        if len(s) > 2 and any(c.isalnum() for c in s):
            out.append(s)
    return out


def _support(sentence: str, source_text: str) -> float:
    claim = set(tokenize(_MARKER.sub(" ", sentence), stopwords=DEFAULT_STOPWORDS))
    if not claim:
        return 1.0
    source = set(tokenize(source_text, stopwords=DEFAULT_STOPWORDS))
    return len(claim & source) / len(claim)


def verify_chunk_offsets(chunks: Sequence[Chunk],
                         documents: Sequence[Document]) -> list[dict[str, Any]]:
    """Provenance chain check: chunk text == indexed_text(doc)[start:end]
    (indexed text includes the title when chunking prepended it)."""
    docs = {d.doc_id: d for d in documents}
    problems = []
    for c in chunks:
        doc = docs.get(c.doc_id)
        if doc is None:
            problems.append({"chunk_id": c.chunk_id, "problem": "unknown_document"})
        elif indexed_text(doc)[c.start:c.end] != c.text:
            problems.append({"chunk_id": c.chunk_id, "doc_id": c.doc_id,
                             "problem": "offset_mismatch",
                             "start": c.start, "end": c.end})
    return problems


def audit_citations(answer: str, chunks: Sequence[Chunk], *,
                    retrieved_ids: Sequence[str] | None = None,
                    bibliography: Sequence[str] | None = None,
                    min_support: float = 0.25) -> dict[str, Any]:
    if not answer or not answer.strip():
        raise AuditError("answer must not be empty")
    if not 0.0 <= min_support <= 1.0:
        raise AuditError("min_support must be in [0, 1]")
    by_chunk = {c.chunk_id: c for c in chunks}
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    retrieved = set(retrieved_ids) if retrieved_ids is not None else None

    citations: list[Citation] = []
    cited_sentences = 0
    claims = split_claims(answer)
    for sentence in claims:
        markers = _MARKER.findall(sentence)
        if markers:
            cited_sentences += 1
        for marker in markers:
            ref = marker.strip()
            if ref.isdigit() and bibliography:
                idx = int(ref) - 1
                ref = bibliography[idx] if 0 <= idx < len(bibliography) else ref
            doc_id = chunk_id = None
            source_text = ""
            if "#" in ref:
                doc_id, chunk_id = ref.split("#", 1)
            elif ref in by_chunk:
                chunk_id, doc_id = ref, by_chunk[ref].doc_id
            elif ref in by_doc:
                doc_id = ref
            problems: list[str] = []
            if chunk_id is not None:
                chunk = by_chunk.get(chunk_id)
                if chunk is None:
                    problems.append("unknown_chunk")
                else:
                    doc_id = chunk.doc_id
                    source_text = chunk.text
                    if "#" in marker and marker.split("#", 1)[0] != chunk.doc_id:
                        problems.append("doc_chunk_mismatch")
            elif doc_id is not None:
                source_text = "\n".join(c.text for c in by_doc[doc_id])
            else:
                problems.append("unknown_source")
            in_retrieved = None
            if retrieved is not None and not problems:
                in_retrieved = (chunk_id in retrieved or doc_id in retrieved)
                if not in_retrieved:
                    problems.append("not_in_retrieved_set")
            support = _support(sentence, source_text) if source_text else None
            if support is not None and support < min_support:
                problems.append("low_lexical_support")
            citations.append(Citation(
                marker=marker, sentence=sentence,
                resolved_id=chunk_id or doc_id, doc_id=doc_id,
                chunk_id=chunk_id, in_retrieved=in_retrieved,
                support=support, problems=problems))

    uncited = [s for s in claims if not _MARKER.search(s)]
    valid = [c for c in citations if not c.problems]
    supports = [c.support for c in citations if c.support is not None]
    return {
        "num_claims": len(claims),
        "num_citations": len(citations),
        "citation_coverage": round(cited_sentences / len(claims), 4) if claims else 0.0,
        "citation_precision": round(len(valid) / len(citations), 4) if citations else 0.0,
        "mean_support": round(sum(supports) / len(supports), 4) if supports else None,
        "uncited_claims": uncited,
        "citations": [c.to_dict() for c in citations],
        "problems": [{"marker": c.marker, "problems": c.problems}
                     for c in citations if c.problems],
        "verdict": ("pass" if citations and not uncited
                    and all(not c.problems for c in citations) else "review"),
        "note": "support is lexical token overlap, not entailment; "
                "flags are review prompts, not proof of hallucination",
    }
