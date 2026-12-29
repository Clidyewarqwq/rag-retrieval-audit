"""Tokenization shared by retrievers and failure slicing."""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

DEFAULT_STOPWORDS = frozenset(
    "a an the and or of to in is are was were for on with as by at from it this that be".split()
)


def tokenize(text: str, *, stopwords: frozenset[str] | None = None) -> list[str]:
    """Lowercase alphanumeric/unicode word tokens.

    CJK text without spaces becomes one token per contiguous run; this is a
    documented limitation of the dependency-free tokenizer.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if stopwords:
        tokens = [t for t in tokens if t not in stopwords]
    return tokens
