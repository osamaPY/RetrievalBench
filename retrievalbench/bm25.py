"""Okapi BM25 scoring over a small pure-Python inverted index."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from heapq import nsmallest
from numbers import Real

from ._validation import positive_int

_TOKEN_RE = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; punctuation and underscores separate tokens."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _TOKEN_RE.findall(text.lower())


def _check_parameter(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


class BM25Index:
    """Rank documents with Okapi BM25 (Lucene-style non-negative IDF).

    Scores sum ``qtf * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))``
    over query terms. Ties are broken by document id.
    """

    def __init__(self, corpus: Mapping[str, str], *, k1: float = 1.5, b: float = 0.75):
        if not isinstance(corpus, Mapping):
            raise TypeError("corpus must be a mapping from document id to text")
        if not corpus:
            raise ValueError("corpus must contain at least one document")
        k1 = _check_parameter(k1, "k1")
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if k1 > 100:
            raise ValueError("k1 must be at most 100")
        b = _check_parameter(b, "b")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b

        self._postings: dict[str, list[tuple[str, int]]] = {}
        lengths: dict[str, int] = {}
        total_tokens = 0
        for doc_id, text in corpus.items():
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError("document ids must be non-empty strings")
            if not isinstance(text, str):
                raise TypeError(f"text for document {doc_id!r} must be a string")
            tokens = tokenize(text)
            counts = Counter(tokens)
            length = len(tokens)
            lengths[doc_id] = length
            total_tokens += length
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((doc_id, tf))
        n_docs = len(lengths)
        avgdl = total_tokens / n_docs
        if total_tokens:
            self._norms = {
                doc_id: k1 * (1.0 - b + b * dl / avgdl)
                for doc_id, dl in lengths.items()
            }
        else:
            self._norms = {doc_id: 0.0 for doc_id in lengths}
        self._idf = {
            term: math.log(1.0 + (n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(document_id, score)`` pairs, best first."""
        tokens = tokenize(query)
        k = positive_int(k, "k")
        if not tokens:
            return []
        scores: dict[str, float] = {}
        for term, qtf in Counter(tokens).items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_id, tf in postings:
                denom = tf + self._norms[doc_id]
                scores[doc_id] = scores.get(doc_id, 0.0) + (
                    qtf * idf * tf * (self.k1 + 1.0) / denom
                )
        return nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
