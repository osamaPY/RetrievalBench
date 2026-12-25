"""TF-IDF cosine similarity retrieval over a small pure-Python index."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from heapq import nsmallest

from ._validation import positive_int, validated_corpus
from .bm25 import tokenize


class TfidfIndex:
    """Rank documents by cosine similarity between TF-IDF vectors.

    Uses smoothed idf ``log((1 + N) / (1 + df)) + 1``, raw term frequency,
    and L2-normalized document and query vectors. Ties are broken by document id.
    """

    def __init__(self, corpus: Mapping[str, str]):
        counts = {
            doc_id: Counter(tokenize(text))
            for doc_id, text in validated_corpus(corpus)
        }
        document_frequency: Counter[str] = Counter()
        for terms in counts.values():
            document_frequency.update(terms.keys())
        n_docs = len(counts)
        self._idf = {
            term: math.log((1 + n_docs) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }
        self._vectors: dict[str, dict[str, float]] = {}
        for doc_id, terms in counts.items():
            weights = {term: count * self._idf[term] for term, count in terms.items()}
            norm = math.sqrt(math.fsum(weight * weight for weight in weights.values()))
            if norm:
                self._vectors[doc_id] = {
                    term: weight / norm for term, weight in weights.items()
                }
            else:
                self._vectors[doc_id] = {}

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(document_id, similarity)`` pairs, best first."""
        tokens = tokenize(query)
        k = positive_int(k, "k")
        if not tokens:
            return []
        weights: dict[str, float] = {}
        for term, count in Counter(tokens).items():
            idf = self._idf.get(term)
            if idf is not None:
                weights[term] = count * idf
        norm = math.sqrt(math.fsum(weight * weight for weight in weights.values()))
        if not norm:
            return []
        query_vector = {term: weight / norm for term, weight in weights.items()}
        scores: dict[str, float] = {}
        for doc_id, vector in self._vectors.items():
            similarity = math.fsum(
                weight * vector[term]
                for term, weight in query_vector.items()
                if term in vector
            )
            if similarity > 0.0:
                scores[doc_id] = similarity
        return nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
