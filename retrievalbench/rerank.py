"""Dirichlet-smoothed query likelihood reranking over candidate lists."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from itertools import islice
from numbers import Real

from ._validation import positive_int, validated_corpus, validated_result_ids
from .bm25 import tokenize
from .hybrid import DEFAULT_DEPTH

DEFAULT_MU = 2000.0

Search = Callable[[str, int], Iterable[tuple[str, float]]]


def _positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def query_likelihood_rerank(
    search: Search,
    corpus: Mapping[str, str],
    *,
    depth: int = DEFAULT_DEPTH,
    mu: float = DEFAULT_MU,
) -> Search:
    """Wrap a retriever and rerank its top candidates by query likelihood.

    Candidates from ``search(query, max(k, depth))`` are rescored with the
    Dirichlet-smoothed language model score
    ``sum(qtf * log((tf + mu * p(term | collection)) / (doc_len + mu)))``,
    where ``p(term | collection)`` is the term's share of all corpus tokens.
    Terms absent from the corpus contribute nothing, and tied scores keep the
    first-stage candidate order.
    """
    if not callable(search):
        raise TypeError("search must be callable")
    depth = positive_int(depth, "depth")
    mu = _positive_float(mu, "mu")
    term_counts: dict[str, Counter[str]] = {}
    lengths: dict[str, int] = {}
    collection: Counter[str] = Counter()
    for doc_id, text in validated_corpus(corpus):
        counts = Counter(tokenize(text))
        term_counts[doc_id] = counts
        lengths[doc_id] = sum(counts.values())
        collection.update(counts)
    total_tokens = sum(collection.values())

    def rerank(query: str, k: int = 10) -> list[tuple[str, float]]:
        k = positive_int(k, "k")
        candidate_depth = max(k, depth)
        results = list(islice(search(query, candidate_depth), candidate_depth))
        doc_ids = validated_result_ids(results)
        seen: set[str] = set()
        for doc_id in doc_ids:
            if doc_id not in term_counts:
                raise ValueError(f"search returned unknown document id {doc_id!r}")
            if doc_id in seen:
                raise ValueError(f"search results contain duplicate document id {doc_id!r}")
            seen.add(doc_id)
        query_tokens = Counter(tokenize(query))
        scored: list[tuple[str, float]] = []
        for doc_id in doc_ids:
            terms = term_counts[doc_id]
            length = lengths[doc_id]
            score = 0.0
            for term, qtf in query_tokens.items():
                collection_tf = collection.get(term, 0)
                if not collection_tf:
                    continue
                tf = terms.get(term, 0)
                p_collection = collection_tf / total_tokens
                score += qtf * math.log((tf + mu * p_collection) / (length + mu))
            scored.append((doc_id, score))
        scored.sort(key=lambda item: -item[1])
        return scored[:k]

    return rerank
