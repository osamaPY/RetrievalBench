"""Reciprocal rank fusion for combining multiple retrieval runs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from heapq import nsmallest
from itertools import islice
from numbers import Integral

from ._validation import positive_int, validated_result_ids

DEFAULT_DEPTH = 100
DEFAULT_RRF_K = 60

Search = Callable[[str, int], Iterable[tuple[str, float]]]


def _non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = 10, rrf_k: int = DEFAULT_RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked document-id lists with reciprocal rank fusion.

    A document at 1-based ``rank`` in a list contributes ``1 / (rrf_k + rank)``.
    Contributions are summed across lists and ties are broken by document id.
    """
    k = positive_int(k)
    rrf_k = _non_negative_int(rrf_k, "rrf_k")
    if isinstance(rankings, (str, bytes)) or not isinstance(rankings, Sequence):
        raise TypeError("rankings must be a sequence of document-id sequences")
    scores: dict[str, float] = {}
    for ranking in rankings:
        if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Sequence):
            raise TypeError("each ranking must be a sequence of document ids")
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if not isinstance(doc_id, str):
                raise TypeError("document ids in a ranking must be strings")
            if doc_id in seen:
                raise ValueError(f"ranking contains duplicate document id {doc_id!r}")
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))


def fused_search(
    searches: Sequence[Search],
    *,
    depth: int = DEFAULT_DEPTH,
    rrf_k: int = DEFAULT_RRF_K,
) -> Search:
    """Combine retrievers with reciprocal rank fusion.

    The returned ``search(query, k)`` asks each retriever for ``max(k, depth)``
    candidates, fuses the resulting rankings, and returns the top ``k``.
    """
    if isinstance(searches, (str, bytes)) or not isinstance(searches, Sequence):
        raise TypeError("searches must be a sequence of search callables")
    if not searches:
        raise ValueError("searches must contain at least one search callable")
    if not all(callable(search) for search in searches):
        raise TypeError("every search must be callable")
    depth = positive_int(depth, "depth")
    rrf_k = _non_negative_int(rrf_k, "rrf_k")
    retrievers = tuple(searches)

    def search(query: str, k: int = 10) -> list[tuple[str, float]]:
        k = positive_int(k, "k")
        candidate_depth = max(k, depth)
        rankings: list[list[str]] = []
        for retriever in retrievers:
            results = list(islice(retriever(query, candidate_depth), candidate_depth))
            rankings.append(validated_result_ids(results))
        return reciprocal_rank_fusion(rankings, k=k, rrf_k=rrf_k)

    return search
