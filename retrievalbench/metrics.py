"""Retrieval quality metrics for a fixed set of judged queries."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import fmean

from ._validation import positive_grades, positive_int, validated_grades

Relevance = Mapping[str, int]


def _check_ranking(ranked: Sequence[str]) -> list[str]:
    if isinstance(ranked, (str, bytes)) or not isinstance(ranked, Sequence):
        raise TypeError("ranking must be a sequence of document ids")
    doc_ids = list(ranked)
    for doc_id in doc_ids:
        if not isinstance(doc_id, str):
            raise TypeError("document ids in a ranking must be strings")
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("ranking contains duplicate document ids")
    return doc_ids


def _recall(ranked: list[str], positive: Mapping[str, int], k: int) -> float:
    hits = sum(1 for doc_id in ranked[:k] if doc_id in positive)
    return hits / len(positive)


def _ndcg(ranked: list[str], positive: Mapping[str, int], k: int) -> float:
    gains = [positive.get(doc_id, 0) for doc_id in ranked[:k]]
    dcg = math.fsum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(gains, start=1)
        if grade > 0
    )
    ideal = sorted(positive.values(), reverse=True)[:k]
    idcg = math.fsum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return dcg / idcg


def _reciprocal_rank(ranked: list[str], positive: Mapping[str, int]) -> float:
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in positive:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked: Sequence[str], relevance: Relevance, k: int) -> float:
    """Fraction of relevant documents found in the top k positions."""
    k = positive_int(k)
    return _recall(_check_ranking(ranked), positive_grades(relevance), k)


def ndcg_at_k(ranked: Sequence[str], relevance: Relevance, k: int) -> float:
    """Graded nDCG@k with exponential gains ``2**grade - 1``."""
    k = positive_int(k)
    return _ndcg(_check_ranking(ranked), positive_grades(relevance), k)


def reciprocal_rank(ranked: Sequence[str], relevance: Relevance) -> float:
    """Reciprocal rank of the first relevant document in the ranking."""
    return _reciprocal_rank(_check_ranking(ranked), positive_grades(relevance))


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Relevance],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Average metrics over judged queries, keyed like ``recall@10`` and ``mrr``."""
    if not isinstance(rankings, Mapping):
        raise TypeError("rankings must be a mapping from query id to ranking")
    if not isinstance(qrels, Mapping):
        raise TypeError("qrels must be a mapping from query id to relevance")
    if isinstance(ks, (str, bytes)) or not isinstance(ks, Sequence):
        raise TypeError("ks must be a sequence of integers")
    if not ks:
        raise ValueError("ks must contain at least one cutoff")
    cutoffs = sorted({positive_int(k) for k in ks})
    if not qrels:
        raise ValueError("qrels must contain at least one query")
    for name, mapping in (("rankings", rankings), ("qrels", qrels)):
        for query_id in mapping:
            if not isinstance(query_id, str):
                raise TypeError(f"{name} keys must be query id strings")
    evaluable: dict[str, dict[str, int]] = {}
    for query_id, judgements in qrels.items():
        positive = validated_grades(judgements)
        if positive:
            evaluable[query_id] = positive
    if not evaluable:
        raise ValueError("qrels must contain at least one query with positive judgements")
    missing = sorted(set(evaluable) - set(rankings))
    extra = sorted(set(rankings) - set(qrels))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing rankings for {missing}")
        if extra:
            parts.append(f"rankings for unjudged queries {extra}")
        raise ValueError("; ".join(parts))

    recall_scores: dict[int, list[float]] = {k: [] for k in cutoffs}
    ndcg_scores: dict[int, list[float]] = {k: [] for k in cutoffs}
    rr_scores: list[float] = []
    for query_id in sorted(evaluable):
        positive = evaluable[query_id]
        ranked = _check_ranking(rankings[query_id])
        for k in cutoffs:
            recall_scores[k].append(_recall(ranked, positive, k))
            ndcg_scores[k].append(_ndcg(ranked, positive, k))
        rr_scores.append(_reciprocal_rank(ranked, positive))

    results: dict[str, float] = {}
    for k in cutoffs:
        results[f"recall@{k}"] = fmean(recall_scores[k])
        results[f"ndcg@{k}"] = fmean(ndcg_scores[k])
    results["mrr"] = fmean(rr_scores)
    return results
