"""Retrieval quality metrics for a fixed set of judged queries."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from numbers import Integral
from statistics import fmean
from typing import TypedDict

from ._validation import positive_grades, positive_int, validated_grades

Relevance = Mapping[str, int]
_METRIC_NAMES = ("recall", "ndcg", "mrr")


class PairedBootstrapResult(TypedDict):
    metric: str
    k: int
    samples: int
    seed: int
    mean_a: float
    mean_b: float
    difference: float
    ci_low: float
    ci_high: float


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


def _validated_evaluable(qrels: Mapping[str, Relevance]) -> dict[str, dict[str, int]]:
    if not isinstance(qrels, Mapping):
        raise TypeError("qrels must be a mapping from query id to relevance")
    if not qrels:
        raise ValueError("qrels must contain at least one query")
    for query_id in qrels:
        if not isinstance(query_id, str):
            raise TypeError("qrels keys must be query id strings")
    evaluable: dict[str, dict[str, int]] = {}
    for query_id, judgements in qrels.items():
        positive = validated_grades(judgements)
        if positive:
            evaluable[query_id] = positive
    if not evaluable:
        raise ValueError("qrels must contain at least one query with positive judgements")
    return evaluable


def _checked_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Relevance],
    evaluable: Mapping[str, Mapping[str, int]],
) -> dict[str, list[str]]:
    if not isinstance(rankings, Mapping):
        raise TypeError("rankings must be a mapping from query id to ranking")
    for query_id in rankings:
        if not isinstance(query_id, str):
            raise TypeError("rankings keys must be query id strings")
    missing = sorted(set(evaluable) - set(rankings))
    extra = sorted(set(rankings) - set(qrels))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing rankings for {missing}")
        if extra:
            parts.append(f"rankings for unjudged queries {extra}")
        raise ValueError("; ".join(parts))
    return {query_id: _check_ranking(rankings[query_id]) for query_id in evaluable}


def _metric_value(
    metric: str, ranked: list[str], positive: Mapping[str, int], k: int
) -> float:
    if metric == "recall":
        return _recall(ranked, positive, k)
    if metric == "ndcg":
        return _ndcg(ranked, positive, k)
    return _reciprocal_rank(ranked[:k], positive)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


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
    if isinstance(ks, (str, bytes)) or not isinstance(ks, Sequence):
        raise TypeError("ks must be a sequence of integers")
    if not ks:
        raise ValueError("ks must contain at least one cutoff")
    cutoffs = sorted({positive_int(k) for k in ks})
    evaluable = _validated_evaluable(qrels)
    checked = _checked_rankings(rankings, qrels, evaluable)

    recall_scores: dict[int, list[float]] = {k: [] for k in cutoffs}
    ndcg_scores: dict[int, list[float]] = {k: [] for k in cutoffs}
    rr_scores: list[float] = []
    for query_id in sorted(evaluable):
        positive = evaluable[query_id]
        ranked = checked[query_id]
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


def paired_bootstrap(
    rankings_a: Mapping[str, Sequence[str]],
    rankings_b: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Relevance],
    *,
    k: int = 10,
    metric: str = "ndcg",
    samples: int = 2000,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Compare two runs on the same queries with a paired bootstrap.

    ``metric`` is ``"recall"``, ``"ndcg"`` or ``"mrr"`` at cutoff ``k``.
    Queries are resampled with replacement ``samples`` times; the 2.5th and
    97.5th percentiles of the resampled mean difference (A minus B) form a 95%
    percentile interval for ``difference``.
    """
    k = positive_int(k)
    if not isinstance(metric, str):
        raise TypeError("metric must be a string")
    if metric not in _METRIC_NAMES:
        raise ValueError("metric must be 'recall', 'ndcg' or 'mrr'")
    samples = positive_int(samples, "samples")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("seed must be an integer")
    seed = int(seed)
    evaluable = _validated_evaluable(qrels)
    checked_a = _checked_rankings(rankings_a, qrels, evaluable)
    checked_b = _checked_rankings(rankings_b, qrels, evaluable)
    query_ids = sorted(evaluable)
    a_scores = [
        _metric_value(metric, checked_a[query_id], evaluable[query_id], k)
        for query_id in query_ids
    ]
    b_scores = [
        _metric_value(metric, checked_b[query_id], evaluable[query_id], k)
        for query_id in query_ids
    ]
    differences = [a - b for a, b in zip(a_scores, b_scores)]
    n_queries = len(differences)
    rng = random.Random(seed)
    boot_means = [
        math.fsum(differences[rng.randrange(n_queries)] for _ in range(n_queries))
        / n_queries
        for _ in range(samples)
    ]
    boot_means.sort()
    return {
        "metric": metric,
        "k": k,
        "samples": samples,
        "seed": seed,
        "mean_a": fmean(a_scores),
        "mean_b": fmean(b_scores),
        "difference": fmean(differences),
        "ci_low": _quantile(boot_means, 0.025),
        "ci_high": _quantile(boot_means, 0.975),
    }
