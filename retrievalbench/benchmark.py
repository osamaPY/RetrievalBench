"""Run a retriever over a dataset and report quality and latency."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import islice
from numbers import Real
from statistics import median
from typing import TypedDict

from ._validation import positive_int, validated_grades
from .data import Dataset
from .metrics import evaluate_rankings

Search = Callable[[str, int], Iterable[tuple[str, float]]]


class LatencySummary(TypedDict):
    median: float
    p95: float


class BenchmarkResult(TypedDict):
    n_queries: int
    k: int
    metrics: dict[str, float]
    latency_ms: LatencySummary


def _p95(sorted_values: Sequence[float]) -> float:
    if not sorted_values:
        raise ValueError("latency values must not be empty")
    rank = math.ceil(0.95 * len(sorted_values))
    return sorted_values[rank - 1]


def _extract_ids(
    results: Iterable[tuple[str, float]], corpus: Mapping[str, str]
) -> list[str]:
    doc_ids: list[str] = []
    for item in results:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("search must return (document_id, score) pairs")
        doc_id, score = item
        if not isinstance(doc_id, str):
            raise ValueError("search results must contain string document ids")
        if isinstance(score, bool) or not isinstance(score, Real):
            raise ValueError(f"search score for {doc_id!r} must be a finite number")
        if not math.isfinite(float(score)):
            raise ValueError(f"search score for {doc_id!r} must be a finite number")
        doc_ids.append(doc_id)
    for doc_id in doc_ids:
        if doc_id not in corpus:
            raise ValueError(f"search returned unknown document id {doc_id!r}")
    return doc_ids


def run_benchmark(dataset: Dataset, search: Search, k: int = 10) -> BenchmarkResult:
    """Evaluate ``search(query, k)`` on queries with positive relevance judgements."""
    k = positive_int(k)
    if not callable(search):
        raise TypeError("search must be callable")
    qrels: dict[str, dict[str, int]] = {}
    for query_id, judgements in dataset.qrels.items():
        if not isinstance(query_id, str):
            raise TypeError("qrels keys must be query id strings")
        if query_id not in dataset.queries:
            raise ValueError(f"qrels query {query_id!r} is missing from dataset queries")
        positive = validated_grades(judgements)
        for doc_id in judgements:
            if doc_id not in dataset.corpus:
                raise ValueError(f"qrels document {doc_id!r} is missing from dataset corpus")
        if positive:
            qrels[query_id] = positive
    if not qrels:
        raise ValueError("dataset has no queries with positive relevance judgements")

    rankings: dict[str, list[str]] = {}
    latencies_ms: list[float] = []
    for query_id in sorted(qrels):
        query_text = dataset.queries[query_id]
        started = time.perf_counter()
        results = list(islice(search(query_text, k), k))
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        rankings[query_id] = _extract_ids(results, dataset.corpus)

    sorted_latencies = sorted(latencies_ms)
    return {
        "n_queries": len(qrels),
        "k": k,
        "metrics": evaluate_rankings(rankings, qrels, ks=(k,)),
        "latency_ms": {
            "median": median(latencies_ms),
            "p95": _p95(sorted_latencies),
        },
    }
