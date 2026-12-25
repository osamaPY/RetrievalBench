"""Exact and inverted-file cosine-similarity search over precomputed dense vectors."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from heapq import nsmallest
from numbers import Real
from pathlib import Path

from ._validation import positive_int
from .data import _iter_jsonl

KMEANS_ITERATIONS = 20


def _validated_vector(vector: object, name: str) -> tuple[float, ...]:
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    if not vector:
        raise ValueError(f"{name} must not be empty")
    values: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} values must be real numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} values must be finite")
        values.append(number)
    return tuple(values)


def _unit(vector: Sequence[float]) -> tuple[float, ...] | None:
    norm = math.sqrt(math.fsum(value * value for value in vector))
    if norm == 0.0:
        return None
    return tuple(value / norm for value in vector)


def _prepare_vectors(
    vectors: Mapping[str, Sequence[float]],
) -> tuple[int, list[tuple[str, tuple[float, ...]]]]:
    if not isinstance(vectors, Mapping):
        raise TypeError("vectors must be a mapping from document id to vector")
    if not vectors:
        raise ValueError("vectors must contain at least one document")
    checked: list[tuple[str, tuple[float, ...]]] = []
    for doc_id, vector in vectors.items():
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("document ids must be non-empty strings")
        name = f"vector for document {doc_id!r}"
        checked.append((doc_id, _validated_vector(vector, name)))
    dimension = len(checked[0][1])
    normalized: list[tuple[str, tuple[float, ...]]] = []
    for doc_id, vector in checked:
        if len(vector) != dimension:
            raise ValueError(
                f"vector for document {doc_id!r} has dimension {len(vector)}, "
                f"expected {dimension}"
            )
        unit = _unit(vector)
        normalized.append((doc_id, unit if unit is not None else (0.0,) * dimension))
    return dimension, normalized


def _checked_query(
    query_vector: object, dimension: int
) -> tuple[float, ...] | None:
    query = _validated_vector(query_vector, "query vector")
    if len(query) != dimension:
        raise ValueError(
            f"query vector has dimension {len(query)}, expected {dimension}"
        )
    return _unit(query)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right))


class DenseIndex:
    """Rank documents by cosine similarity between precomputed vectors.

    Vectors must share one dimension and ties are broken by document id.
    Zero-norm document vectors score 0 against any query, and a zero-norm query
    returns no results.
    """

    def __init__(self, vectors: Mapping[str, Sequence[float]]):
        self.dimension, self._vectors = _prepare_vectors(vectors)

    def search(self, query_vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(document_id, cosine_similarity)`` pairs, best first."""
        k = positive_int(k, "k")
        query_unit = _checked_query(query_vector, self.dimension)
        if query_unit is None:
            return []
        scored = (
            (doc_id, _cosine(query_unit, vector))
            for doc_id, vector in self._vectors
        )
        return nsmallest(k, scored, key=lambda item: (-item[1], item[0]))


def _cluster(
    points: list[tuple[float, ...]], nlist: int, seed: int
) -> list[tuple[float, ...]]:
    rng = random.Random(seed)
    centroids = [points[index] for index in rng.sample(range(len(points)), nlist)]
    assignments: list[int] | None = None
    for _ in range(KMEANS_ITERATIONS):
        new_assignments: list[int] = []
        for point in points:
            best = 0
            best_score = _cosine(point, centroids[0])
            for index in range(1, len(centroids)):
                score = _cosine(point, centroids[index])
                if score > best_score:
                    best = index
                    best_score = score
            new_assignments.append(best)
        if new_assignments == assignments:
            break
        assignments = new_assignments
        for index in range(len(centroids)):
            members = [
                point
                for point, assigned in zip(points, assignments)
                if assigned == index
            ]
            if not members:
                continue
            mean = tuple(
                math.fsum(member[axis] for member in members) / len(members)
                for axis in range(len(members[0]))
            )
            unit = _unit(mean)
            if unit is not None:
                centroids[index] = unit
    return centroids


class IvfIndex:
    """Approximate cosine search with an inverted-file (k-means) index.

    Documents are normalized and clustered into up to ``nlist`` clusters by
    deterministic k-means. A search scans only the ``nprobe`` clusters whose
    centroids are closest to the query, so scores and order are approximate
    until ``nprobe`` reaches ``nlist`` (the effective cluster count, which is
    capped by the number of nonzero vectors), where results match DenseIndex.
    """

    def __init__(
        self,
        vectors: Mapping[str, Sequence[float]],
        nlist: int = 8,
        nprobe: int = 2,
        seed: int = 0,
    ):
        self.dimension, normalized = _prepare_vectors(vectors)
        requested_nlist = positive_int(nlist, "nlist")
        self.nprobe = positive_int(nprobe, "nprobe")
        if self.nprobe > requested_nlist:
            raise ValueError("nprobe must not be greater than nlist")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        nonzero = [vector for _, vector in normalized if any(vector)]
        if not nonzero:
            centroids = [(0.0,) * self.dimension]
        else:
            effective_nlist = min(requested_nlist, len(nonzero))
            centroids = _cluster(nonzero, effective_nlist, seed)
        self.nlist = len(centroids)
        self._centroids = centroids
        self._lists: list[list[tuple[str, tuple[float, ...]]]] = [
            [] for _ in range(self.nlist)
        ]
        for doc_id, vector in normalized:
            best = 0
            best_score = _cosine(vector, centroids[0])
            for index in range(1, self.nlist):
                score = _cosine(vector, centroids[index])
                if score > best_score:
                    best = index
                    best_score = score
            self._lists[best].append((doc_id, vector))

    def search(self, query_vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(document_id, cosine_similarity)`` pairs from probed clusters."""
        k = positive_int(k, "k")
        query_unit = _checked_query(query_vector, self.dimension)
        if query_unit is None:
            return []
        probe = min(self.nprobe, self.nlist)
        probed = nsmallest(
            probe,
            range(self.nlist),
            key=lambda index: (-_cosine(query_unit, self._centroids[index]), index),
        )
        scored = (
            (doc_id, _cosine(query_unit, vector))
            for index in probed
            for doc_id, vector in self._lists[index]
        )
        return nsmallest(k, scored, key=lambda item: (-item[1], item[0]))


def load_embeddings(path: str | Path) -> dict[str, tuple[float, ...]]:
    """Load ``{"_id": ..., "vector": [...]}`` records from a JSONL file."""
    path = Path(path)
    vectors: dict[str, tuple[float, ...]] = {}
    dimension: int | None = None
    for line_no, record in _iter_jsonl(path):
        doc_id = record.get("_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{path}:{line_no}: _id must be a non-empty string")
        if doc_id != doc_id.strip():
            raise ValueError(f"{path}:{line_no}: _id must not have surrounding whitespace")
        if doc_id in vectors:
            raise ValueError(f"{path}:{line_no}: duplicate id {doc_id!r}")
        if "vector" not in record:
            raise ValueError(f"{path}:{line_no}: missing vector")
        vector = _validated_vector(record["vector"], f"{path}:{line_no}: vector")
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ValueError(
                f"{path}:{line_no}: vector has dimension {len(vector)}, expected {dimension}"
            )
        vectors[doc_id] = vector
    if not vectors:
        raise ValueError(f"{path}: embeddings are empty")
    return vectors
