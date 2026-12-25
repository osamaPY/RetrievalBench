"""Exact cosine-similarity search over precomputed dense vectors."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from heapq import nsmallest
from numbers import Real
from pathlib import Path

from ._validation import positive_int
from .data import _iter_jsonl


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


class DenseIndex:
    """Rank documents by cosine similarity between precomputed vectors.

    Vectors must share one dimension and ties are broken by document id.
    Zero-norm document vectors score 0 against any query, and a zero-norm query
    returns no results.
    """

    def __init__(self, vectors: Mapping[str, Sequence[float]]):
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
        self.dimension = dimension
        self._vectors = normalized

    def search(self, query_vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(document_id, cosine_similarity)`` pairs, best first."""
        k = positive_int(k, "k")
        query = _validated_vector(query_vector, "query vector")
        if len(query) != self.dimension:
            raise ValueError(
                f"query vector has dimension {len(query)}, expected {self.dimension}"
            )
        query_unit = _unit(query)
        if query_unit is None:
            return []
        scored = (
            (doc_id, math.fsum(q * d for q, d in zip(query_unit, vector)))
            for doc_id, vector in self._vectors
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
