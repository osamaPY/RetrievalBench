"""Shared input checks for the public helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Integral, Real

MAX_RELEVANCE = 100


def positive_int(value: int, name: str = "k") -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def validated_grades(relevance: Mapping[str, int]) -> dict[str, int]:
    """Return the positive grades after validating every grade."""
    if not isinstance(relevance, Mapping):
        raise TypeError("relevance must be a mapping from document id to grade")
    positive: dict[str, int] = {}
    for doc_id, grade in relevance.items():
        if not isinstance(doc_id, str):
            raise TypeError("relevance keys must be strings")
        if isinstance(grade, bool) or not isinstance(grade, Integral):
            raise TypeError(f"relevance grade for {doc_id!r} must be an integer")
        grade = int(grade)
        if grade < 0:
            raise ValueError(f"relevance grade for {doc_id!r} must be non-negative")
        if grade > MAX_RELEVANCE:
            raise ValueError(f"relevance grade for {doc_id!r} must be at most {MAX_RELEVANCE}")
        if grade > 0:
            positive[doc_id] = grade
    return positive


def positive_grades(relevance: Mapping[str, int]) -> dict[str, int]:
    positive = validated_grades(relevance)
    if not positive:
        raise ValueError("relevance must contain at least one positive judgement")
    return positive


def validated_corpus(corpus: Mapping[str, str]) -> list[tuple[str, str]]:
    """Validate a document-id/text mapping and return its items."""
    if not isinstance(corpus, Mapping):
        raise TypeError("corpus must be a mapping from document id to text")
    if not corpus:
        raise ValueError("corpus must contain at least one document")
    items: list[tuple[str, str]] = []
    for doc_id, text in corpus.items():
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("document ids must be non-empty strings")
        if not isinstance(text, str):
            raise TypeError(f"text for document {doc_id!r} must be a string")
        items.append((doc_id, text))
    return items


def validated_result_ids(results: Iterable[object]) -> list[str]:
    """Validate ``(document_id, score)`` search results and return the ids."""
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
    return doc_ids
