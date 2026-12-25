"""Shared input checks for the public helpers."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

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
