"""Load BEIR-style retrieval datasets from local JSONL and TSV files."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._validation import MAX_RELEVANCE


@dataclass(frozen=True)
class Dataset:
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            yield line_no, record


def _load_corpus(path: Path) -> dict[str, str]:
    corpus: dict[str, str] = {}
    for line_no, record in _iter_jsonl(path):
        doc_id = record.get("_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{path}:{line_no}: _id must be a non-empty string")
        if doc_id != doc_id.strip():
            raise ValueError(f"{path}:{line_no}: _id must not have surrounding whitespace")
        if doc_id in corpus:
            raise ValueError(f"{path}:{line_no}: duplicate document id {doc_id!r}")
        text = record.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{path}:{line_no}: text must be a string")
        title = record.get("title")
        if "title" in record and not isinstance(title, str):
            raise ValueError(f"{path}:{line_no}: title must be a string when present")
        parts = [part.strip() for part in (title, text) if part and part.strip()]
        if not parts:
            raise ValueError(f"{path}:{line_no}: document {doc_id!r} has no title or text")
        corpus[doc_id] = " ".join(parts)
    if not corpus:
        raise ValueError(f"{path}: corpus is empty")
    return corpus


def _load_queries(path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    for line_no, record in _iter_jsonl(path):
        query_id = record.get("_id")
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError(f"{path}:{line_no}: _id must be a non-empty string")
        if query_id != query_id.strip():
            raise ValueError(f"{path}:{line_no}: _id must not have surrounding whitespace")
        if query_id in queries:
            raise ValueError(f"{path}:{line_no}: duplicate query id {query_id!r}")
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}:{line_no}: query text must be a non-empty string")
        queries[query_id] = text
    if not queries:
        raise ValueError(f"{path}: queries are empty")
    return queries


def _load_qrels(
    path: Path, queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header_row = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{path}: missing header row") from exc
        header = [name.strip() for name in header_row]
        expected = ["query-id", "corpus-id", "score"]
        if header != expected:
            raise ValueError(f"{path}: expected header {expected}, got {header}")
        try:
            for row in reader:
                line_no = reader.line_num
                if not row:
                    continue
                if len(row) != 3:
                    raise ValueError(f"{path}:{line_no}: expected 3 tab-separated columns")
                query_id = row[0]
                doc_id = row[1]
                if query_id != query_id.strip() or doc_id != doc_id.strip():
                    raise ValueError(f"{path}:{line_no}: ids must not have surrounding whitespace")
                if query_id not in queries:
                    raise ValueError(f"{path}:{line_no}: unknown query id {query_id!r}")
                if doc_id not in corpus:
                    raise ValueError(f"{path}:{line_no}: unknown document id {doc_id!r}")
                try:
                    score = int(row[2].strip())
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: score must be an integer") from exc
                if score < 0:
                    raise ValueError(f"{path}:{line_no}: score must be non-negative")
                if score > MAX_RELEVANCE:
                    raise ValueError(f"{path}:{line_no}: score must be at most {MAX_RELEVANCE}")
                judgements = qrels.setdefault(query_id, {})
                if doc_id in judgements:
                    raise ValueError(
                        f"{path}:{line_no}: duplicate judgement for {query_id!r}, {doc_id!r}"
                    )
                judgements[doc_id] = score
        except csv.Error as exc:
            raise ValueError(f"{path}:{reader.line_num}: invalid TSV: {exc}") from exc
    if not qrels:
        raise ValueError(f"{path}: qrels has no judgements")
    return qrels


def load_beir(directory: str | Path, split: str = "test") -> Dataset:
    """Load ``corpus.jsonl``, ``queries.jsonl`` and ``qrels/<split>.tsv`` from a directory."""
    if not isinstance(split, str) or not split or split in (".", "..") or "/" in split or "\\" in split:
        raise ValueError("split must be a plain file name such as test or dev")
    path = Path(directory)
    corpus = _load_corpus(path / "corpus.jsonl")
    queries = _load_queries(path / "queries.jsonl")
    qrels = _load_qrels(path / "qrels" / f"{split}.tsv", queries, corpus)
    return Dataset(corpus=corpus, queries=queries, qrels=qrels)
