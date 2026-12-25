from pathlib import Path

import pytest

from reports.build_report import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    DENSE_DIM,
    build_collection,
    build_dense_vectors,
    compare_retrievers,
    evaluate_retrievers,
    render_report,
)


def test_build_collection_is_deterministic_and_valid():
    first = build_collection(seed=7)
    second = build_collection(seed=7)
    other = build_collection(seed=8)
    assert first == second
    assert first != other
    assert len(first.corpus) == 300
    assert len(first.queries) == 40
    assert set(first.qrels) == set(first.queries)
    for judgements in first.qrels.values():
        assert judgements
        assert set(judgements) <= set(first.corpus)
        assert set(judgements.values()) <= {1, 2}
        assert 2 in judgements.values()


def test_dense_vectors_are_deterministic_and_complete():
    dataset = build_collection(seed=7)
    doc_vectors, query_vectors = build_dense_vectors(dataset, seed=7)
    assert (doc_vectors, query_vectors) == build_dense_vectors(dataset, seed=7)
    assert set(doc_vectors) == set(dataset.corpus)
    assert set(query_vectors) == set(dataset.queries.values())
    assert all(len(vector) == DENSE_DIM for vector in doc_vectors.values())
    assert all(len(vector) == DENSE_DIM for vector in query_vectors.values())
    other_docs, _ = build_dense_vectors(dataset, seed=8)
    assert other_docs != doc_vectors


def test_evaluate_and_render_report():
    dataset = build_collection(seed=11)
    rows, rankings = evaluate_retrievers(dataset, k=5)
    assert [row["name"] for row in rows] == [
        "bm25",
        "tfidf",
        "hybrid",
        "dense",
        "ivf",
        "bm25+lm",
        "hybrid+lm",
        "dense+lm",
    ]
    assert list(rankings) == [row["name"] for row in rows]
    for row in rows:
        assert 0.0 <= row["metrics"]["recall@5"] <= 1.0
        assert 0.0 <= row["metrics"]["ndcg@5"] <= 1.0
        assert 0.0 <= row["metrics"]["mrr"] <= 1.0
        assert row["latency_ms"]["median"] >= 0.0
        assert row["latency_ms"]["p95"] >= row["latency_ms"]["median"]
        assert row["memory_kb"] > 0.0
        assert set(rankings[row["name"]]) == set(dataset.queries)
        for doc_ids in rankings[row["name"]].values():
            assert len(doc_ids) <= 5
            assert set(doc_ids) <= set(dataset.corpus)

    comparisons = compare_retrievers(dataset, rankings, k=5)
    assert [item["name"] for item in comparisons] == [
        "tfidf",
        "hybrid",
        "dense",
        "ivf",
        "bm25+lm",
        "hybrid+lm",
        "dense+lm",
    ]
    for item in comparisons:
        for metric in ("recall", "ndcg", "mrr"):
            result = item[metric]
            assert result["metric"] == metric
            assert result["k"] == 5
            assert result["samples"] == BOOTSTRAP_SAMPLES
            assert result["seed"] == BOOTSTRAP_SEED
            assert result["ci_low"] <= result["ci_high"]
            assert result["difference"] == pytest.approx(
                result["mean_a"] - result["mean_b"]
            )

    page = render_report(dataset, rows, comparisons, k=5)
    assert page.startswith("<!DOCTYPE html>")
    assert "Recall@5" in page and "nDCG@5" in page
    assert "Paired comparison vs bm25" in page
    assert "95% CI" in page
    assert f"{BOOTSTRAP_SAMPLES} resamples, seed {BOOTSTRAP_SEED}" in page
    for row in rows:
        assert f"<td>{row['name']}</td>" in page
    for item in comparisons:
        assert f"<td>{item['name']}</td><td>" in page
    assert "<script" not in page
    assert "<link" not in page


def test_committed_report_exists():
    report = Path(__file__).resolve().parent.parent / "docs" / "index.html"
    page = report.read_text(encoding="utf-8")
    assert "RetrievalBench leaderboard" in page
    assert "synthetic" in page
    assert "Paired comparison vs bm25" in page
    assert "95% CI" in page
    for name in (
        "bm25",
        "tfidf",
        "hybrid",
        "dense",
        "ivf",
        "bm25+lm",
        "hybrid+lm",
        "dense+lm",
    ):
        assert f"<td>{name}</td>" in page
