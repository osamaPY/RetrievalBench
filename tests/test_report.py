from pathlib import Path

from reports.build_report import build_collection, evaluate_retrievers, render_report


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


def test_evaluate_and_render_report():
    dataset = build_collection(seed=11)
    rows = evaluate_retrievers(dataset, k=5)
    assert [row["name"] for row in rows] == ["bm25", "tfidf", "hybrid", "bm25+lm", "hybrid+lm"]
    for row in rows:
        assert 0.0 <= row["metrics"]["recall@5"] <= 1.0
        assert 0.0 <= row["metrics"]["ndcg@5"] <= 1.0
        assert 0.0 <= row["metrics"]["mrr"] <= 1.0
        assert row["latency_ms"]["median"] >= 0.0
        assert row["latency_ms"]["p95"] >= row["latency_ms"]["median"]
        assert row["memory_kb"] > 0.0

    page = render_report(dataset, rows, k=5)
    assert page.startswith("<!DOCTYPE html>")
    assert "Recall@5" in page and "nDCG@5" in page
    for row in rows:
        assert f"<td>{row['name']}</td>" in page
    assert "<script" not in page
    assert "<link" not in page


def test_committed_report_exists():
    report = Path(__file__).resolve().parent.parent / "docs" / "index.html"
    page = report.read_text(encoding="utf-8")
    assert "RetrievalBench leaderboard" in page
    assert "synthetic" in page
    for name in ("bm25", "tfidf", "hybrid", "bm25+lm", "hybrid+lm"):
        assert f"<td>{name}</td>" in page
