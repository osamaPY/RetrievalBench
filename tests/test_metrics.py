import math

import pytest

from retrievalbench.metrics import (
    evaluate_rankings,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_counts_hits_below_cutoff():
    relevance = {"a": 1, "b": 1, "c": 0}
    assert recall_at_k(["x", "a", "b"], relevance, k=1) == 0.0
    assert recall_at_k(["x", "a", "b"], relevance, k=2) == 0.5
    assert recall_at_k(["x", "a", "b"], relevance, k=5) == 1.0


def test_ndcg_with_graded_relevance_averages_log_discounted_gains():
    relevance = {"a": 3, "b": 1, "c": 2}
    assert ndcg_at_k(["a", "c", "b"], relevance, k=3) == 1.0
    assert ndcg_at_k(["b", "c", "a"], relevance, k=3) == pytest.approx(0.6806060567602009)
    assert ndcg_at_k(["b", "c", "a"], relevance, k=1) == pytest.approx(1.0 / 7.0)


def test_reciprocal_rank_uses_first_relevant_position():
    relevance = {"a": 1}
    assert reciprocal_rank(["x", "y", "a"], relevance) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(["a", "x"], relevance) == 1.0
    assert reciprocal_rank(["x", "y"], relevance) == 0.0
    assert reciprocal_rank([], relevance) == 0.0


def test_evaluate_rankings_means_metrics_over_queries():
    qrels = {
        "q1": {"d1": 1, "d2": 1},
        "q2": {"d3": 1},
    }
    rankings = {
        "q1": ["d1", "d2"],
        "q2": ["d1", "d3"],
    }
    results = evaluate_rankings(rankings, qrels, ks=(1, 2))
    assert results["recall@1"] == pytest.approx(0.25)
    assert results["recall@2"] == pytest.approx(1.0)
    assert results["ndcg@1"] == pytest.approx(0.5)
    assert results["ndcg@2"] == pytest.approx((1.0 + 1.0 / math.log2(3)) / 2.0)
    assert results["mrr"] == pytest.approx(0.75)


def test_evaluate_rankings_deduplicates_cutoffs():
    results = evaluate_rankings({"q": ["d"]}, {"q": {"d": 1}}, ks=(2, 2, 1))
    assert set(results) == {"recall@1", "ndcg@1", "recall@2", "ndcg@2", "mrr"}


def test_evaluate_rankings_ignores_queries_without_positive_judgements():
    qrels = {"q1": {"d1": 1}, "q2": {"d2": 0}}
    expected = {"recall@1": 1.0, "ndcg@1": 1.0, "mrr": 1.0}
    assert evaluate_rankings({"q1": ["d1"]}, qrels, ks=(1,)) == expected
    assert evaluate_rankings({"q1": ["d1"], "q2": ["d2"]}, qrels, ks=(1,)) == expected


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k):
    with pytest.raises(ValueError, match="positive"):
        recall_at_k(["a"], {"a": 1}, k)
    with pytest.raises(ValueError, match="positive"):
        ndcg_at_k(["a"], {"a": 1}, k)


@pytest.mark.parametrize("k", [True, 1.5, "2"])
def test_k_must_be_an_integer(k):
    with pytest.raises(TypeError, match="integer"):
        recall_at_k(["a"], {"a": 1}, k)


def test_rankings_reject_non_sequences_and_bad_ids():
    with pytest.raises(TypeError, match="sequence"):
        recall_at_k("abc", {"a": 1}, k=1)
    with pytest.raises(TypeError, match="strings"):
        recall_at_k(["a", 3], {"a": 1}, k=2)
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank(["a", "a"], {"a": 1})


def test_relevance_validation():
    with pytest.raises(TypeError, match="mapping"):
        recall_at_k(["a"], [("a", 1)], k=1)
    with pytest.raises(TypeError, match="keys"):
        recall_at_k(["a"], {1: 1}, k=1)
    with pytest.raises(TypeError, match="integer"):
        recall_at_k(["a"], {"a": True}, k=1)
    with pytest.raises(TypeError, match="integer"):
        recall_at_k(["a"], {"a": 1.5}, k=1)
    with pytest.raises(ValueError, match="non-negative"):
        recall_at_k(["a"], {"a": -1}, k=1)
    with pytest.raises(ValueError, match="at most 100"):
        recall_at_k(["a"], {"a": 101}, k=1)
    with pytest.raises(ValueError, match="positive judgement"):
        recall_at_k(["a"], {"a": 0}, k=1)


def test_evaluate_rankings_validation():
    qrels = {"q1": {"d1": 1}}
    with pytest.raises(ValueError, match="missing rankings"):
        evaluate_rankings({}, qrels)
    with pytest.raises(ValueError, match="unjudged"):
        evaluate_rankings({"q1": ["d1"], "q2": ["d1"]}, qrels)
    with pytest.raises(ValueError, match="at least one query"):
        evaluate_rankings({}, {})
    with pytest.raises(ValueError, match="positive judgements"):
        evaluate_rankings({"q1": ["d1"]}, {"q1": {"d1": 0}})
    with pytest.raises(ValueError, match="at least one cutoff"):
        evaluate_rankings({"q1": ["d1"]}, qrels, ks=())
    with pytest.raises(TypeError, match="sequence"):
        evaluate_rankings({"q1": ["d1"]}, qrels, ks=1)
    with pytest.raises(TypeError, match="query id strings"):
        evaluate_rankings({1: ["d1"]}, qrels)

