import math

import pytest

from retrievalbench.metrics import (
    _quantile,
    evaluate_rankings,
    ndcg_at_k,
    paired_bootstrap,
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


def _paired_example():
    qrels = {
        "q1": {"a": 2, "b": 1},
        "q2": {"a": 1},
        "q3": {"b": 1},
    }
    best = {"q1": ["a", "b"], "q2": ["a"], "q3": ["b"]}
    worse = {"q1": ["b", "a"], "q2": ["x"], "q3": ["b"]}
    return qrels, best, worse


@pytest.mark.parametrize(
    ("metric", "key"),
    [("recall", "recall@2"), ("ndcg", "ndcg@2"), ("mrr", "mrr")],
)
def test_paired_bootstrap_matches_evaluate_rankings(metric, key):
    qrels, best, worse = _paired_example()
    expected_a = evaluate_rankings(best, qrels, ks=(2,))[key]
    expected_b = evaluate_rankings(worse, qrels, ks=(2,))[key]
    result = paired_bootstrap(
        best, worse, qrels, k=2, metric=metric, samples=200, seed=3
    )
    assert result["metric"] == metric
    assert result["k"] == 2
    assert result["samples"] == 200
    assert result["seed"] == 3
    assert result["mean_a"] == pytest.approx(expected_a)
    assert result["mean_b"] == pytest.approx(expected_b)
    assert result["difference"] == pytest.approx(expected_a - expected_b)
    assert result["ci_low"] <= result["ci_high"]


def test_paired_bootstrap_identical_rankings_has_zero_interval():
    qrels, best, _ = _paired_example()
    result = paired_bootstrap(best, best, qrels, k=2, metric="ndcg", samples=100)
    assert result["difference"] == 0.0
    assert result["ci_low"] == 0.0
    assert result["ci_high"] == 0.0
    assert result["mean_a"] == result["mean_b"]


def test_paired_bootstrap_is_deterministic_and_reverses_direction():
    qrels, best, worse = _paired_example()
    first = paired_bootstrap(
        best, worse, qrels, k=2, metric="recall", samples=500, seed=11
    )
    second = paired_bootstrap(
        best, worse, qrels, k=2, metric="recall", samples=500, seed=11
    )
    assert first == second
    assert first["difference"] > 0
    reversed_result = paired_bootstrap(
        worse, best, qrels, k=2, metric="recall", samples=500, seed=11
    )
    assert reversed_result["difference"] == pytest.approx(-first["difference"])
    assert reversed_result["mean_a"] == pytest.approx(first["mean_b"])
    assert reversed_result["mean_b"] == pytest.approx(first["mean_a"])
    assert reversed_result["ci_low"] == pytest.approx(-first["ci_high"])
    assert reversed_result["ci_high"] == pytest.approx(-first["ci_low"])


def test_paired_bootstrap_ignores_zero_only_queries_like_evaluate():
    qrels = {"q1": {"a": 1}, "q2": {"b": 0}}
    rankings_a = {"q1": ["a"]}
    rankings_b = {"q1": ["b"], "q2": ["b"]}
    result = paired_bootstrap(
        rankings_a, rankings_b, qrels, k=1, metric="recall", samples=100
    )
    assert result["mean_a"] == 1.0
    assert result["mean_b"] == 0.0
    assert result["difference"] == 1.0


def test_paired_bootstrap_mrr_uses_cutoff_k():
    qrels = {"q": {"b": 1}}
    rankings = {"q": ["a", "c", "b"]}
    truncated = paired_bootstrap(rankings, rankings, qrels, k=2, metric="mrr", samples=10)
    full = paired_bootstrap(rankings, rankings, qrels, k=3, metric="mrr", samples=10)
    assert truncated["mean_a"] == 0.0
    assert full["mean_a"] == pytest.approx(1.0 / 3.0)


def test_quantile_interpolates_linearly():
    values = [1.0, 2.0, 3.0, 4.0]
    assert _quantile(values, 0.0) == 1.0
    assert _quantile(values, 0.5) == 2.5
    assert _quantile(values, 0.25) == pytest.approx(1.75)
    assert _quantile(values, 0.975) == pytest.approx(3.925)


def test_paired_bootstrap_validation():
    qrels = {"q1": {"d1": 1}}
    rankings = {"q1": ["d1"]}
    with pytest.raises(TypeError, match="mapping"):
        paired_bootstrap([], rankings, qrels)
    with pytest.raises(TypeError, match="string"):
        paired_bootstrap(rankings, rankings, qrels, metric=1)
    with pytest.raises(ValueError, match="recall"):
        paired_bootstrap(rankings, rankings, qrels, metric="map")
    with pytest.raises(ValueError, match="positive"):
        paired_bootstrap(rankings, rankings, qrels, k=0)
    with pytest.raises(ValueError, match="positive"):
        paired_bootstrap(rankings, rankings, qrels, samples=0)
    with pytest.raises(TypeError, match="integer"):
        paired_bootstrap(rankings, rankings, qrels, samples=True)
    with pytest.raises(TypeError, match="integer"):
        paired_bootstrap(rankings, rankings, qrels, seed=True)
    with pytest.raises(TypeError, match="integer"):
        paired_bootstrap(rankings, rankings, qrels, seed=1.5)
    with pytest.raises(ValueError, match="missing rankings"):
        paired_bootstrap({}, rankings, qrels)
    with pytest.raises(ValueError, match="missing rankings"):
        paired_bootstrap(rankings, {}, qrels)
    with pytest.raises(ValueError, match="unjudged"):
        paired_bootstrap({"q1": ["d1"], "q2": ["d1"]}, rankings, qrels)
    with pytest.raises(ValueError, match="at least one query"):
        paired_bootstrap({}, {}, {})
    with pytest.raises(ValueError, match="positive judgements"):
        paired_bootstrap(rankings, rankings, {"q1": {"d1": 0}})
    with pytest.raises(ValueError, match="duplicate"):
        paired_bootstrap({"q1": ["d1", "d1"]}, rankings, qrels)
    with pytest.raises(ValueError, match="duplicate"):
        paired_bootstrap(rankings, {"q1": ["d1", "d1"]}, qrels)
