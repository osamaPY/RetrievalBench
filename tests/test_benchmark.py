import math

import pytest

import retrievalbench.benchmark as benchmark_module
from retrievalbench import BM25Index, Dataset, load_beir, run_benchmark


def test_run_benchmark_reports_metrics_and_latency(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    index = BM25Index(dataset.corpus)
    result = run_benchmark(dataset, index.search, k=2)
    assert result["n_queries"] == 2
    assert result["k"] == 2
    assert result["metrics"]["recall@2"] == pytest.approx(1.0)
    assert result["metrics"]["ndcg@2"] == pytest.approx((1.0 + 1.0 / math.log2(3)) / 2.0)
    assert result["metrics"]["mrr"] == pytest.approx(0.75)
    assert result["latency_ms"]["median"] >= 0.0
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["median"]


def test_percentile_uses_nearest_rank(tiny_dataset_dir, monkeypatch):
    dataset = load_beir(tiny_dataset_dir)
    values = iter([0.0, 0.001, 1.0, 1.100])
    monkeypatch.setattr(benchmark_module.time, "perf_counter", lambda: next(values))
    result = run_benchmark(dataset, lambda query, k: [], k=2)
    assert result["latency_ms"]["median"] == pytest.approx(50.5)
    assert result["latency_ms"]["p95"] == pytest.approx(100.0)
    assert result["metrics"]["recall@2"] == 0.0
    assert result["metrics"]["mrr"] == 0.0
    assert benchmark_module._p95([1.0, 2.0, 3.0, 100.0]) == 100.0
    assert benchmark_module._p95(list(range(1, 101))) == 95
    assert benchmark_module._p95(list(range(1, 21))) == 19
    with pytest.raises(ValueError, match="must not be empty"):
        benchmark_module._p95([])


def test_short_result_lists_are_scored_as_returned(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    result = run_benchmark(dataset, lambda query, k: [("d1", 1.0)], k=2)
    assert result["metrics"]["recall@2"] == pytest.approx(0.25)
    assert result["metrics"]["mrr"] == pytest.approx(0.5)


def test_results_beyond_k_are_ignored():
    dataset = Dataset(corpus={"a": "a", "b": "b", "c": "c"}, queries={"q": "test"}, qrels={"q": {"c": 1}})
    result = run_benchmark(dataset, lambda query, k: [("a", 3.0), ("b", 2.0), ("c", 1.0)], k=2)
    assert result["metrics"]["recall@2"] == 0.0
    assert result["metrics"]["ndcg@2"] == 0.0
    assert result["metrics"]["mrr"] == 0.0


def test_generator_search_results_are_materialized(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    hits = {"apple": [("d1", 1.0), ("d2", 1.0)], "banana": [("d1", 1.0), ("d3", 1.0)]}
    result = run_benchmark(dataset, lambda query, k: (item for item in hits[query]), k=2)
    assert result["metrics"]["recall@2"] == pytest.approx(1.0)
    assert result["metrics"]["mrr"] == pytest.approx(0.75)


def test_search_generator_is_consumed_only_to_k(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)

    def search(query, k):
        yield ("d1", 1.0)
        yield ("d2", 1.0)
        raise RuntimeError("should not consume past k")

    result = run_benchmark(dataset, search, k=1)
    assert result["metrics"]["recall@1"] == pytest.approx(0.25)
    assert result["metrics"]["mrr"] == pytest.approx(0.5)


def test_only_first_k_results_are_validated():
    dataset = Dataset(corpus={"a": "a", "b": "b"}, queries={"q": "q"}, qrels={"q": {"a": 1}})
    result = run_benchmark(dataset, lambda query, k: [("a", 1.0), ("b", 1.0), ("bad",)], k=2)
    assert result["metrics"]["recall@2"] == 1.0


def test_run_benchmark_validation(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    search = BM25Index(dataset.corpus).search
    with pytest.raises(ValueError, match="positive"):
        run_benchmark(dataset, search, k=0)
    with pytest.raises(TypeError, match="integer"):
        run_benchmark(dataset, search, k=True)
    with pytest.raises(TypeError, match="callable"):
        run_benchmark(dataset, "not callable", k=2)


def test_run_benchmark_checks_search_results(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    with pytest.raises(ValueError, match="pairs"):
        run_benchmark(dataset, lambda query, k: [("d1",)], k=2)
    with pytest.raises(ValueError, match="pairs"):
        run_benchmark(dataset, lambda query, k: ["d1"], k=2)
    with pytest.raises(ValueError, match="string document ids"):
        run_benchmark(dataset, lambda query, k: [(1, 1.0)], k=2)
    for bad_score in (None, "1", float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite number"):
            run_benchmark(dataset, lambda query, k: [("d1", bad_score)], k=2)
    with pytest.raises(ValueError, match="unknown document id"):
        run_benchmark(dataset, lambda query, k: [("missing", 1.0)], k=2)
    with pytest.raises(ValueError, match="duplicate"):
        run_benchmark(dataset, lambda query, k: [("d1", 1.0), ("d1", 0.5)], k=2)


def test_run_benchmark_rejects_empty_positive_qrels():
    dataset = Dataset(corpus={"d1": "alpha"}, queries={"q1": "alpha"}, qrels={"q1": {"d1": 0}})
    with pytest.raises(ValueError, match="positive relevance"):
        run_benchmark(dataset, lambda query, k: [("d1", 1.0)])


def test_run_benchmark_validates_qrels_against_grades_and_corpus():
    bad_grade = Dataset(
        corpus={"d1": "alpha"},
        queries={"q1": "alpha"},
        qrels={"q1": {"d1": 1, "d2": -5}},
    )
    with pytest.raises(ValueError, match="non-negative"):
        run_benchmark(bad_grade, lambda query, k: [("d1", 1.0)])
    unknown_doc = Dataset(
        corpus={"d1": "alpha"},
        queries={"q1": "alpha"},
        qrels={"q1": {"d1": 1, "d2": 1}},
    )
    with pytest.raises(ValueError, match="missing from dataset corpus"):
        run_benchmark(unknown_doc, lambda query, k: [("d1", 1.0)])


def test_run_benchmark_rejects_missing_query_text():
    dataset = Dataset(corpus={"d1": "alpha"}, queries={}, qrels={"q1": {"d1": 1}})
    with pytest.raises(ValueError, match="missing from dataset queries"):
        run_benchmark(dataset, lambda query, k: [("d1", 1.0)])


def test_run_benchmark_rejects_unknown_query_with_zero_grade():
    dataset = Dataset(corpus={"d1": "alpha"}, queries={}, qrels={"q1": {"d1": 0}})
    with pytest.raises(ValueError, match="missing from dataset queries"):
        run_benchmark(dataset, lambda query, k: [])
