import math

import pytest

from retrievalbench import load_beir, query_likelihood_rerank, run_benchmark


def test_rerank_scores_match_dirichlet_query_likelihood():
    corpus = {
        "d1": "apple apple banana",
        "d2": "apple orange orange orange",
        "d3": "banana",
    }
    # Collection totals: 8 tokens, apple 3, orange 3.
    mu = 2.0
    p_apple = 3 / 8
    p_orange = 3 / 8
    expected_d1 = 2 * math.log((2 + mu * p_apple) / (3 + mu)) + math.log(
        (0 + mu * p_orange) / (3 + mu)
    )
    expected_d2 = 2 * math.log((1 + mu * p_apple) / (4 + mu)) + math.log(
        (3 + mu * p_orange) / (4 + mu)
    )
    expected_d3 = 2 * math.log((0 + mu * p_apple) / (1 + mu)) + math.log(
        (0 + mu * p_orange) / (1 + mu)
    )

    def first_stage(query, k):
        return [("d1", 9.0), ("d3", 2.0), ("d2", 1.0)]

    search = query_likelihood_rerank(first_stage, corpus, mu=mu)
    results = search("apple apple orange", k=3)
    assert [doc_id for doc_id, _ in results] == ["d2", "d1", "d3"]
    scores = dict(results)
    assert scores["d1"] == pytest.approx(expected_d1)
    assert scores["d2"] == pytest.approx(expected_d2)
    assert scores["d3"] == pytest.approx(expected_d3)


def test_rerank_breaks_ties_with_first_stage_order():
    corpus = {"d1": "apple", "d2": "apple", "d3": "banana"}

    def first_stage(query, k):
        return [("d2", 4.0), ("d3", 3.0), ("d1", 1.0)]

    results = query_likelihood_rerank(first_stage, corpus)("apple", k=3)
    assert [doc_id for doc_id, _ in results] == ["d2", "d1", "d3"]
    scores = dict(results)
    assert scores["d2"] == pytest.approx(scores["d1"])
    assert scores["d1"] > scores["d3"]


def test_rerank_ignores_query_terms_absent_from_corpus():
    corpus = {"d1": "apple banana", "d2": "banana banana"}

    def first_stage(query, k):
        return [("d1", 2.0), ("d2", 1.0)]

    search = query_likelihood_rerank(first_stage, corpus)
    without_unknown = search("apple", k=2)
    with_unknown = search("apple zzz", k=2)
    assert with_unknown == without_unknown
    only_unknown = search("zzz", k=2)
    assert [doc_id for doc_id, _ in only_unknown] == ["d1", "d2"]
    assert [score for _, score in only_unknown] == [0.0, 0.0]


def test_rerank_handles_empty_documents():
    corpus = {"d1": "apple", "d2": ""}

    def first_stage(query, k):
        return [("d1", 1.0), ("d2", 0.5)]

    results = query_likelihood_rerank(first_stage, corpus)("apple", k=2)
    assert all(math.isfinite(score) for _, score in results)
    assert [doc_id for doc_id, _ in results] == ["d1", "d2"]
    empty = query_likelihood_rerank(first_stage, {"d1": "", "d2": " "})("apple", k=2)
    assert [doc_id for doc_id, _ in empty] == ["d1", "d2"]
    assert [score for _, score in empty] == [0.0, 0.0]


def test_rerank_requests_depth_and_truncates_to_k():
    calls = []

    def first_stage(query, depth):
        calls.append((query, depth))
        return [(f"d{index}", 1.0) for index in range(6)]

    corpus = {f"d{index}": f"apple {index}" for index in range(6)}
    search = query_likelihood_rerank(first_stage, corpus, depth=4)
    results = search("apple", k=2)
    assert calls == [("apple", 4)]
    assert len(results) == 2
    search("apple", k=9)
    assert calls[-1] == ("apple", 9)


def test_rerank_consumes_generator_only_to_candidate_depth():
    corpus = {"d1": "apple", "d2": "apple", "d3": "apple"}

    def first_stage(query, depth):
        yield ("d1", 1.0)
        yield ("d2", 1.0)
        raise RuntimeError("should not consume past depth")

    search = query_likelihood_rerank(first_stage, corpus, depth=2)
    results = search("apple", k=1)
    assert len(results) == 1


def test_rerank_validates_retriever_output():
    corpus = {"d1": "apple"}
    search = query_likelihood_rerank(lambda query, k: [("d1",)], corpus)
    with pytest.raises(ValueError, match="pairs"):
        search("apple", k=1)
    search = query_likelihood_rerank(lambda query, k: [("d1", float("nan"))], corpus)
    with pytest.raises(ValueError, match="finite number"):
        search("apple", k=1)
    search = query_likelihood_rerank(lambda query, k: [("missing", 1.0)], corpus)
    with pytest.raises(ValueError, match="unknown document id"):
        search("apple", k=1)
    search = query_likelihood_rerank(lambda query, k: [("d1", 1.0), ("d1", 0.5)], corpus)
    with pytest.raises(ValueError, match="duplicate"):
        search("apple", k=1)


def test_rerank_validation():
    first_stage = lambda query, k: []

    def search(query, k):
        return []

    with pytest.raises(TypeError, match="callable"):
        query_likelihood_rerank("nope", {"d1": "apple"})
    with pytest.raises(TypeError, match="mapping"):
        query_likelihood_rerank(search, ["d1"])
    with pytest.raises(ValueError, match="at least one document"):
        query_likelihood_rerank(search, {})
    with pytest.raises(TypeError, match="string"):
        query_likelihood_rerank(search, {"d1": 3})
    with pytest.raises(ValueError, match="positive"):
        query_likelihood_rerank(search, {"d1": "apple"}, depth=0)
    with pytest.raises(TypeError, match="integer"):
        query_likelihood_rerank(search, {"d1": "apple"}, depth=True)
    with pytest.raises(ValueError, match="positive"):
        query_likelihood_rerank(search, {"d1": "apple"}, mu=0)
    with pytest.raises(ValueError, match="finite"):
        query_likelihood_rerank(search, {"d1": "apple"}, mu=float("inf"))
    with pytest.raises(TypeError, match="real number"):
        query_likelihood_rerank(search, {"d1": "apple"}, mu=True)
    with pytest.raises(TypeError, match="real number"):
        query_likelihood_rerank(search, {"d1": "apple"}, mu="10")
    wrapped = query_likelihood_rerank(first_stage, {"d1": "apple"})
    with pytest.raises(ValueError, match="positive"):
        wrapped("apple", k=0)


def test_rerank_runs_through_benchmark(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    from retrievalbench import BM25Index

    search = query_likelihood_rerank(BM25Index(dataset.corpus).search, dataset.corpus)
    result = run_benchmark(dataset, search, k=2)
    assert result["n_queries"] == 2
    assert result["metrics"]["recall@2"] == pytest.approx(1.0)
    assert result["metrics"]["mrr"] == pytest.approx(0.75)
