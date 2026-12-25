import pytest

from retrievalbench import (
    BM25Index,
    TfidfIndex,
    fused_search,
    load_beir,
    reciprocal_rank_fusion,
    run_benchmark,
)


def test_rrf_sums_inverse_ranks_and_breaks_ties_by_id():
    results = reciprocal_rank_fusion([["a", "b"], ["c", "b"]], k=3, rrf_k=60)
    assert [doc_id for doc_id, _ in results] == ["b", "a", "c"]
    scores = dict(results)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 62)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 61)


def test_rrf_truncates_to_k_and_accepts_zero_rrf_k():
    rankings = [["a", "b"], ["b"]]
    assert [doc_id for doc_id, _ in reciprocal_rank_fusion(rankings, k=1)] == ["b"]
    results = reciprocal_rank_fusion(rankings, k=2, rrf_k=0)
    assert [doc_id for doc_id, _ in results] == ["b", "a"]
    assert dict(results)["b"] == pytest.approx(1 / 2 + 1)


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_validation():
    with pytest.raises(TypeError, match="sequence"):
        reciprocal_rank_fusion("abc")
    with pytest.raises(TypeError, match="sequence"):
        reciprocal_rank_fusion(["abc"])
    with pytest.raises(TypeError, match="document ids"):
        reciprocal_rank_fusion([[1]])
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion([["a", "a"]])
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([["a"]], k=0)
    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([["a"]], rrf_k=-1)
    with pytest.raises(TypeError, match="integer"):
        reciprocal_rank_fusion([["a"]], rrf_k=1.5)
    with pytest.raises(TypeError, match="integer"):
        reciprocal_rank_fusion([["a"]], rrf_k=True)


def test_fused_search_requests_depth_and_fuses():
    calls = []

    def first(query, depth):
        calls.append(("first", query, depth))
        return [("a", 3.0), ("b", 2.0), ("c", 1.0)]

    def second(query, depth):
        calls.append(("second", query, depth))
        return [("c", 5.0), ("b", 4.0)]

    search = fused_search([first, second], depth=5, rrf_k=10)
    results = search("q", k=2)
    assert calls == [("first", "q", 5), ("second", "q", 5)]
    assert [doc_id for doc_id, _ in results] == ["c", "b"]
    scores = dict(results)
    assert scores["b"] == pytest.approx(1 / 12 + 1 / 12)
    assert scores["c"] == pytest.approx(1 / 11 + 1 / 13)


def test_fused_search_uses_k_when_larger_than_depth():
    seen = []

    def retriever(query, k):
        seen.append(k)
        return []

    assert fused_search([retriever], depth=5)("q", k=9) == []
    assert seen == [9]


def test_fused_search_consumes_generators_only_to_candidate_depth():
    def retriever(query, depth):
        yield ("d1", 1.0)
        yield ("d2", 1.0)
        raise RuntimeError("should not consume past depth")

    results = fused_search([retriever], depth=2)("q", k=1)
    assert [doc_id for doc_id, _ in results] == ["d1"]


def test_fused_search_validates_retriever_output():
    search = fused_search([lambda query, k: [("d1",)]], depth=5)
    with pytest.raises(ValueError, match="pairs"):
        search("q", k=1)
    search = fused_search([lambda query, k: [("d1", float("nan"))]], depth=5)
    with pytest.raises(ValueError, match="finite number"):
        search("q", k=1)
    search = fused_search([lambda query, k: [("d1", 1.0), ("d1", 0.5)]], depth=5)
    with pytest.raises(ValueError, match="duplicate"):
        search("q", k=1)


def test_fused_search_validation():
    retriever = lambda query, k: []
    with pytest.raises(TypeError, match="sequence"):
        fused_search("not a sequence")
    with pytest.raises(ValueError, match="at least one"):
        fused_search([])
    with pytest.raises(TypeError, match="callable"):
        fused_search([retriever, "nope"])
    with pytest.raises(ValueError, match="positive"):
        fused_search([retriever], depth=0)
    with pytest.raises(TypeError, match="integer"):
        fused_search([retriever], depth=True)
    with pytest.raises(ValueError, match="non-negative"):
        fused_search([retriever], rrf_k=-1)
    search = fused_search([retriever])
    with pytest.raises(ValueError, match="positive"):
        search("q", k=0)


def test_hybrid_runs_through_benchmark(tiny_dataset_dir):
    dataset = load_beir(tiny_dataset_dir)
    bm25 = BM25Index(dataset.corpus)
    tfidf = TfidfIndex(dataset.corpus)
    hybrid = fused_search([bm25.search, tfidf.search])
    result = run_benchmark(dataset, hybrid, k=2)
    assert result["n_queries"] == 2
    assert result["metrics"]["recall@2"] == pytest.approx(1.0)
    assert result["metrics"]["mrr"] == pytest.approx(0.75)
