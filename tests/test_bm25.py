import math

import pytest

from retrievalbench.bm25 import BM25Index, tokenize


def test_tokenize_lowercases_and_splits_punctuation():
    assert tokenize("Hello, WORLD! café 42_x") == ["hello", "world", "café", "42", "x"]
    assert tokenize("") == []
    with pytest.raises(TypeError, match="string"):
        tokenize(None)


def test_search_ranks_shorter_matching_document_first():
    corpus = {
        "d1": "the quick brown fox jumps over the lazy dog",
        "d2": "quick brown fox",
        "d3": "lazy dog sleeps",
    }
    index = BM25Index(corpus, k1=1.5, b=0.75)
    results = index.search("quick fox", k=10)
    assert [doc_id for doc_id, _ in results] == ["d2", "d1"]
    idf = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))
    expected_d1 = 2 * idf * 2.5 / (1.0 + 1.5 * (0.25 + 0.75 * 9 / 5))
    expected_d2 = 2 * idf * 2.5 / (1.0 + 1.5 * (0.25 + 0.75 * 3 / 5))
    assert results[0][1] == pytest.approx(expected_d2)
    assert results[1][1] == pytest.approx(expected_d1)


def test_ties_break_by_document_id_and_b_disables_length_norm():
    corpus = {"d2": "alpha", "d1": "alpha beta beta"}
    default_index = BM25Index(corpus)
    assert [doc_id for doc_id, _ in default_index.search("alpha")] == ["d2", "d1"]
    no_norm_index = BM25Index(corpus, b=0.0)
    scores = dict(no_norm_index.search("alpha"))
    assert scores["d1"] == pytest.approx(scores["d2"])
    assert [doc_id for doc_id, _ in no_norm_index.search("alpha")] == ["d1", "d2"]


def test_query_term_frequency_and_tf_saturation():
    corpus = {"d1": "alpha alpha alpha beta", "d2": "alpha beta beta beta"}
    index = BM25Index(corpus, k1=1.5, b=0.0)
    idf_alpha = math.log(1.0 + (2 - 2 + 0.5) / (2 + 0.5))
    index_beta = BM25Index(corpus, k1=0.0, b=0.0)
    results = dict(index_beta.search("alpha", k=2))
    assert results["d1"] == pytest.approx(idf_alpha)
    assert results["d2"] == pytest.approx(idf_alpha)
    repeated = dict(index.search("alpha alpha", k=2))
    single = dict(index.search("alpha", k=2))
    assert repeated["d1"] == pytest.approx(2 * single["d1"])


def test_common_term_has_positive_idf():
    index = BM25Index({"a": "term", "b": "term", "c": "term"})
    results = index.search("term", k=3)
    assert [doc_id for doc_id, _ in results] == ["a", "b", "c"]
    assert all(score > 0 for _, score in results)


def test_k_limits_results_and_insertion_order_does_not_matter():
    a = BM25Index({"d2": "x", "d1": "x", "d3": "x"})
    b = BM25Index({"d3": "x", "d1": "x", "d2": "x"})
    assert a.search("x", k=2) == b.search("x", k=2)
    assert [doc_id for doc_id, _ in a.search("x", k=2)] == ["d1", "d2"]
    assert a.search("x", k=10) == a.search("x", k=3)


def test_empty_or_unknown_queries_return_nothing():
    index = BM25Index({"d1": "alpha"})
    assert index.search("") == []
    assert index.search("  !!! ") == []
    assert index.search("missing") == []


def test_all_empty_documents_return_nothing():
    index = BM25Index({"d1": "!!", "d2": ""})
    assert index.search("anything") == []


def test_search_parameter_validation():
    index = BM25Index({"d1": "alpha"})
    with pytest.raises(ValueError, match="positive"):
        index.search("alpha", k=0)
    with pytest.raises(TypeError, match="integer"):
        index.search("alpha", k=1.5)
    with pytest.raises(TypeError, match="string"):
        index.search(None, k=1)


def test_constructor_validation():
    with pytest.raises(TypeError, match="mapping"):
        BM25Index(["alpha"])
    with pytest.raises(ValueError, match="at least one document"):
        BM25Index({})
    with pytest.raises(ValueError, match="non-empty strings"):
        BM25Index({"": "alpha"})
    with pytest.raises(TypeError, match="text"):
        BM25Index({"d1": 123})
    with pytest.raises(ValueError, match="non-negative"):
        BM25Index({"d1": "alpha"}, k1=-0.1)
    with pytest.raises(ValueError, match="at most 100"):
        BM25Index({"d1": "alpha"}, k1=101)
    with pytest.raises(ValueError, match="finite"):
        BM25Index({"d1": "alpha"}, k1=float("nan"))
    with pytest.raises(ValueError, match="between 0 and 1"):
        BM25Index({"d1": "alpha"}, b=1.1)
    with pytest.raises(TypeError, match="real number"):
        BM25Index({"d1": "alpha"}, b=True)
