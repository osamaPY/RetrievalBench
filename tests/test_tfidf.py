import math

import pytest

from retrievalbench import TfidfIndex


def test_manual_cosine_similarity_scores():
    corpus = {
        "d1": "alpha beta",
        "d2": "alpha alpha gamma",
        "d3": "beta gamma gamma",
    }
    results = TfidfIndex(corpus).search("alpha beta", k=3)
    assert [doc_id for doc_id, _ in results] == ["d1", "d2", "d3"]
    assert results[0][1] == pytest.approx(1.0)
    assert results[1][1] == pytest.approx(2.0 / math.sqrt(10.0))
    assert results[2][1] == pytest.approx(1.0 / math.sqrt(10.0))


def test_idf_downweights_terms_that_appear_in_every_document():
    corpus = {"d1": "common rare", "d2": "common", "d3": "common"}
    index = TfidfIndex(corpus)
    rare_idf = math.log(4 / 2) + 1.0
    assert index.search("rare", k=3)[0][0] == "d1"
    assert index.search("rare", k=3)[0][1] == pytest.approx(
        rare_idf / math.sqrt(1.0 + rare_idf**2)
    )
    results = dict(index.search("common", k=3))
    assert results["d2"] == pytest.approx(1.0)
    assert results["d3"] == pytest.approx(1.0)
    assert results["d1"] == pytest.approx(1.0 / math.sqrt(1.0 + rare_idf**2))
    assert [doc_id for doc_id, _ in index.search("common", k=3)] == ["d2", "d3", "d1"]


def test_repeated_terms_do_not_change_normalized_scores():
    index = TfidfIndex({"d1": "alpha beta", "d2": "alpha alpha beta"})
    assert index.search("alpha", k=2) == index.search("alpha alpha", k=2)
    results = index.search("alpha", k=2)
    assert [doc_id for doc_id, _ in results] == ["d2", "d1"]
    assert results[0][1] == pytest.approx(2.0 / math.sqrt(5.0))
    assert results[1][1] == pytest.approx(1.0 / math.sqrt(2.0))


def test_single_term_repetition_scores_the_same():
    results = TfidfIndex({"d1": "alpha", "d2": "alpha alpha"}).search("alpha", k=2)
    assert [doc_id for doc_id, _ in results] == ["d1", "d2"]
    assert all(score == pytest.approx(1.0) for _, score in results)


def test_unknown_terms_and_empty_documents_are_ignored():
    index = TfidfIndex({"d1": "alpha", "d2": "beta", "d3": "!!"})
    assert index.search("gamma") == []
    assert index.search("") == []
    assert index.search("  !!! ") == []
    assert index.search("alpha gamma", k=10) == [("d1", pytest.approx(1.0))]


def test_k_limits_results_and_ties_break_by_document_id():
    a = TfidfIndex({"d2": "x", "d1": "x", "d3": "x"})
    b = TfidfIndex({"d3": "x", "d1": "x", "d2": "x"})
    assert a.search("x", k=2) == b.search("x", k=2)
    assert [doc_id for doc_id, _ in a.search("x", k=2)] == ["d1", "d2"]
    assert a.search("x", k=10) == a.search("x", k=3)


def test_tokenization_matches_bm25():
    index = TfidfIndex({"d1": "Café au lait", "d2": "thé"})
    assert index.search("CAFÉ!") == [("d1", pytest.approx(1.0 / math.sqrt(3.0)))]
    assert index.search("lait café")[0] == ("d1", pytest.approx(2.0 / math.sqrt(6.0)))


def test_constructor_validation():
    with pytest.raises(TypeError, match="mapping"):
        TfidfIndex(["alpha"])
    with pytest.raises(ValueError, match="at least one document"):
        TfidfIndex({})
    with pytest.raises(ValueError, match="non-empty strings"):
        TfidfIndex({"": "alpha"})
    with pytest.raises(TypeError, match="text"):
        TfidfIndex({"d1": 123})


def test_search_parameter_validation():
    index = TfidfIndex({"d1": "alpha"})
    with pytest.raises(ValueError, match="positive"):
        index.search("alpha", k=0)
    with pytest.raises(TypeError, match="integer"):
        index.search("alpha", k=1.5)
    with pytest.raises(TypeError, match="string"):
        index.search(None, k=1)
