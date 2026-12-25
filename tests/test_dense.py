import json
import math

import pytest

from retrievalbench import DenseIndex, Dataset, run_benchmark
from retrievalbench.dense import load_embeddings


def write_embeddings(path, records):
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_search_orders_by_cosine_similarity():
    index = DenseIndex({"d1": [1.0, 0.0], "d2": [0.0, 1.0], "d3": [-1.0, 0.0]})
    results = index.search([2.0, 0.0], k=3)
    assert [doc_id for doc_id, _ in results] == ["d1", "d2", "d3"]
    scores = {doc_id: score for doc_id, score in results}
    assert scores["d1"] == pytest.approx(1.0)
    assert scores["d2"] == pytest.approx(0.0)
    assert scores["d3"] == pytest.approx(-1.0)


def test_scores_are_scale_invariant():
    index = DenseIndex({"d1": [3.0, 4.0], "d2": [-4.0, 3.0]})
    assert index.search([10.0, 0.0], k=2)[0] == pytest.approx(("d1", 0.6))


def test_ties_break_by_document_id():
    index = DenseIndex({"d_b": [1.0, 0.0], "d_a": [1.0, 0.0]})
    assert [doc_id for doc_id, _ in index.search([1.0, 0.0], k=2)] == ["d_a", "d_b"]


def test_search_truncates_to_k():
    index = DenseIndex({"d1": [1.0, 0.0], "d2": [0.8, 0.2], "d3": [0.5, 0.5]})
    assert len(index.search([1.0, 0.0], k=2)) == 2


def test_zero_document_vector_scores_zero():
    index = DenseIndex({"d_zero": [0.0, 0.0], "d_one": [1.0, 0.0]})
    results = index.search([1.0, 0.0], k=2)
    assert results[0] == pytest.approx(("d_one", 1.0))
    assert results[1] == pytest.approx(("d_zero", 0.0))


def test_zero_query_vector_returns_no_results():
    index = DenseIndex({"d1": [1.0, 0.0]})
    assert index.search([0.0, 0.0], k=5) == []


def test_invalid_index_input_is_rejected():
    with pytest.raises(TypeError):
        DenseIndex([])
    with pytest.raises(ValueError):
        DenseIndex({})
    with pytest.raises(ValueError):
        DenseIndex({"": [1.0]})
    with pytest.raises(ValueError):
        DenseIndex({1: [1.0]})
    with pytest.raises(ValueError):
        DenseIndex({"d1": []})
    with pytest.raises(TypeError):
        DenseIndex({"d1": "12"})
    with pytest.raises(TypeError):
        DenseIndex({"d1": [True]})
    with pytest.raises(TypeError):
        DenseIndex({"d1": ["1"]})
    with pytest.raises(ValueError):
        DenseIndex({"d1": [math.nan]})
    with pytest.raises(ValueError):
        DenseIndex({"d1": [math.inf]})
    with pytest.raises(ValueError):
        DenseIndex({"d1": [1.0], "d2": [1.0, 2.0]})


def test_invalid_search_input_is_rejected():
    index = DenseIndex({"d1": [1.0, 0.0]})
    with pytest.raises(TypeError):
        index.search([1.0, 0.0], k=True)
    with pytest.raises(ValueError):
        index.search([1.0, 0.0], k=0)
    with pytest.raises(TypeError):
        index.search("12")
    with pytest.raises(ValueError):
        index.search([])
    with pytest.raises(ValueError):
        index.search([1.0])
    with pytest.raises(ValueError):
        index.search([math.nan, 0.0])


def test_load_embeddings_reads_jsonl(tmp_path):
    path = tmp_path / "vectors.jsonl"
    path.write_text(
        json.dumps({"_id": "d1", "vector": [1, 0.5], "extra": "ignored"})
        + "\n\n"
        + json.dumps({"_id": "d2", "vector": [-1.0, 2.0]})
        + "\n",
        encoding="utf-8",
    )
    assert load_embeddings(path) == {"d1": (1.0, 0.5), "d2": (-1.0, 2.0)}


@pytest.mark.parametrize(
    "content, message",
    [
        ("not json\n", "invalid JSON"),
        ("[1]\n", "expected a JSON object"),
        ('{"vector": [1.0]}\n', "_id"),
        ('{"_id": " d1", "vector": [1.0]}\n', "surrounding whitespace"),
        ('{"_id": "d1"}\n', "missing vector"),
        ('{"_id": "d1", "vector": []}\n', "must not be empty"),
        ('{"_id": "d1", "vector": [NaN]}\n', "must be finite"),
        (
            '{"_id": "d1", "vector": [1.0]}\n{"_id": "d1", "vector": [2.0]}\n',
            "duplicate id",
        ),
        (
            '{"_id": "d1", "vector": [1.0]}\n{"_id": "d2", "vector": [1.0, 2.0]}\n',
            "dimension 2, expected 1",
        ),
        ("\n", "embeddings are empty"),
    ],
)
def test_load_embeddings_rejects_bad_files(tmp_path, content, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_embeddings(path)


def test_benchmark_with_dense_search():
    dataset = Dataset(
        corpus={"d1": "a", "d2": "b", "d3": "c"},
        queries={"q1": "first", "q2": "second"},
        qrels={"q1": {"d1": 1}, "q2": {"d3": 1}},
    )
    index = DenseIndex({"d1": [1.0, 0.0], "d2": [0.0, 1.0], "d3": [-1.0, 0.0]})
    query_vectors = {"first": [1.0, 0.0], "second": [-1.0, 0.0]}
    result = run_benchmark(dataset, lambda query, k: index.search(query_vectors[query], k), k=2)
    assert result["metrics"]["recall@2"] == 1.0
    assert result["metrics"]["ndcg@2"] == 1.0
    assert result["metrics"]["mrr"] == 1.0
