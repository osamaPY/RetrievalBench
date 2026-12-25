import json

import pytest


@pytest.fixture
def write_dataset():
    def write(root, corpus, queries, qrels_rows):
        root.mkdir(parents=True, exist_ok=True)
        corpus_lines = [json.dumps(record) for record in corpus]
        query_lines = [json.dumps(record) for record in queries]
        (root / "corpus.jsonl").write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")
        (root / "queries.jsonl").write_text("\n".join(query_lines) + "\n", encoding="utf-8")
        qrels_dir = root / "qrels"
        qrels_dir.mkdir(exist_ok=True)
        lines = ["query-id\tcorpus-id\tscore"]
        lines.extend("\t".join(str(value) for value in row) for row in qrels_rows)
        (qrels_dir / "test.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return root

    return write


@pytest.fixture
def tiny_dataset_dir(tmp_path, write_dataset):
    return write_dataset(
        tmp_path / "tiny",
        corpus=[
            {"_id": "d1", "text": "apple banana"},
            {"_id": "d2", "text": "apple orange"},
            {"_id": "d3", "text": "banana orange"},
            {"_id": "d4", "text": "grape"},
        ],
        queries=[
            {"_id": "q1", "text": "apple"},
            {"_id": "q2", "text": "banana"},
            {"_id": "q3", "text": "grape"},
            {"_id": "q4", "text": "unjudged"},
        ],
        qrels_rows=[
            ("q1", "d1", 1),
            ("q1", "d2", 1),
            ("q2", "d3", 1),
            ("q3", "d4", 0),
        ],
    )
