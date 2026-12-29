import pytest

from retrievalbench.data import Dataset, load_beir


def test_load_beir_reads_corpus_queries_and_qrels(tmp_path, write_dataset):
    root = write_dataset(
        tmp_path / "ds",
        corpus=[
            {"_id": "d1", "title": "Fox", "text": "quick brown fox"},
            {"_id": "d2", "text": "lazy dog"},
            {"_id": "d3", "title": "Empty title doc", "text": ""},
        ],
        queries=[{"_id": "q1", "text": "fox"}, {"_id": "q2", "text": "dog"}],
        qrels_rows=[("q1", "d1", 2), ("q2", "d2", 1), ("q2", "d3", 0)],
    )
    dataset = load_beir(root)
    assert isinstance(dataset, Dataset)
    assert dataset.corpus == {
        "d1": "Fox quick brown fox",
        "d2": "lazy dog",
        "d3": "Empty title doc",
    }
    assert dataset.queries == {"q1": "fox", "q2": "dog"}
    assert dataset.qrels == {"q1": {"d1": 2}, "q2": {"d2": 1, "d3": 0}}


def test_load_beir_accepts_string_path_and_blank_jsonl_lines(tmp_path, write_dataset):
    root = write_dataset(
        tmp_path / "ds",
        corpus=[{"_id": "d1", "text": "alpha"}],
        queries=[{"_id": "q1", "text": "alpha"}],
        qrels_rows=[("q1", "d1", 1)],
    )
    (root / "corpus.jsonl").write_text(
        '\n{"_id": "d1", "text": "alpha"}\n\n', encoding="utf-8"
    )
    dataset = load_beir(str(root))
    assert dataset.corpus["d1"] == "alpha"


def test_missing_files_raise_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="corpus.jsonl"):
        load_beir(tmp_path)


def _base_dataset(root, write_dataset):
    return write_dataset(
        root,
        corpus=[{"_id": "d1", "text": "alpha"}],
        queries=[{"_id": "q1", "text": "alpha"}],
        qrels_rows=[("q1", "d1", 1)],
    )


@pytest.mark.parametrize(
    "content,message",
    [
        ('{"_id": "d1", "text": "alpha"}\n{bad json\n', "invalid JSON"),
        ('["not", "an", "object"]\n', "JSON object"),
        ('{"text": "alpha"}\n', "_id must be"),
        ('{"_id": "d1 ", "text": "alpha"}\n', "surrounding whitespace"),
        ('{"_id": "d1", "text": 5}\n', "text must be a string"),
        ('{"_id": "d1", "title": 5, "text": "alpha"}\n', "title must be"),
        ('{"_id": "d1", "title": null, "text": "alpha"}\n', "title must be"),
        ('{"_id": "d1", "title": " ", "text": " "}\n', "no title or text"),
        ('{"_id": "d1", "text": "alpha"}\n{"_id": "d1", "text": "beta"}\n', "duplicate"),
        ("", "corpus is empty"),
    ],
)
def test_corpus_validation_errors(tmp_path, write_dataset, content, message):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    (root / "corpus.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_beir(root)


@pytest.mark.parametrize(
    "content,message",
    [
        ('{"_id": "q1", "text": "alpha"}\n{"_id": "q1", "text": "beta"}\n', "duplicate"),
        ('{"_id": "q1", "text": "   "}\n', "non-empty string"),
        ('{"_id": "", "text": "alpha"}\n', "_id must be"),
        ('{"_id": " q1", "text": "alpha"}\n', "surrounding whitespace"),
        ("", "queries are empty"),
    ],
)
def test_query_validation_errors(tmp_path, write_dataset, content, message):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    (root / "queries.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_beir(root)


@pytest.mark.parametrize(
    "content,message",
    [
        ("query-id\tcorpus-id\nq1\td1\n", "expected header"),
        ("query-id\tcorpus-id\tscore\nq1\td1\n", "3 tab-separated columns"),
        ("query-id\tcorpus-id\tscore\nq1\td1\t1\textra\n", "3 tab-separated columns"),
        ("query-id\tcorpus-id\tscore\n q1\td1\t1\n", "surrounding whitespace"),
        ("query-id\tcorpus-id\tscore\nq1\td1 \t1\n", "surrounding whitespace"),
        ("query-id\tcorpus-id\tscore\nq9\td1\t1\n", "unknown query id"),
        ("query-id\tcorpus-id\tscore\nq1\td9\t1\n", "unknown document id"),
        ("query-id\tcorpus-id\tscore\nq1\td1\thi\n", "integer"),
        ("query-id\tcorpus-id\tscore\nq1\td1\t-1\n", "non-negative"),
        ("query-id\tcorpus-id\tscore\nq1\td1\t101\n", "at most 100"),
        ("query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td1\t2\n", "duplicate judgement"),
        ("", "header row"),
        ("query-id\tcorpus-id\tscore\n", "no judgements"),
    ],
)
def test_qrels_validation_errors(tmp_path, write_dataset, content, message):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    qrels_path = root / "qrels" / "test.tsv"
    qrels_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_beir(root)


def test_qrels_header_whitespace_is_accepted(tmp_path, write_dataset):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    (root / "qrels" / "test.tsv").write_text(
        "query-id \tcorpus-id\tscore \nq1\td1\t1\n\n", encoding="utf-8"
    )
    dataset = load_beir(root)
    assert dataset.qrels == {"q1": {"d1": 1}}


def test_qrels_oversized_field_raises_value_error(tmp_path, write_dataset):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\t" + "d" * 200_000 + "\t1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invalid TSV"):
        load_beir(root)


def test_load_beir_reads_requested_split(tmp_path, write_dataset):
    root = write_dataset(
        tmp_path / "ds",
        corpus=[{"_id": "d1", "text": "alpha"}, {"_id": "d2", "text": "beta"}],
        queries=[{"_id": "q1", "text": "alpha"}],
        qrels_rows=[("q1", "d1", 1)],
    )
    (root / "qrels" / "dev.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td2\t1\n", encoding="utf-8"
    )
    assert load_beir(root).qrels == {"q1": {"d1": 1}}
    assert load_beir(root, split="dev").qrels == {"q1": {"d2": 1}}


def test_load_beir_missing_split_raises_file_not_found(tmp_path, write_dataset):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    with pytest.raises(FileNotFoundError, match="dev.tsv"):
        load_beir(root, split="dev")


@pytest.mark.parametrize("split", ["", ".", "..", "dev/test", "dev\\test", 5])
def test_load_beir_rejects_invalid_split(tmp_path, write_dataset, split):
    root = _base_dataset(tmp_path / "ds", write_dataset)
    with pytest.raises(ValueError, match="plain file name"):
        load_beir(root, split=split)
