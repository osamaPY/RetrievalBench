import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from retrievalbench import __version__
from retrievalbench.cli import main


def test_benchmark_command_prints_summary(tiny_dataset_dir, capsys):
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--k", "2"])
    assert code == 0
    out = capsys.readouterr().out
    assert f"dataset: {tiny_dataset_dir}" in out
    assert "documents: 4, evaluated queries: 2, k: 2" in out
    assert "recall@2: 1.0000" in out
    assert "ndcg@2: 0.8155" in out
    assert "mrr: 0.7500" in out
    assert "latency ms: median" in out


def test_benchmark_command_writes_json(tiny_dataset_dir, capsys):
    output = tiny_dataset_dir / "result.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--k",
            "2",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["dataset"] == str(tiny_dataset_dir)
    assert payload["version"] == __version__
    assert payload["retriever"] == {"name": "bm25", "k1": 1.5, "b": 0.75}
    assert payload["n_docs"] == 4
    assert payload["n_queries"] == 2
    assert payload["k"] == 2
    assert payload["metrics"]["mrr"] == pytest.approx(0.75)
    assert payload["latency_ms"]["p95"] >= payload["latency_ms"]["median"] >= 0.0
    assert f"wrote {output}" in capsys.readouterr().out


def test_package_version_matches_pyproject():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert match.group(1) == __version__


def test_non_default_bm25_parameters_change_result(tmp_path, write_dataset, capsys):
    root = write_dataset(
        tmp_path / "tuning",
        corpus=[
            {"_id": "d1", "text": "alpha beta beta beta beta"},
            {"_id": "d2", "text": "alpha alpha beta"},
        ],
        queries=[{"_id": "q1", "text": "alpha"}],
        qrels_rows=[("q1", "d2", 1)],
    )
    assert main(["benchmark", "--dataset", str(root), "--k", "1"]) == 0
    assert "recall@1: 1.0000" in capsys.readouterr().out
    output = tmp_path / "tuned.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(root),
            "--k",
            "1",
            "--k1",
            "0",
            "--b",
            "0",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    capsys.readouterr()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["retriever"] == {"name": "bm25", "k1": 0.0, "b": 0.0}
    assert payload["metrics"]["recall@1"] == 0.0
    assert payload["metrics"]["mrr"] == 0.0


def test_json_path_cannot_overwrite_dataset(tiny_dataset_dir, capsys):
    corpus_path = tiny_dataset_dir / "corpus.jsonl"
    original = corpus_path.read_bytes()
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--json", str(corpus_path)])
    assert code == 1
    assert "must not overwrite" in capsys.readouterr().err
    assert corpus_path.read_bytes() == original


def test_json_path_cannot_overwrite_hardlink(tiny_dataset_dir, tmp_path, capsys):
    corpus_path = tiny_dataset_dir / "corpus.jsonl"
    hardlink = tmp_path / "alias.jsonl"
    os.link(corpus_path, hardlink)
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--json", str(hardlink)])
    assert code == 1
    assert "must not overwrite" in capsys.readouterr().err


def test_benchmark_command_reports_errors(tiny_dataset_dir, tmp_path, capsys):
    code = main(["benchmark", "--dataset", str(tmp_path / "missing")])
    assert code == 1
    assert "error:" in capsys.readouterr().err
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--k", "0"])
    assert code == 1
    assert "positive" in capsys.readouterr().err
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--b", "2"])
    assert code == 1
    assert "between 0 and 1" in capsys.readouterr().err
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--split", "../dev"])
    assert code == 1
    assert "plain file name" in capsys.readouterr().err


def test_tfidf_retriever_json(tiny_dataset_dir, capsys):
    output = tiny_dataset_dir / "tfidf.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "tfidf",
            "--k",
            "2",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    assert "ndcg@2: 0.8155" in capsys.readouterr().out
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["retriever"] == {"name": "tfidf"}
    assert payload["metrics"]["mrr"] == pytest.approx(0.75)


def test_hybrid_retriever_json(tiny_dataset_dir, capsys):
    output = tiny_dataset_dir / "hybrid.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "hybrid",
            "--k",
            "2",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    capsys.readouterr()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["retriever"] == {
        "name": "hybrid",
        "components": ["bm25", "tfidf"],
        "k1": 1.5,
        "b": 0.75,
        "rrf_k": 60,
        "depth": 100,
    }
    assert payload["metrics"]["recall@2"] == pytest.approx(1.0)
    assert payload["metrics"]["mrr"] == pytest.approx(0.75)


def test_unknown_retriever_is_rejected(tiny_dataset_dir, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["benchmark", "--dataset", str(tiny_dataset_dir), "--retriever", "ann"])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def write_vectors(path, vectors):
    lines = [
        json.dumps({"_id": doc_id, "vector": vector}) for doc_id, vector in vectors.items()
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def tiny_dense_vectors(tmp_path):
    corpus = write_vectors(
        tmp_path / "corpus_vectors.jsonl",
        {"d1": [1.0, 0.0], "d2": [1.0, 0.0], "d3": [0.0, 1.0], "d4": [0.0, 1.0]},
    )
    queries = write_vectors(
        tmp_path / "query_vectors.jsonl",
        {"q1": [1.0, 0.0], "q2": [0.0, 1.0], "q3": [0.0, 1.0], "q4": [0.0, 1.0]},
    )
    return corpus, queries


def test_dense_retriever_json(tmp_path, tiny_dataset_dir, capsys):
    corpus_vectors, query_vectors = tiny_dense_vectors(tmp_path)
    output = tmp_path / "dense.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "dense",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
            "--k",
            "2",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "recall@2: 1.0000" in out
    assert "mrr: 1.0000" in out
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["retriever"] == {
        "name": "dense",
        "dimension": 2,
        "corpus_embeddings": str(corpus_vectors),
        "query_embeddings": str(query_vectors),
    }
    assert payload["metrics"]["recall@2"] == pytest.approx(1.0)
    assert payload["metrics"]["mrr"] == pytest.approx(1.0)


def test_dense_requires_embedding_flags(tiny_dataset_dir, capsys):
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--retriever", "dense"])
    assert code == 1
    assert "requires --corpus-embeddings and --query-embeddings" in capsys.readouterr().err
    code = main(["benchmark", "--dataset", str(tiny_dataset_dir), "--retriever", "ivf"])
    assert code == 1
    assert "requires --corpus-embeddings and --query-embeddings" in capsys.readouterr().err
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--corpus-embeddings",
            "unused.jsonl",
        ]
    )
    assert code == 1
    assert "require --retriever dense or ivf" in capsys.readouterr().err


def test_ivf_retriever_json(tmp_path, tiny_dataset_dir, capsys):
    corpus_vectors, query_vectors = tiny_dense_vectors(tmp_path)
    output = tmp_path / "ivf.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "ivf",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
            "--nlist",
            "4",
            "--nprobe",
            "2",
            "--k",
            "2",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "recall@2: 1.0000" in out
    assert "mrr: 1.0000" in out
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["retriever"] == {
        "name": "ivf",
        "dimension": 2,
        "nlist": 4,
        "nprobe": 2,
        "corpus_embeddings": str(corpus_vectors),
        "query_embeddings": str(query_vectors),
    }
    assert payload["metrics"]["recall@2"] == pytest.approx(1.0)
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "ivf",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
            "--nlist",
            "2",
            "--nprobe",
            "3",
        ]
    )
    assert code == 1
    assert "nprobe must not be greater than nlist" in capsys.readouterr().err


def test_dense_rejects_mismatched_embedding_ids(tmp_path, tiny_dataset_dir, capsys):
    corpus_vectors = write_vectors(
        tmp_path / "corpus_vectors.jsonl",
        {"d1": [1.0, 0.0], "d2": [1.0, 0.0], "d3": [0.0, 1.0]},
    )
    query_vectors = write_vectors(
        tmp_path / "query_vectors.jsonl",
        {"q1": [1.0, 0.0], "q2": [0.0, 1.0], "q3": [0.0, 1.0], "q4": [0.0, 1.0], "q9": [1.0, 0.0]},
    )
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "dense",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
        ]
    )
    assert code == 1
    assert "missing ids ['d4']" in capsys.readouterr().err
    corpus_vectors = write_vectors(
        tmp_path / "corpus_vectors.jsonl",
        {"d1": [1.0, 0.0], "d2": [1.0, 0.0], "d3": [0.0, 1.0], "d4": [0.0, 1.0]},
    )
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "dense",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
        ]
    )
    assert code == 1
    assert "unknown ids ['q9']" in capsys.readouterr().err


def test_dense_rejects_conflicting_duplicate_query_text(tmp_path, write_dataset, capsys):
    root = write_dataset(
        tmp_path / "dup_queries",
        corpus=[{"_id": "d1", "text": "alpha"}, {"_id": "d2", "text": "beta"}],
        queries=[{"_id": "q1", "text": "same"}, {"_id": "q2", "text": "same"}],
        qrels_rows=[("q1", "d1", 1), ("q2", "d2", 1)],
    )
    corpus_vectors = write_vectors(
        tmp_path / "corpus_vectors.jsonl", {"d1": [1.0, 0.0], "d2": [0.0, 1.0]}
    )
    query_vectors = write_vectors(
        tmp_path / "query_vectors.jsonl", {"q1": [1.0, 0.0], "q2": [0.0, 1.0]}
    )
    code = main(
        [
            "benchmark",
            "--dataset",
            str(root),
            "--retriever",
            "dense",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
        ]
    )
    assert code == 1
    assert "duplicate query text" in capsys.readouterr().err


def test_json_path_cannot_overwrite_embeddings(tmp_path, tiny_dataset_dir, capsys):
    corpus_vectors, query_vectors = tiny_dense_vectors(tmp_path)
    original = corpus_vectors.read_bytes()
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "dense",
            "--corpus-embeddings",
            str(corpus_vectors),
            "--query-embeddings",
            str(query_vectors),
            "--json",
            str(corpus_vectors),
        ]
    )
    assert code == 1
    assert "must not overwrite" in capsys.readouterr().err
    assert corpus_vectors.read_bytes() == original


def test_lm_rerank_json(tiny_dataset_dir, capsys):
    output = tiny_dataset_dir / "rerank.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--retriever",
            "hybrid",
            "--rerank",
            "lm",
            "--mu",
            "500",
            "--k",
            "2",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    assert "ndcg@2: 0.8155" in capsys.readouterr().out
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["retriever"] == {
        "name": "hybrid",
        "components": ["bm25", "tfidf"],
        "k1": 1.5,
        "b": 0.75,
        "rrf_k": 60,
        "depth": 100,
        "rerank": {"name": "lm", "mu": 500.0, "depth": 100},
    }
    assert payload["metrics"]["recall@2"] == pytest.approx(1.0)


def test_lm_rerank_rejects_non_positive_mu(tiny_dataset_dir, capsys):
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--rerank",
            "lm",
            "--mu",
            "0",
        ]
    )
    assert code == 1
    assert "mu must be positive" in capsys.readouterr().err


def test_module_invocation(tiny_dataset_dir):
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "retrievalbench",
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--k",
            "2",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "recall@2: 1.0000" in proc.stdout


def test_split_option_selects_qrels_file(tiny_dataset_dir, capsys):
    dev_qrels = tiny_dataset_dir / "qrels" / "dev.tsv"
    dev_qrels.write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )
    output = tiny_dataset_dir / "dev.json"
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--split",
            "dev",
            "--k",
            "1",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "evaluated queries: 1, k: 1" in out
    assert "recall@1: 1.0000" in out
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["split"] == "dev"
    assert payload["n_queries"] == 1
    assert payload["metrics"]["recall@1"] == pytest.approx(1.0)


def test_json_path_cannot_overwrite_selected_qrels(tiny_dataset_dir, capsys):
    dev_qrels = tiny_dataset_dir / "qrels" / "dev.tsv"
    dev_qrels.write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )
    original = dev_qrels.read_bytes()
    code = main(
        [
            "benchmark",
            "--dataset",
            str(tiny_dataset_dir),
            "--split",
            "dev",
            "--json",
            str(dev_qrels),
        ]
    )
    assert code == 1
    assert "must not overwrite" in capsys.readouterr().err
    assert dev_qrels.read_bytes() == original
