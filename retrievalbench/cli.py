"""Command-line interface for RetrievalBench."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark import run_benchmark
from .bm25 import BM25Index
from .data import load_beir
from .dense import DenseIndex, IvfIndex, load_embeddings
from .hybrid import DEFAULT_DEPTH, DEFAULT_RRF_K, fused_search
from .rerank import DEFAULT_MU, query_likelihood_rerank
from .tfidf import TfidfIndex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="retrievalbench",
        description="Evaluate retrieval models on local BEIR-format datasets.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    bench = subparsers.add_parser("benchmark", help="run a retriever over a dataset")
    bench.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="directory with corpus.jsonl, queries.jsonl and qrels/<split>.tsv",
    )
    bench.add_argument(
        "--split",
        default="test",
        help="qrels split name: reads qrels/<split>.tsv (default: test)",
    )
    bench.add_argument(
        "--retriever",
        choices=("bm25", "tfidf", "hybrid", "dense", "ivf"),
        default="bm25",
        help=(
            "retriever to evaluate: bm25, tfidf, rrf fusion of both, exact dense "
            "cosine, or ivf approximate dense search (default: bm25)"
        ),
    )
    bench.add_argument(
        "--corpus-embeddings",
        type=Path,
        default=None,
        help="JSONL document vectors for --retriever dense or ivf",
    )
    bench.add_argument(
        "--query-embeddings",
        type=Path,
        default=None,
        help="JSONL query vectors for --retriever dense or ivf",
    )
    bench.add_argument(
        "--nlist",
        type=int,
        default=8,
        help="IVF clusters for --retriever ivf (default: 8)",
    )
    bench.add_argument(
        "--nprobe",
        type=int,
        default=2,
        help="IVF clusters scanned per query for --retriever ivf (default: 2)",
    )
    bench.add_argument(
        "--k",
        type=int,
        default=10,
        help="ranking cutoff for recall@k, ndcg@k and MRR (default: 10)",
    )
    bench.add_argument(
        "--rerank",
        choices=("lm",),
        default=None,
        help="rerank candidates with Dirichlet-smoothed query likelihood (default: off)",
    )
    bench.add_argument(
        "--mu",
        type=float,
        default=DEFAULT_MU,
        help=f"Dirichlet prior for --rerank lm (default: {DEFAULT_MU:g})",
    )
    bench.add_argument("--k1", type=float, default=1.5, help="BM25 term saturation (default: 1.5)")
    bench.add_argument("--b", type=float, default=0.75, help="BM25 length normalization (default: 0.75)")
    bench.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="write the metrics and latency summary as JSON to this path",
    )
    return parser


def _check_embedding_ids(
    vectors: dict[str, tuple[float, ...]], expected: Sequence[str], kind: str
) -> None:
    missing = sorted(set(expected) - set(vectors))
    extra = sorted(set(vectors) - set(expected))
    if missing:
        raise ValueError(f"{kind} embeddings are missing ids {missing}")
    if extra:
        raise ValueError(f"{kind} embeddings contain unknown ids {extra}")


def _dense_search(
    index: DenseIndex | IvfIndex,
    query_vectors: dict[str, tuple[float, ...]],
    queries: dict[str, str],
):
    by_text: dict[str, tuple[float, ...]] = {}
    for query_id, text in queries.items():
        vector = query_vectors[query_id]
        previous = by_text.get(text)
        if previous is not None and previous != vector:
            raise ValueError(f"duplicate query text {text!r} has different embeddings")
        by_text[text] = vector

    def search(query: str, k: int = 10) -> list[tuple[str, float]]:
        vector = by_text.get(query)
        if vector is None:
            raise ValueError(f"no query embedding for text {query!r}")
        return index.search(vector, k)

    return search


def _run(args: argparse.Namespace) -> dict[str, Any]:
    needs_embeddings = args.retriever in ("dense", "ivf")
    if needs_embeddings and (
        args.corpus_embeddings is None or args.query_embeddings is None
    ):
        raise ValueError(
            f"--retriever {args.retriever} requires --corpus-embeddings and --query-embeddings"
        )
    if not needs_embeddings and (
        args.corpus_embeddings is not None or args.query_embeddings is not None
    ):
        raise ValueError(
            "--corpus-embeddings and --query-embeddings require --retriever dense or ivf"
        )
    dataset = load_beir(args.dataset, split=args.split)
    if args.retriever == "tfidf":
        search = TfidfIndex(dataset.corpus).search
        retriever: dict[str, Any] = {"name": "tfidf"}
    elif needs_embeddings:
        doc_vectors = load_embeddings(args.corpus_embeddings)
        query_vectors = load_embeddings(args.query_embeddings)
        _check_embedding_ids(doc_vectors, list(dataset.corpus), "corpus")
        _check_embedding_ids(query_vectors, list(dataset.queries), "query")
        if args.retriever == "dense":
            index: DenseIndex | IvfIndex = DenseIndex(doc_vectors)
            retriever = {
                "name": "dense",
                "dimension": index.dimension,
                "corpus_embeddings": str(args.corpus_embeddings),
                "query_embeddings": str(args.query_embeddings),
            }
        else:
            index = IvfIndex(doc_vectors, nlist=args.nlist, nprobe=args.nprobe)
            retriever = {
                "name": "ivf",
                "dimension": index.dimension,
                "nlist": index.nlist,
                "nprobe": index.nprobe,
                "corpus_embeddings": str(args.corpus_embeddings),
                "query_embeddings": str(args.query_embeddings),
            }
        search = _dense_search(index, query_vectors, dataset.queries)
    else:
        bm25 = BM25Index(dataset.corpus, k1=args.k1, b=args.b)
        if args.retriever == "bm25":
            search = bm25.search
            retriever = {"name": "bm25", "k1": bm25.k1, "b": bm25.b}
        else:
            tfidf = TfidfIndex(dataset.corpus)
            search = fused_search([bm25.search, tfidf.search])
            retriever = {
                "name": "hybrid",
                "components": ["bm25", "tfidf"],
                "k1": bm25.k1,
                "b": bm25.b,
                "rrf_k": DEFAULT_RRF_K,
                "depth": DEFAULT_DEPTH,
            }
    if args.rerank == "lm":
        search = query_likelihood_rerank(search, dataset.corpus, mu=args.mu)
        retriever["rerank"] = {"name": "lm", "mu": float(args.mu), "depth": DEFAULT_DEPTH}
    result = run_benchmark(dataset, search, k=args.k)
    return {
        "dataset": str(args.dataset),
        "version": __version__,
        "split": args.split,
        "retriever": retriever,
        "n_docs": len(dataset.corpus),
        **result,
    }


def _check_output_path(output: Path, inputs: Sequence[Path]) -> None:
    resolved = output.resolve()
    same = any(resolved == path.resolve() for path in inputs)
    if output.exists():
        same = same or any(path.exists() and output.samefile(path) for path in inputs)
    if same:
        raise ValueError("--json path must not overwrite an input file")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.json_path is not None:
            inputs = [
                args.dataset / "corpus.jsonl",
                args.dataset / "queries.jsonl",
                args.dataset / "qrels" / f"{args.split}.tsv",
            ]
            if args.corpus_embeddings is not None:
                inputs.append(args.corpus_embeddings)
            if args.query_embeddings is not None:
                inputs.append(args.query_embeddings)
            _check_output_path(args.json_path, inputs)
        payload = _run(args)
        if args.json_path is not None:
            text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            args.json_path.write_text(text, encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    k = payload["k"]
    metrics = payload["metrics"]
    latency = payload["latency_ms"]
    print(f"dataset: {payload['dataset']}")
    print(
        f"documents: {payload['n_docs']}, "
        f"evaluated queries: {payload['n_queries']}, k: {k}"
    )
    print(f"recall@{k}: {metrics[f'recall@{k}']:.4f}")
    print(f"ndcg@{k}: {metrics[f'ndcg@{k}']:.4f}")
    print(f"mrr: {metrics['mrr']:.4f}")
    print(f"latency ms: median {latency['median']:.3f}, p95 {latency['p95']:.3f}")
    if args.json_path is not None:
        print(f"wrote {args.json_path}")
    return 0
