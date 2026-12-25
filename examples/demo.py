"""Run BM25 on a small BEIR-format dataset and print the metrics."""

from __future__ import annotations

from pathlib import Path

from retrievalbench import BM25Index, load_beir, run_benchmark


def main() -> None:
    dataset = load_beir(Path(__file__).resolve().parent / "tiny")
    index = BM25Index(dataset.corpus)
    result = run_benchmark(dataset, index.search, k=3)

    metrics = result["metrics"]
    latency = result["latency_ms"]
    print(
        f"documents: {len(dataset.corpus)}, "
        f"evaluated queries: {result['n_queries']}, k: {result['k']}"
    )
    print(f"recall@3: {metrics['recall@3']:.4f}")
    print(f"ndcg@3: {metrics['ndcg@3']:.4f}")
    print(f"mrr: {metrics['mrr']:.4f}")
    print(f"latency ms: median {latency['median']:.3f}, p95 {latency['p95']:.3f}")


if __name__ == "__main__":
    main()
