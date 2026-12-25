"""Build a self-contained leaderboard page for the built-in retrievers."""

from __future__ import annotations

import gc
import html
import math
import random
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any, TypedDict

from retrievalbench import (
    BM25Index,
    Dataset,
    DenseIndex,
    IvfIndex,
    TfidfIndex,
    fused_search,
    paired_bootstrap,
    query_likelihood_rerank,
    run_benchmark,
    tokenize,
)

SEED = 2026
K = 10
N_TOPICS = 10
VOCAB_SIZE = 60
TOPIC_WORDS = 8
DOCS_PER_TOPIC = 30
QUERIES_PER_TOPIC = 4
DENSE_DIM = 32
IVF_NLISTS = 8
IVF_NPROBES = 2
COMPARE_BASELINE = "bm25"
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "index.html"


class Row(TypedDict):
    name: str
    metrics: dict[str, float]
    latency_ms: dict[str, float]
    memory_kb: float


class Comparison(TypedDict):
    name: str
    recall: dict[str, Any]
    ndcg: dict[str, Any]
    mrr: dict[str, Any]


def build_collection(seed: int = SEED) -> Dataset:
    """Create a deterministic synthetic BEIR-style collection with graded qrels."""
    rng = random.Random(seed)
    vocabulary = [f"word{index:02d}" for index in range(VOCAB_SIZE)]
    topics = [rng.sample(vocabulary, TOPIC_WORDS) for _ in range(N_TOPICS)]
    background = vocabulary[40:]

    corpus: dict[str, str] = {}
    doc_topics: dict[str, tuple[int, int | None]] = {}
    for topic in range(N_TOPICS):
        for index in range(DOCS_PER_TOPIC):
            doc_id = f"d{topic}_{index:02d}"
            secondary = rng.randrange(N_TOPICS) if rng.random() < 0.3 else None
            if secondary == topic:
                secondary = None
            tokens: list[str] = []
            for _ in range(rng.randint(20, 45)):
                roll = rng.random()
                if secondary is not None and roll < 0.25:
                    tokens.append(rng.choice(topics[secondary]))
                elif roll < 0.7:
                    tokens.append(rng.choice(topics[topic]))
                else:
                    tokens.append(rng.choice(background))
            corpus[doc_id] = " ".join(tokens)
            doc_topics[doc_id] = (topic, secondary)

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    for topic in range(N_TOPICS):
        for index in range(QUERIES_PER_TOPIC):
            query_id = f"q{topic}_{index}"
            words = rng.sample(topics[topic], 2)
            if rng.random() < 0.5:
                words.append(rng.choice(background))
            queries[query_id] = " ".join(words)
            judgements: dict[str, int] = {}
            for doc_id, (primary, secondary) in doc_topics.items():
                if primary == topic:
                    judgements[doc_id] = 2
                elif secondary == topic:
                    judgements[doc_id] = 1
            qrels[query_id] = judgements
    return Dataset(corpus=corpus, queries=queries, qrels=qrels)


def build_dense_vectors(
    dataset: Dataset, seed: int = SEED, dimension: int = DENSE_DIM
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[float, ...]]]:
    """Random-project token counts into dense vectors for a synthetic demo."""
    tokens = sorted(
        {token for text in dataset.corpus.values() for token in tokenize(text)}
        | {token for text in dataset.queries.values() for token in tokenize(text)}
    )
    rng = random.Random(seed)
    token_vectors = {
        token: tuple(rng.gauss(0.0, 1.0) for _ in range(dimension)) for token in tokens
    }

    def embed(text: str) -> tuple[float, ...]:
        words = tokenize(text)
        return tuple(
            math.fsum(token_vectors[word][axis] for word in words) for axis in range(dimension)
        )

    doc_vectors = {doc_id: embed(text) for doc_id, text in dataset.corpus.items()}
    query_vectors = {text: embed(text) for text in dataset.queries.values()}
    return doc_vectors, query_vectors


def measure_memory(build: Callable[[], Any]) -> tuple[Any, int]:
    """Return the built object and the Python memory it retains, in bytes."""
    gc.collect()
    tracemalloc.start()
    try:
        built = build()
        current, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return built, current


def _builders(
    doc_vectors: Mapping[str, Sequence[float]],
    query_vectors: Mapping[str, Sequence[float]],
) -> tuple[tuple[str, Callable[[Mapping[str, str]], Any]], ...]:
    def bm25(corpus: Mapping[str, str]) -> Any:
        return BM25Index(corpus).search

    def tfidf(corpus: Mapping[str, str]) -> Any:
        return TfidfIndex(corpus).search

    def hybrid(corpus: Mapping[str, str]) -> Any:
        return fused_search([BM25Index(corpus).search, TfidfIndex(corpus).search])

    def bm25_lm(corpus: Mapping[str, str]) -> Any:
        return query_likelihood_rerank(BM25Index(corpus).search, corpus)

    def hybrid_lm(corpus: Mapping[str, str]) -> Any:
        fused = fused_search([BM25Index(corpus).search, TfidfIndex(corpus).search])
        return query_likelihood_rerank(fused, corpus)

    def dense(corpus: Mapping[str, str]) -> Any:
        index = DenseIndex(doc_vectors)

        def search(query: str, k: int = 10) -> Any:
            return index.search(query_vectors[query], k)

        return search

    def dense_lm(corpus: Mapping[str, str]) -> Any:
        return query_likelihood_rerank(dense(corpus), corpus)

    def ivf(corpus: Mapping[str, str]) -> Any:
        index = IvfIndex(doc_vectors, nlist=IVF_NLISTS, nprobe=IVF_NPROBES)

        def search(query: str, k: int = 10) -> Any:
            return index.search(query_vectors[query], k)

        return search

    return (
        ("bm25", bm25),
        ("tfidf", tfidf),
        ("hybrid", hybrid),
        ("dense", dense),
        ("ivf", ivf),
        ("bm25+lm", bm25_lm),
        ("hybrid+lm", hybrid_lm),
        ("dense+lm", dense_lm),
    )


def evaluate_retrievers(
    dataset: Dataset, k: int = K
) -> tuple[list[Row], dict[str, dict[str, list[str]]]]:
    doc_vectors, query_vectors = build_dense_vectors(dataset)
    query_ids = sorted(dataset.qrels)
    rows: list[Row] = []
    rankings: dict[str, dict[str, list[str]]] = {}
    for name, build in _builders(doc_vectors, query_vectors):
        search, memory_bytes = measure_memory(lambda build=build: build(dataset.corpus))
        result = run_benchmark(dataset, search, k=k)
        rankings[name] = {
            query_id: [
                doc_id
                for doc_id, _ in islice(search(dataset.queries[query_id], k), k)
            ]
            for query_id in query_ids
        }
        rows.append(
            {
                "name": name,
                "metrics": result["metrics"],
                "latency_ms": result["latency_ms"],
                "memory_kb": memory_bytes / 1024.0,
            }
        )
    return rows, rankings


def compare_retrievers(
    dataset: Dataset,
    rankings: Mapping[str, Mapping[str, Sequence[str]]],
    k: int = K,
) -> list[Comparison]:
    baseline = rankings[COMPARE_BASELINE]
    comparisons: list[Comparison] = []
    for name, runs in rankings.items():
        if name == COMPARE_BASELINE:
            continue
        comparisons.append(
            {
                "name": name,
                "recall": paired_bootstrap(
                    runs,
                    baseline,
                    dataset.qrels,
                    k=k,
                    metric="recall",
                    samples=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
                "ndcg": paired_bootstrap(
                    runs,
                    baseline,
                    dataset.qrels,
                    k=k,
                    metric="ndcg",
                    samples=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
                "mrr": paired_bootstrap(
                    runs,
                    baseline,
                    dataset.qrels,
                    k=k,
                    metric="mrr",
                    samples=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                ),
            }
        )
    return comparisons


def _format_ci(result: Mapping[str, Any]) -> str:
    return (
        f"{result['difference']:+.4f} "
        f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]"
    )


def render_report(
    dataset: Dataset,
    rows: Sequence[Row],
    comparisons: Sequence[Comparison],
    k: int,
) -> str:
    evaluated = [
        query_id
        for query_id, judgements in dataset.qrels.items()
        if any(grade > 0 for grade in judgements.values())
    ]
    body_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(row['name'])}</td>"
        f"<td>{row['metrics'][f'recall@{k}']:.4f}</td>"
        f"<td>{row['metrics'][f'ndcg@{k}']:.4f}</td>"
        f"<td>{row['metrics']['mrr']:.4f}</td>"
        f"<td>{row['latency_ms']['median']:.3f}</td>"
        f"<td>{row['latency_ms']['p95']:.3f}</td>"
        f"<td>{row['memory_kb']:.1f}</td>"
        "</tr>"
        for row in rows
    )
    comparison_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(item['name'])}</td>"
        f"<td>{_format_ci(item['recall'])}</td>"
        f"<td>{_format_ci(item['ndcg'])}</td>"
        f"<td>{_format_ci(item['mrr'])}</td>"
        "</tr>"
        for item in comparisons
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RetrievalBench leaderboard</title>
<style>
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.55;
  color: #222; max-width: 54rem; margin: 2rem auto; padding: 0 1.25rem; }}
h1 {{ font-size: 1.6rem; margin-bottom: 0.25rem; }}
h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
p, li {{ font-size: 0.95rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.92rem; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 0.45rem 0.6rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
thead th {{ border-bottom: 2px solid #bbb; }}
code {{ background: #f4f4f4; padding: 0.05rem 0.25rem; }}
.muted {{ color: #666; font-size: 0.88rem; }}
</style>
</head>
<body>
<h1>RetrievalBench leaderboard</h1>
<p class="muted">Generated by <code>python reports/build_report.py</code> (seed {SEED}).</p>
<p>Comparison of the built-in retrievers on a deterministic synthetic collection:
{len(dataset.corpus)} documents, {len(evaluated)} judged queries, cutoff k={k}.
Relevance is graded by topic membership (primary topic grade 2, secondary topic
grade 1); topics sample from a shared 60-word vocabulary, so documents from other
topics can still match query terms.</p>
<table>
<thead>
<tr><th>Retriever</th><th>Recall@{k}</th><th>nDCG@{k}</th><th>MRR</th>
<th>median ms</th><th>p95 ms</th><th>index memory KB</th></tr>
</thead>
<tbody>
{body_rows}
</tbody>
</table>
<h2>Paired comparison vs {COMPARE_BASELINE}</h2>
<p class="muted">Mean metric difference (retriever minus {COMPARE_BASELINE}) with a 95%
percentile interval from a paired bootstrap over the {len(evaluated)} judged queries
({BOOTSTRAP_SAMPLES} resamples, seed {BOOTSTRAP_SEED}). The interval reflects
query-sampling variability on this synthetic collection only.</p>
<table>
<thead>
<tr><th>Retriever</th><th>Recall@{k} diff [95% CI]</th><th>nDCG@{k} diff [95% CI]</th>
<th>MRR diff [95% CI]</th></tr>
</thead>
<tbody>
{comparison_rows}
</tbody>
</table>
<h2>Method</h2>
<ul>
<li>BM25 uses k1=1.5 and b=0.75. TF-IDF uses smoothed idf and cosine similarity.
Hybrid fuses both rankings with reciprocal rank fusion (rrf_k=60, depth=100).
Dense uses exact cosine similarity over {DENSE_DIM}-dimensional random projections of
bag-of-words vectors, seeded with {SEED}; it stands in for a learned embedding model
on this synthetic collection. IVF clusters those same vectors with k-means into
{IVF_NLISTS} lists and scans the {IVF_NPROBES} closest lists per query.</li>
<li>Rows ending in <code>+lm</code> rerank the top 100 candidates of the base
retriever with Dirichlet-smoothed query likelihood (mu=2000) and return the top
{k}. The reranker scores each candidate independently, so it can reorder the cut
but cannot add documents the first stage missed.</li>
<li>Metrics are averaged over queries with at least one positive judgement.</li>
<li>Latency is one timed <code>search(query, k)</code> call per query after a single
index build, with no warm-up and no repeated trials. Treat it as a smoke check.</li>
<li>Index memory is the retained Python allocation reported by <code>tracemalloc</code>
after building each index.</li>
<li>Paired comparisons resample queries with replacement and report the 2.5th and
97.5th percentiles of the mean difference; queries are the resampling unit.</li>
</ul>
<h2>Limitations</h2>
<p>This collection is synthetic and small. It checks that the pipeline runs and the
retrievers behave sensibly, but the numbers are not a public benchmark result and do
not predict performance on real corpora. Use the CLI on a local BEIR-format dataset
for real evaluation.</p>
</body>
</html>
"""


def main() -> None:
    dataset = build_collection()
    rows, rankings = evaluate_retrievers(dataset, k=K)
    comparisons = compare_retrievers(dataset, rankings, k=K)
    page = render_report(dataset, rows, comparisons, k=K)
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(page, encoding="utf-8")
    for row in rows:
        metrics = row["metrics"]
        latency = row["latency_ms"]
        print(
            f"{row['name']}: recall@{K} {metrics[f'recall@{K}']:.4f}, "
            f"ndcg@{K} {metrics[f'ndcg@{K}']:.4f}, mrr {metrics['mrr']:.4f}, "
            f"median {latency['median']:.3f} ms, p95 {latency['p95']:.3f} ms, "
            f"memory {row['memory_kb']:.1f} KB"
        )
    print(f"wrote {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
