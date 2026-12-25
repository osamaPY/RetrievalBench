# RetrievalBench

[Leaderboard report](https://osamapy.github.io/RetrievalBench/)

A small search evaluation engine. It scores retrieval runs with standard IR
metrics on local BEIR-format datasets and ships a pure-Python Okapi BM25
baseline plus TF-IDF, exact cosine similarity over precomputed dense vectors,
an approximate IVF index over the same vectors, reciprocal rank fusion and a
Dirichlet query-likelihood reranker, so a
benchmark result can be reproduced with `pytest` and the CLI instead of
relying on a hosted service.

Everything here uses the Python standard library at runtime. There are no
network calls and no dataset downloads.

## What is included

- `retrievalbench.metrics`: Recall@k, graded nDCG@k, MRR (mean reciprocal rank),
  `evaluate_rankings` to average them over judged queries, and `paired_bootstrap`
  for a paired 95% confidence interval on the difference between two runs.
- `retrievalbench.bm25`: in-memory BM25 index with configurable `k1` and `b`,
  lowercase Unicode tokenization, and deterministic tie-breaking by document id.
- `retrievalbench.tfidf`: in-memory TF-IDF cosine similarity index using smoothed
  idf, raw term frequency, and L2-normalized document and query vectors.
- `retrievalbench.dense`: `DenseIndex` ranks documents by exact cosine
  similarity between precomputed vectors, `IvfIndex` does approximate cosine
  search by clustering them into k-means lists and probing the nearest lists,
  and `load_embeddings` reads `{"_id": ..., "vector": [...]}` JSONL files.
- `retrievalbench.hybrid`: reciprocal rank fusion (`reciprocal_rank_fusion`) and
  `fused_search` to combine any retrievers that share the `search(query, k)`
  signature.
- `retrievalbench.rerank`: `query_likelihood_rerank` wraps any retriever and
  reranks its top candidates with a Dirichlet-smoothed query likelihood score.
- `retrievalbench.data`: loader and validation for BEIR-style `corpus.jsonl`,
  `queries.jsonl`, and `qrels/test.tsv` files.
- `retrievalbench.benchmark`: runs a search function over judged queries and
  reports metrics plus median and p95 search latency.
- `retrievalbench.cli`: `retrievalbench benchmark --dataset <dir>` prints a
  summary and can write the result as JSON;
  `--retriever bm25|tfidf|hybrid|dense|ivf` picks the retriever.
- `reports/build_report.py`: runs BM25, TF-IDF, hybrid, dense and IVF (random
  projection vectors) on a deterministic synthetic collection, with and without
  the query-likelihood reranker, and writes a self-contained leaderboard page to
  `docs/index.html` (documents, queries, recall@10, nDCG@10, MRR, latency,
  index memory, and paired bootstrap intervals against BM25).

## Install

Requires Python 3.10+.

Install the tagged release from GitHub:

```powershell
pip install "retrievalbench @ git+https://github.com/osamaPY/RetrievalBench.git@v0.1.0"
```

For development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Dataset format

Point `--dataset` at a directory with this layout:

```text
my-dataset/
  corpus.jsonl      {"_id": "d1", "title": "optional", "text": "..."}
  queries.jsonl     {"_id": "q1", "text": "..."}
  qrels/
    test.tsv        query-id<TAB>corpus-id<TAB>score
```

Rules the loader enforces:

- Document and query ids must be unique non-empty strings without surrounding
  whitespace.
- A document must have a string `text` field; an optional `title` is prepended
  as `"<title> <text>"`. The combined title and text must be non-empty.
- Relevance scores are integers from 0 to 100. Duplicate `(query, document)`
  judgements are rejected.
- Qrels ids must exist in the loaded corpus and queries.
- Queries with at least one positive judgement are evaluated; zero-score rows
  are accepted and ignored, and queries without qrels are not scored.
  `evaluate_rankings` and `run_benchmark` follow the same rule.

## Metrics

For a query ranking `ranked` and relevance grades `rel`:

- **Recall@k**: fraction of relevant documents (`rel > 0`) found in the first
  `k` results.
- **nDCG@k**: `sum((2^rel - 1) / log2(rank + 1))` over the top `k`, divided by
  the score of the ideal ordering of the query's positive grades at cutoff `k`.
- **MRR**: mean over queries of `1 / rank` for the first relevant document in
  the returned list, or `0` if none was returned. The CLI and `run_benchmark`
  pass the top `k` results, so this is MRR@k; standalone metric functions use
  whatever ranking you give them.
- **Latency**: wall-clock time around one `search(query, k)` call per query.
  Results are materialized inside the timed window. The summary reports the
  median and a nearest-rank p95 in milliseconds.

The nDCG here uses exponential gains (`2**rel - 1`). That is a valid variant,
but it is not the linear-gain `ndcg_cut` convention used by `trec_eval` /
`pytrec_eval` in BEIR reports, so graded qrels will not produce identical
numbers.

The benchmarking run uses a single indexing pass, no warm-up, and one timed
call per query. Treat the latency numbers as a smoke check, not a controlled
performance comparison.

`paired_bootstrap(rankings_a, rankings_b, qrels)` compares two runs on the same
judged queries for `recall`, `ndcg` or `mrr` at cutoff `k`. It resamples the
queries with replacement (2000 times, `seed=0` by default) and returns both
means, their difference, and the 2.5th/97.5th percentiles of the resampled mean
difference as a 95% interval. The queries are the resampling unit, so the
interval reflects query-sampling variability only; it does not capture corpus
or index-build variation.

BM25 uses `log(1 + (N - df + 0.5) / (df + 0.5))` for IDF and
`qtf * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))` per query
term, with defaults `k1=1.5` and `b=0.75`.

TF-IDF uses idf `log((1 + N) / (1 + df)) + 1` and cosine similarity over
L2-normalized raw-tf vectors. Hybrid mode fuses BM25 and TF-IDF with reciprocal
rank fusion: a document at 1-based rank `r` in one ranking gets `1 / (60 + r)`,
scores from both rankings are summed, and ties break by document id. Each
retriever is asked for the top 100 candidates by default before fusion.

The query-likelihood reranker asks the base retriever for the top 100 candidates
(or `k` if larger), rescores each candidate with
`sum(qtf * log((tf + mu * p(term | collection)) / (doc_len + mu)))` where
`p(term | collection)` is the term's share of all corpus tokens (`mu=2000` by
default), and returns the top `k`. Terms absent from the corpus are skipped. It
can only reorder documents the first stage already returned, so it cannot
recover misses. Scores are negative log likelihoods; equal scores keep the
first-stage order. `mu` is on the scale of document length, so on corpora with
very short documents a smaller `mu` (for example 200) lets term frequencies
matter more than the collection prior.

## Quickstart

From a repository checkout, run the included demo:

```powershell
python examples/demo.py
```

The demo loads `examples/tiny`, a six-document dataset with four queries, and
scores BM25 at `k=3`. Three queries have exact lexical matches; the fourth
("renewable energy") shares no tokens with the judged documents, so BM25
returns nothing for it. On my machine it prints (latency varies by run):

```text
documents: 6, evaluated queries: 4, k: 3
recall@3: 0.7500
ndcg@3: 0.7500
mrr: 0.7500
latency ms: median 0.012, p95 0.018
```

Run the CLI on your own dataset:

```powershell
retrievalbench benchmark --dataset path\to\dataset --k 10 --json result.json
```

The same command works without installing the console script:

```powershell
python -m retrievalbench benchmark --dataset examples\tiny --k 3 --json result.json
```

Example output:

```text
dataset: examples\tiny
documents: 6, evaluated queries: 4, k: 3
recall@3: 0.7500
ndcg@3: 0.7500
mrr: 0.7500
latency ms: median 0.008, p95 0.013
wrote result.json
```

`--k1` (0 to 100) and `--b` (0 to 1) change the BM25 parameters. The JSON file
records the package version, retriever parameters, metrics, and latency summary.
`--retriever bm25|tfidf|hybrid|dense|ivf` selects the retriever (default
`bm25`); `hybrid` fuses BM25 and TF-IDF, and `dense` and `ivf` need precomputed
embeddings. `--rerank lm` adds the query-likelihood reranker on top of the
selected retriever, with `--mu` (default 2000) as its Dirichlet prior.

## Dense embeddings

`dense` mode takes precomputed vectors, so there is no built-in embedding model
and no network call. Pass two JSONL files:

```text
vectors.jsonl   {"_id": "d1", "vector": [0.12, -0.03, 0.41]}
```

One file holds document vectors keyed by `_id` from `corpus.jsonl`, the other
holds query vectors keyed by `_id` from `queries.jsonl`. Ids must match the
dataset exactly and every vector in a file must have the same, non-empty
dimension with finite numbers. The CLI maps each query text to its query
vector, and rejects duplicate query texts that point to different vectors.

```powershell
retrievalbench benchmark --dataset path\to\dataset --retriever dense `
  --corpus-embeddings corpus_vectors.jsonl --query-embeddings query_vectors.jsonl --k 10
```

Scores are exact cosine similarities, so a search evaluates every document and
returns the top `k` (including negative similarities when `k` is large). Ties
break by document id. A zero-norm query vector returns no results, and a
zero-norm document vector scores 0 against any query. Exact search cost grows
linearly with the number of documents times the vector dimension.

For approximate search, `--retriever ivf` clusters the same vectors into
`--nlist` k-means lists (default 8, capped at the number of nonzero document
vectors) and scans only the `--nprobe` lists with the closest centroids
(default 2). Clustering is deterministic (`seed=0`), and with `nprobe` equal to
the effective `nlist` the results match exact cosine search. Smaller `nprobe`
is faster but can miss documents in unprobed lists.

```powershell
retrievalbench benchmark --dataset path\to\dataset --retriever ivf `
  --corpus-embeddings corpus_vectors.jsonl --query-embeddings query_vectors.jsonl `
  --nlist 16 --nprobe 4 --k 10
```

## Leaderboard report

```powershell
python reports/build_report.py
```

This rebuilds `docs/index.html`. The collection is synthetic (300 documents,
40 queries, shared 60-word vocabulary, graded topic relevance), so the page is
a pipeline sanity check rather than a public benchmark result. Index memory is
the retained Python allocation reported by `tracemalloc`; latency is one timed
call per query, same as the CLI. Dense vectors are deterministic 32-dimensional
random projections of bag-of-words token counts, standing in for a learned
embedding model on the synthetic collection; the `ivf` row clusters those same
vectors into 8 lists and probes 2. The synthetic collection is short
random documents, and there the reranker lowers recall@10 and nDCG@10 compared
with BM25 alone; the report keeps those rows as an honest baseline. The paired
comparison table shows each retriever's mean difference from BM25 with a 95%
bootstrap interval.

## Library use

```python
from retrievalbench import (
    BM25Index,
    TfidfIndex,
    fused_search,
    load_beir,
    query_likelihood_rerank,
    run_benchmark,
)

dataset = load_beir("path/to/dataset")
bm25 = BM25Index(dataset.corpus, k1=1.5, b=0.75)
tfidf = TfidfIndex(dataset.corpus)
hybrid = fused_search([bm25.search, tfidf.search])
reranked = query_likelihood_rerank(hybrid, dataset.corpus, mu=2000)
result = run_benchmark(dataset, reranked, k=10)

print(result["metrics"])
print(result["latency_ms"])
```

`run_benchmark` accepts any callable with the signature
`search(query: str, k: int) -> sequence[(doc_id, score)]`, so a different
retriever can be scored without changing the metrics or data code.

Dense search fits the same interface with a vector lookup:

```python
from retrievalbench import DenseIndex, load_embeddings

index = DenseIndex(load_embeddings("corpus_vectors.jsonl"))
query_vectors = load_embeddings("query_vectors.jsonl")
results = index.search(query_vectors["q1"], k=5)
```

`IvfIndex` takes the same vectors and adds the cluster parameters:

```python
from retrievalbench import IvfIndex

index = IvfIndex(load_embeddings("corpus_vectors.jsonl"), nlist=16, nprobe=4)
results = index.search(query_vectors["q1"], k=5)
```

## Tests

```powershell
pytest
```

The suite covers metric formulas and validation, BM25 scoring and tie-breaking,
TF-IDF scoring, dense cosine search, IVF clustering and list probing, embedding
loading, reciprocal rank fusion, query-likelihood reranking, dataset parsing
errors, benchmark aggregation, and the CLI.

## Limitations

- Only in-memory lexical retrievers (BM25 and TF-IDF), exact cosine search and
  a k-means IVF index over precomputed dense vectors, reciprocal rank fusion
  and the Dirichlet query-likelihood reranker are included; there is no
  built-in embedding model, no compressed or graph ANN index, no learned
  reranker, and no learned fusion weights. Other retrievers can be scored
  through the Python API. The corpus, postings, vectors, and rankings all live
  in memory, so this is meant for small datasets.
- No stemming, stopword removal, or query expansion; tokens are lowercase
  Unicode words.
- Latency is measured in-process in a single run, with no warm-up and no
  repeated trials.
- The demo dataset is a tiny hand-written fixture for checking the pipeline,
  not a public benchmark result.
