"""Retrieval evaluation metrics and a pure-Python BM25 baseline."""

from .benchmark import run_benchmark
from .bm25 import BM25Index, tokenize
from .data import Dataset, load_beir
from .metrics import evaluate_rankings, ndcg_at_k, recall_at_k, reciprocal_rank

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "Dataset",
    "__version__",
    "evaluate_rankings",
    "load_beir",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_benchmark",
    "tokenize",
]
