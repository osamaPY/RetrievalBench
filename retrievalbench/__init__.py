"""Retrieval evaluation metrics and in-memory retrievers for BEIR-format datasets."""

from .benchmark import run_benchmark
from .bm25 import BM25Index, tokenize
from .data import Dataset, load_beir
from .dense import DenseIndex, IvfIndex, load_embeddings
from .hybrid import fused_search, reciprocal_rank_fusion
from .metrics import (
    evaluate_rankings,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    reciprocal_rank,
)
from .rerank import query_likelihood_rerank
from .tfidf import TfidfIndex

__version__ = "0.2.0"

__all__ = [
    "BM25Index",
    "Dataset",
    "DenseIndex",
    "IvfIndex",
    "TfidfIndex",
    "__version__",
    "evaluate_rankings",
    "fused_search",
    "load_beir",
    "load_embeddings",
    "ndcg_at_k",
    "paired_bootstrap",
    "query_likelihood_rerank",
    "recall_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "run_benchmark",
    "tokenize",
]
