"""Retrieval metrics and the paired bootstrap (D-021, D-059).

Definitions follow trec_eval, which BEIR uses through pytrec_eval, so numbers are
comparable with published BEIR results:

* **nDCG@k.** Gain is the graded relevance itself (not 2^rel - 1); the discount is
  log2(rank + 1) with ranks from 1. The ideal ranking sorts *every* judged document
  of the query by relevance, not only the retrieved ones. Documents without a
  judgment count as relevance 0.
* **Recall@k.** Retrieved documents with relevance > 0, divided by the number of
  judged documents with relevance > 0.

A query is scored only if it has at least one document with relevance > 0; BEIR
evaluates exactly those. Every metric is returned per query, in the order of the
query ids given, so two systems can be compared query by query.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

Qrels = Mapping[str, Mapping[str, int]]
Ranking = Sequence[str]
F64 = npt.NDArray[np.float64]


def scored_queries(qrels: Qrels) -> list[str]:
    """Query ids that have at least one relevant document, sorted."""
    return sorted(q for q, docs in qrels.items() if any(r > 0 for r in docs.values()))


def ndcg(ranking: Ranking, judged: Mapping[str, int], k: int) -> float:
    dcg = 0.0
    for rank, doc in enumerate(ranking[:k], start=1):
        rel = judged.get(doc, 0)
        if rel > 0:
            dcg += rel / math.log2(rank + 1)
    ideal = sorted((r for r in judged.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(rank + 1) for rank, r in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def recall(ranking: Ranking, judged: Mapping[str, int], k: int) -> float:
    relevant = {d for d, r in judged.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def per_query(
    rankings: Mapping[str, Ranking], qrels: Qrels, metric: str, k: int
) -> tuple[list[str], F64]:
    """Metric `metric` ("ndcg" or "recall") at depth k for every scored query.

    A scored query missing from `rankings` retrieved nothing and scores 0.
    """
    fn = {"ndcg": ndcg, "recall": recall}[metric]
    ids = scored_queries(qrels)
    values = np.array([fn(rankings.get(q, ()), qrels[q], k) for q in ids], dtype=np.float64)
    return ids, values


def paired_bootstrap(
    a: F64, b: F64, *, resamples: int = 10_000, seed: int = 0, level: float = 0.95
) -> dict[str, float]:
    """Mean of b - a and its percentile bootstrap interval, resampling queries.

    a and b hold one value per query, in the same query order. The same resampled
    query sets are applied to both systems (a paired bootstrap), so the interval
    reflects how the difference varies across queries, not each system's own spread.
    """
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("a and b must be non-empty 1-d arrays of the same length")
    diff = b - a
    rng = np.random.default_rng(seed)
    n = diff.size
    means = np.empty(resamples, dtype=np.float64)
    # Resample in blocks to keep memory flat for large query sets.
    block = max(1, 2_000_000 // n)
    for start in range(0, resamples, block):
        stop = min(resamples, start + block)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = diff[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "queries": float(n),
    }
