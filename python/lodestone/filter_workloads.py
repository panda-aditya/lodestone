"""Generate the synthetic filtered-search workloads (docs/FILTERED_SEARCH.md 5.2).

For a dataset directory holding base.fbin and query.fbin this writes, into
<dataset>/filters/:

    labels.spmat         every vector's labels: the random labels of
                         `label-rand` and the k-means cluster labels of
                         `label-pos` / `label-neg`, in one label space
    values-rand.i64bin   a uniform random int64 per vector (`range-rand`)
    values-proj.i64bin   the rank of each vector's projection on a fixed random
                         direction (`range-pos` / `range-neg`)
    <workload>.jsonl     one line per (query, level): the predicate
    manifest.json        parameters, label layout and the SHA-256 of every file

Everything is drawn from one seed. The k-means step uses BLAS matrix products,
so another machine's BLAS could in principle assign a vector on a boundary to a
different cluster; the hashes in the manifest identify the files actually used.

Usage:
    python -m lodestone.filter_workloads <dataset-dir> --metric l2|cosine [--seed 20261216]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone.binfile import read_bin, write_array

LEVELS = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
RAND_LABELS_PER_LEVEL = 8
KMEANS_ITERATIONS = 10
VALUE_SPAN = 1 << 31  # range-rand values are uniform in [0, VALUE_SPAN)
MIXED_LABEL_LEVEL = 0.1
CHUNK = 1 << 15
DEFAULT_SEED = 20261216
WORKLOADS = (
    "label-rand",
    "label-pos",
    "label-neg",
    "range-rand",
    "range-pos",
    "range-neg",
    "mixed",
)

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


def rand_label(level_index: int, j: int) -> int:
    """Label id of the j-th random label at a level: ids 0 .. 9 * 8 - 1."""
    return level_index * RAND_LABELS_PER_LEVEL + j


def cluster_counts() -> list[int]:
    return [round(1 / s) for s in LEVELS]


def cluster_label_base() -> list[int]:
    """First label id of each level's clusters, after the random labels."""
    base = len(LEVELS) * RAND_LABELS_PER_LEVEL
    out = []
    for k in cluster_counts():
        out.append(base)
        base += k
    return out


def total_labels() -> int:
    return len(LEVELS) * RAND_LABELS_PER_LEVEL + sum(cluster_counts())


def prepare(x: F32, metric: str) -> F64:
    """Vectors as float64, unit length for cosine (clusters then follow angles)."""
    y = x.astype(np.float64)
    if metric == "cosine":
        norms = np.linalg.norm(y, axis=1, keepdims=True)
        y /= np.where(norms == 0, 1.0, norms)
    return y


def squared_distances(x: F64, c: F64, c_sq: F64) -> F64:
    """||x - c||^2 for every row of x against every centroid, float64."""
    x_sq = np.einsum("ij,ij->i", x, x)[:, None]
    d: F64 = x_sq - 2.0 * (x @ c.T) + c_sq[None, :]
    return d


def chunks(n: int) -> Iterator[slice]:
    for start in range(0, n, CHUNK):
        yield slice(start, min(n, start + CHUNK))


def assign(x: F64, c: F64) -> I64:
    """Nearest centroid per row; ties go to the lower centroid index."""
    c_sq = np.einsum("ij,ij->i", c, c)
    out = np.empty(x.shape[0], dtype=np.int64)
    for s in chunks(x.shape[0]):
        out[s] = np.argmin(squared_distances(x[s], c, c_sq), axis=1)
    return out


def kmeans(x: F64, k: int, rng: np.random.Generator) -> F64:
    """Lloyd's algorithm from k distinct random points, a fixed number of steps.

    An empty cluster takes a new random point, drawn from the same generator,
    so the result depends only on the seed (and BLAS, see the module note).
    """
    n = x.shape[0]
    c = x[np.sort(rng.choice(n, size=k, replace=False))].copy()
    for _ in range(KMEANS_ITERATIONS):
        a = assign(x, c)
        # Per-dimension bincount: much faster than np.add.at for large x.
        sums = np.stack(
            [np.bincount(a, weights=x[:, d], minlength=k) for d in range(x.shape[1])], axis=1
        )
        counts = np.bincount(a, minlength=k).astype(np.float64)
        empty = counts == 0
        c = sums / np.where(empty, 1.0, counts)[:, None]
        if empty.any():
            c[empty] = x[rng.choice(n, size=int(empty.sum()), replace=False)]
    return c


def write_spmat(path: Path, row_ids: I64, label_ids: I64, rows: int, columns: int) -> None:
    """big-ann-benchmarks' CSR layout from (row, label) pairs; values are 1.0.

    Pairs are sorted by row, then label, so each row's labels are ascending.
    """
    order = np.lexsort((label_ids, row_ids))
    indices = label_ids[order].astype("<i4")
    indptr = np.zeros(rows + 1, dtype="<i8")
    indptr[1:] = np.cumsum(np.bincount(row_ids, minlength=rows))
    with path.open("wb") as f:
        write_array(f, np.array([rows, columns, len(indices)], dtype="<i8"))
        write_array(f, indptr)
        write_array(f, indices)
        write_array(f, np.ones(len(indices), dtype="<f4"))


def write_i64bin(path: Path, values: I64) -> None:
    with path.open("wb") as f:
        write_array(f, np.array([len(values), 1], dtype="<u4"))
        write_array(f, values.astype("<i8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def projection_ranks(base: F64, direction: F64) -> tuple[I64, F64]:
    """Each vector's rank by projection (ties by id) and the sorted projections."""
    p = base @ direction
    order = np.lexsort((np.arange(len(p)), p))
    ranks = np.empty(len(p), dtype=np.int64)
    ranks[order] = np.arange(len(p), dtype=np.int64)
    return ranks, p[order]


def generate(dataset: Path, metric: str, seed: int) -> dict[str, Any]:
    out_dir = dataset / "filters"
    out_dir.mkdir(exist_ok=True)
    base = prepare(np.asarray(read_bin(dataset / "base.fbin", mmap=True)), metric)
    queries = prepare(np.asarray(read_bin(dataset / "query.fbin")), metric)
    n, nq = base.shape[0], queries.shape[0]
    rng = np.random.default_rng(seed)

    # (row, label) pairs, collected per label and written as CSR at the end.
    pair_rows: list[I64] = []
    pair_labels: list[I64] = []

    # Random labels: label j of level s goes to each vector with probability s.
    for li, s in enumerate(LEVELS):
        for j in range(RAND_LABELS_PER_LEVEL):
            rows = np.flatnonzero(rng.random(n) < s).astype(np.int64)
            pair_rows.append(rows)
            pair_labels.append(np.full(len(rows), rand_label(li, j), dtype=np.int64))

    # Cluster labels, and each query's nearest and farthest cluster per level.
    near = np.empty((len(LEVELS), nq), dtype=np.int64)
    far = np.empty((len(LEVELS), nq), dtype=np.int64)
    for li, (k, first) in enumerate(zip(cluster_counts(), cluster_label_base(), strict=True)):
        c = kmeans(base, k, rng)
        pair_rows.append(np.arange(n, dtype=np.int64))
        pair_labels.append(first + assign(base, c))
        dq = squared_distances(queries, c, np.einsum("ij,ij->i", c, c))
        near[li] = first + np.argmin(dq, axis=1)
        far[li] = first + np.argmax(dq, axis=1)
        print(f"  k-means k={k} done", file=sys.stderr)
    write_spmat(
        out_dir / "labels.spmat",
        np.concatenate(pair_rows),
        np.concatenate(pair_labels),
        n,
        total_labels(),
    )

    values_rand = np.asarray(rng.integers(0, VALUE_SPAN, size=n), dtype=np.int64)
    write_i64bin(out_dir / "values-rand.i64bin", values_rand)
    direction = rng.standard_normal(base.shape[1])
    direction /= np.linalg.norm(direction)
    ranks, sorted_proj = projection_ranks(base, direction)
    write_i64bin(out_dir / "values-proj.i64bin", ranks)
    q_rank = np.searchsorted(sorted_proj, queries @ direction)

    def rand_range(fraction: float) -> list[int]:
        width = max(1, round(fraction * VALUE_SPAN))
        lo = int(rng.integers(0, VALUE_SPAN - width + 1))
        return [lo, lo + width - 1]

    def rank_window(centre: int, width: int) -> list[int]:
        lo = min(max(0, centre - width // 2), n - width)
        return [lo, lo + width - 1]

    lines: dict[str, list[dict[str, Any]]] = {w: [] for w in WORKLOADS}
    mixed_li = LEVELS.index(MIXED_LABEL_LEVEL)
    for q in range(nq):
        for li, s in enumerate(LEVELS):
            pick = rand_label(li, int(rng.integers(RAND_LABELS_PER_LEVEL)))
            lines["label-rand"].append({"q": q, "level": s, "any_of": [pick]})
            lines["label-pos"].append({"q": q, "level": s, "any_of": [int(near[li, q])]})
            lines["label-neg"].append({"q": q, "level": s, "any_of": [int(far[li, q])]})
            lines["range-rand"].append({"q": q, "level": s, "range": rand_range(s)})
            width = max(1, round(s * n))
            lines["range-pos"].append(
                {"q": q, "level": s, "range": rank_window(int(q_rank[q]), width)}
            )
            far_centre = n - 1 if q_rank[q] < n // 2 else 0
            lines["range-neg"].append({"q": q, "level": s, "range": rank_window(far_centre, width)})
            if s <= 0.05:
                label = rand_label(mixed_li, int(rng.integers(RAND_LABELS_PER_LEVEL)))
                rng_range = rand_range(s / MIXED_LABEL_LEVEL)
                lines["mixed"].append({"q": q, "level": s, "any_of": [label], "range": rng_range})

    values_of = {
        "range-rand": "values-rand",
        "mixed": "values-rand",
        "range-pos": "values-proj",
        "range-neg": "values-proj",
    }
    for w, entries in lines.items():
        with (out_dir / f"{w}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in entries:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")

    # Only what this generator writes: ground truth and cached indexes land in
    # the same directory later and are not part of the workload.
    files = sorted(
        ["labels.spmat", "values-rand.i64bin", "values-proj.i64bin"] + [f"{w}.jsonl" for w in lines]
    )
    manifest = {
        "protocol": "docs/FILTERED_SEARCH.md section 5.2",
        "seed": seed,
        "metric": metric,
        "levels": list(LEVELS),
        "rand_labels_per_level": RAND_LABELS_PER_LEVEL,
        "cluster_counts": cluster_counts(),
        "cluster_label_base": cluster_label_base(),
        "total_labels": total_labels(),
        "kmeans_iterations": KMEANS_ITERATIONS,
        "value_span": VALUE_SPAN,
        "values_of": values_of,
        "sha256": {name: sha256(out_dir / name) for name in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--metric", choices=("l2", "cosine"), required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    manifest = generate(args.dataset, args.metric, args.seed)
    print(json.dumps(manifest["sha256"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
