"""Build the 1M-row YFCC subset and its filtered workload (D-022; FILTERED_SEARCH.md 5.3).

Usage::

    python -m lodestone.yfcc RAW_DIR OUT_DIR

RAW_DIR holds four files from the BigANN-2023 filtered track, as published at
dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/:

    base.10M.u8bin  base.metadata.10M.spmat  query.public.100K.u8bin
    query.metadata.public.100K.spmat

OUT_DIR receives a dataset in Lodestone's layout:

- ``base.fbin``: 1,000,000 base rows drawn without replacement with a fixed seed,
  kept in their original order, as float32. The vectors are uint8, so every
  value, and every squared L2 distance (at most 255^2 * 192 < 2^24), is exact
  in float32.
- ``base_ids.i64bin``: each kept row's index in the 10M set.
- ``query.fbin`` and ``query_ids.i64bin``: the public queries that keep at
  least 10 passing rows in the subset, in an order shuffled with the same
  seed. The first 5,000 are the calibration split (section 5.4).
- ``filters/labels.spmat``: the kept rows' tags.
- ``filters/tags.jsonl``: one line per query: its tags, all of which a result
  must have (all-of), and its selectivity bucket as ``level``.
- ``filters/manifest.json``: counts, the dropped queries and SHA-256 digests.

A query's ``level`` is the largest bucket edge at or below its actual
selectivity in the subset, so results group by selectivity (section 5.3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone.binfile import write_array, write_bin
from lodestone.filter_workloads import write_i64bin

SEED = 20261217
SUBSET = 1_000_000
CALIB = 5_000
MIN_PASSING = 10
EDGES = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.00001)

I64 = npt.NDArray[np.int64]


def read_u8bin(path: Path) -> npt.NDArray[np.uint8]:
    head = np.fromfile(path, dtype=np.uint32, count=2)
    n, d = int(head[0]), int(head[1])
    data = np.fromfile(path, dtype=np.uint8, offset=8)
    if data.size != n * d:
        raise ValueError(f"{path}: header says {n} x {d}, file has {data.size} bytes of data")
    return data.reshape(n, d)


def read_spmat(path: Path) -> tuple[int, int, I64, npt.NDArray[np.int32]]:
    """BigANN's sparse layout: int64 rows, columns, nnz; int64 indptr[rows + 1];
    int32 indices[nnz]; float32 data[nnz] (ignored: every tag is present or not)."""
    head = np.fromfile(path, dtype=np.int64, count=3)
    rows, cols, nnz = (int(x) for x in head)
    expected = 24 + 8 * (rows + 1) + 8 * nnz
    if path.stat().st_size != expected:
        raise ValueError(f"{path}: {path.stat().st_size} bytes, expected {expected}")
    indptr = np.fromfile(path, dtype=np.int64, count=rows + 1, offset=24)
    indices = np.fromfile(path, dtype=np.int32, count=nnz, offset=24 + 8 * (rows + 1))
    return rows, cols, indptr, indices


def write_spmat(path: Path, indptr: I64, indices: npt.NDArray[np.int32], cols: int) -> None:
    rows = indptr.size - 1
    with path.open("wb") as f:
        write_array(f, np.array([rows, cols, indices.size], dtype=np.int64))
        write_array(f, indptr.astype(np.int64))
        write_array(f, indices.astype(np.int32))
        write_array(f, np.ones(indices.size, dtype=np.float32))


def take_rows(
    indptr: I64, indices: npt.NDArray[np.int32], rows: I64
) -> tuple[I64, npt.NDArray[np.int32]]:
    """The CSR rows `rows` (sorted), each row's labels sorted and de-duplicated."""
    starts, ends = indptr[rows], indptr[rows + 1]
    lengths = ends - starts
    out_ptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(lengths, out=out_ptr[1:])
    # Gather every kept row's slice in one vectorised step.
    pos = np.repeat(starts - out_ptr[:-1], lengths) + np.arange(out_ptr[-1], dtype=np.int64)
    out = indices[pos].copy()
    row_of = np.repeat(np.arange(rows.size, dtype=np.int64), lengths)
    order = np.lexsort((out, row_of))
    out, row_of = out[order], row_of[order]
    keep = np.ones(out.size, dtype=bool)
    keep[1:] = (out[1:] != out[:-1]) | (row_of[1:] != row_of[:-1])
    out, row_of = out[keep], row_of[keep]
    ptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_of, minlength=rows.size), out=ptr[1:])
    return ptr, out


def passing_counts(
    indptr: I64, indices: npt.NDArray[np.int32], cols: int, queries: list[list[int]]
) -> I64:
    """How many rows have every tag of each query."""
    rows = np.repeat(np.arange(indptr.size - 1, dtype=np.int64), np.diff(indptr))
    order = np.argsort(indices, kind="stable")
    by_tag = rows[order]
    tag_ptr = np.zeros(cols + 1, dtype=np.int64)
    np.cumsum(np.bincount(indices, minlength=cols), out=tag_ptr[1:])
    counts = np.empty(len(queries), dtype=np.int64)
    for i, tags in enumerate(queries):
        lists = sorted((by_tag[tag_ptr[t] : tag_ptr[t + 1]] for t in tags), key=len)
        cur = lists[0]
        for other in lists[1:]:
            cur = np.intersect1d(cur, other, assume_unique=True)
        counts[i] = cur.size
    return counts


def bucket(selectivity: float) -> float:
    for edge in EDGES:
        if selectivity >= edge:
            return edge
    return EDGES[-1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(raw: Path, out: Path, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "filters").mkdir(exist_ok=True)

    base = read_u8bin(raw / "base.10M.u8bin")
    n_full = base.shape[0]
    kept = np.sort(rng.choice(n_full, size=SUBSET, replace=False)).astype(np.int64)
    write_bin(out / "base.fbin", base[kept].astype(np.float32))
    write_i64bin(out / "base_ids.i64bin", kept)
    del base
    print("base subset written", file=sys.stderr)

    rows, cols, indptr, indices = read_spmat(raw / "base.metadata.10M.spmat")
    if rows != n_full:
        raise ValueError(f"metadata has {rows} rows, base has {n_full}")
    sub_ptr, sub_idx = take_rows(indptr, indices, kept)
    del indptr, indices
    write_spmat(out / "filters" / "labels.spmat", sub_ptr, sub_idx, cols)
    print("labels written", file=sys.stderr)

    queries = read_u8bin(raw / "query.public.100K.u8bin")
    q_rows, q_cols, q_ptr, q_idx = read_spmat(raw / "query.metadata.public.100K.spmat")
    if q_rows != queries.shape[0] or q_cols != cols:
        raise ValueError("query metadata does not match the queries or the base tags")
    tags = [sorted({int(t) for t in q_idx[q_ptr[i] : q_ptr[i + 1]]}) for i in range(q_rows)]
    no_tags = [i for i, t in enumerate(tags) if not t]
    if no_tags:
        raise ValueError(f"{len(no_tags)} queries have no tags")
    counts = passing_counts(sub_ptr, sub_idx, cols, tags)
    usable = np.flatnonzero(counts >= MIN_PASSING)
    order = usable[rng.permutation(usable.size)]
    write_bin(out / "query.fbin", queries[order].astype(np.float32))
    write_i64bin(out / "query_ids.i64bin", order.astype(np.int64))

    levels = []
    with (out / "filters" / "tags.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for j, i in enumerate(order):
            level = bucket(float(counts[i]) / SUBSET)
            levels.append(level)
            line = {"q": j, "level": level, "all_of": tags[i]}
            f.write(json.dumps(line, separators=(",", ":")) + "\n")

    per_level = {
        f"{edge:g}": {
            "calib": int(sum(1 for j, lv in enumerate(levels) if lv == edge and j < CALIB)),
            "test": int(sum(1 for j, lv in enumerate(levels) if lv == edge and j >= CALIB)),
        }
        for edge in EDGES
    }
    files = ["base.fbin", "base_ids.i64bin", "query.fbin", "query_ids.i64bin"]
    filter_files = ["labels.spmat", "tags.jsonl"]
    manifest = {
        "protocol": "docs/FILTERED_SEARCH.md section 5.3",
        "seed": seed,
        "subset": SUBSET,
        "source_rows": n_full,
        "tags": cols,
        "queries_public": int(q_rows),
        "queries_dropped_under_min_passing": int(q_rows - usable.size),
        "min_passing": MIN_PASSING,
        "calib": CALIB,
        "queries_per_level": per_level,
        "sha256": {name: sha256(out / name) for name in files}
        | {f"filters/{name}": sha256(out / "filters" / name) for name in filter_files},
    }
    (out / "filters" / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lodestone.yfcc", description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    manifest = build(args.raw, args.out, args.seed)
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
