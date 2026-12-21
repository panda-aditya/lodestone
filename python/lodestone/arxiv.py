"""The arXiv 1M set: 768-d bge-base embeddings of real abstracts with real metadata (D-019, D-062).

Usage (in WSL2, with the ``ml`` dependency group)::

    python -m lodestone.arxiv prepare     # choose papers, write texts and metadata
    python -m lodestone.arxiv embed       # embed on the GPU
    python -m lodestone.arxiv truth       # exact top-100 for every query
    python -m lodestone.arxiv workloads   # real-metadata filters (D-063)

Source: the arXiv metadata snapshot mirrored at ``librarian-bots/arxiv-metadata-snapshot``
on Hugging Face, pinned at a fixed revision (``datasets/manifest-phase4.json``). arXiv
releases its metadata, abstracts included, under CC0.

Writes ``$LODESTONE_DATA/arxiv-1m/``::

    base.jsonl         {"id", "text"} per base paper: title + " " + abstract
    query.jsonl        {"id", "text"} per query paper: its title
    base.fbin          1,000,000 x 768 float32, unit length
    query.fbin         10,000 x 768 float32, unit length (with the query instruction)
    gt.ibin, gt.fbin   exact top-100 ids and cosine distances per query
    filters/labels.spmat       each base paper's arXiv categories (label ids)
    filters/values-date.i64bin each base paper's first-version date, days since 1970-01-01
    filters/categories.json    label id -> category name, and per-label counts
    info.json          counts, the selection rule and SHA-256 of every file

Selection (D-062): every paper with a non-empty title and abstract and a parseable
first-version date is ranked by the first 8 bytes of BLAKE2b(arXiv id). The first
1,000,000 form the base; the next 10,000 are the queries. Queries are other papers'
titles, the natural "find abstracts like this title" search, and never appear in the base.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone.binfile import read_bin, write_bin
from lodestone.filter_workloads import LEVELS, write_i64bin, write_spmat
from lodestone.manifest import data_dir, sha256_file, verified
from lodestone.yfcc import bucket

BASE = 1_000_000
QUERIES = 10_000
CALIB = 5_000  # queries 0..4,999 are the calibration split, the rest the test split
WORKLOAD_SEED = 20261221
MIN_CATEGORY = 10  # categories with fewer papers are never drawn as filters
DEPTH = 100
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
WS = re.compile(r"\s+")


def out_dir() -> Path:
    return data_dir() / "arxiv-1m"


def parquet_files() -> list[Path]:
    files = sorted((data_dir() / "raw" / "arxiv").glob("train-*.parquet"))
    if len(files) != 11:
        raise FileNotFoundError(f"expected 11 arXiv parquet files, found {len(files)}")
    return files


def rank_key(arxiv_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(arxiv_id.encode(), digest_size=8).digest(), "big")


def clean(text: str | None) -> str:
    return WS.sub(" ", text or "").strip()


def first_version_day(versions: Any) -> int | None:
    """Days since 1970-01-01 of the paper's v1, from the snapshot's version list."""
    if not versions:
        return None
    first = versions[0]
    created = first.get("created") if isinstance(first, dict) else None
    if not created:
        return None
    try:
        when = parsedate_to_datetime(created)
    except (TypeError, ValueError):
        return None
    return (when.astimezone(UTC) - EPOCH).days


def records() -> Iterator[tuple[str, str, str, list[str], int]]:
    import pyarrow.parquet as pq

    columns = ["id", "title", "abstract", "categories", "versions"]
    for path in parquet_files():
        verified(path)
        table = pq.read_table(path, columns=columns)
        for row in table.to_pylist():
            title, abstract = clean(row["title"]), clean(row["abstract"])
            day = first_version_day(row["versions"])
            cats = (row["categories"] or "").split()
            if title and abstract and day is not None and cats:
                yield str(row["id"]), title, abstract, cats, day


def prepare() -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = list(records())
    seen = len(rows)
    rows.sort(key=lambda r: (rank_key(r[0]), r[0]))
    if len(rows) < BASE + QUERIES:
        raise ValueError(f"only {len(rows)} usable papers")
    base, queries = rows[:BASE], rows[BASE : BASE + QUERIES]
    out = out_dir()
    (out / "filters").mkdir(parents=True, exist_ok=True)
    with (out / "base.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for pid, title, abstract, _, _ in base:
            f.write(json.dumps({"id": pid, "text": f"{title} {abstract}"}) + "\n")
    with (out / "query.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for pid, title, _, _, _ in queries:
            f.write(json.dumps({"id": pid, "text": title}) + "\n")

    names = sorted({c for r in base for c in r[3]})
    label_of = {c: i for i, c in enumerate(names)}
    row_ids = np.repeat(np.arange(BASE, dtype=np.int64), [len(r[3]) for r in base])
    label_ids = np.array([label_of[c] for r in base for c in r[3]], dtype=np.int64)
    write_spmat(out / "filters" / "labels.spmat", row_ids, label_ids, BASE, len(names))
    days = np.array([r[4] for r in base], dtype=np.int64)
    write_i64bin(out / "filters" / "values-date.i64bin", days)
    counts = np.bincount(label_ids, minlength=len(names))
    primary = {pid: label_of.get(cats[0], -1) for pid, _, _, cats, _ in queries}
    (out / "filters" / "categories.json").write_text(
        json.dumps(
            {
                "names": names,
                "counts": counts.tolist(),
                "query_primary": [primary[q[0]] for q in queries],
                "query_days": [q[4] for q in queries],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    info = {
        "usable_papers": seen,
        "base": BASE,
        "queries": QUERIES,
        "categories": len(names),
        "labels_per_paper_mean": float(len(label_ids) / BASE),
        "first_day": int(days.min()),
        "last_day": int(days.max()),
        "selection": "first 8 bytes of BLAKE2b(arXiv id), ascending; base then queries",
        "seconds": round(time.perf_counter() - t0, 1),
    }
    write_info(info)
    return info


def write_info(update: dict[str, Any]) -> None:
    path = out_dir() / "info.json"
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    info.update(update)
    files = [
        "base.jsonl",
        "query.jsonl",
        "base.fbin",
        "query.fbin",
        "gt.ibin",
        "gt.fbin",
        "filters/labels.spmat",
        "filters/values-date.i64bin",
        "filters/categories.json",
    ]
    info["sha256"] = {f: sha256_file(out_dir() / f) for f in files if (out_dir() / f).exists()}
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def texts(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def embed(batch_size: int) -> dict[str, Any]:
    from lodestone.embed import Embedder, base_model_dir

    emb = Embedder(base_model_dir(), batch_size=batch_size)
    out = out_dir()
    t0 = time.perf_counter()
    queries = emb.encode(texts(out / "query.jsonl"), query=True)
    write_bin(out / "query.fbin", queries)
    t_q = time.perf_counter() - t0
    docs = texts(out / "base.jsonl")
    t0 = time.perf_counter()
    base = emb.encode(docs, query=False, progress=True)
    t_b = time.perf_counter() - t0
    write_bin(out / "base.fbin", base)
    info = {
        "embedding": {
            "model": "bge-base-en-v1.5",
            "fp16": emb.fp16,
            "batch_size": batch_size,
            "seconds_base": round(t_b, 1),
            "seconds_queries": round(t_q, 1),
            "device": emb.device_name,
            "versions": emb.versions,
        }
    }
    write_info(info)
    return info


def truth(threads: int) -> dict[str, Any]:
    from lodestone import _core

    out = out_dir()
    base = np.asarray(read_bin(out / "base.fbin", mmap=True), dtype=np.float32)
    queries = np.asarray(read_bin(out / "query.fbin"), dtype=np.float32)
    t0 = time.perf_counter()
    ids_parts: list[npt.NDArray[np.int64]] = []
    dist_parts: list[npt.NDArray[np.float32]] = []
    for start in range(0, len(queries), 1000):
        ids, dists = _core.exact_knn(
            base, queries[start : start + 1000], _core.Metric.COSINE, DEPTH, threads
        )
        ids_parts.append(ids)
        dist_parts.append(dists)
        print(f"truth {start + 1000}/{len(queries)}", file=sys.stderr, flush=True)
    write_bin(out / "gt.ibin", np.concatenate(ids_parts).astype(np.int32))
    write_bin(out / "gt.fbin", np.concatenate(dist_parts).astype(np.float32))
    info = {"truth": {"depth": DEPTH, "seconds": round(time.perf_counter() - t0, 1)}}
    write_info(info)
    return info


def workloads(seed: int = WORKLOAD_SEED) -> dict[str, Any]:
    """Filtered-search workloads from the papers' own metadata (D-063).

    One JSON line per (query, predicate), in bench_filter's format; ``level`` is the
    bucket of the predicate's actual selectivity (as for YFCC, section 5.3).

    * ``cat-own``: the query paper's primary category. Positively correlated: a
      title's nearest abstracts are mostly in its own field.
    * ``cat-rand``: a category drawn uniformly from those with at least 10 papers,
      independent of the query.
    * ``date-rand``: for each level s, a window of first-version dates holding about
      s of the base, at a uniformly random position.
    * ``date-own``: the same widths, centred on the query paper's own date. Weakly
      positively correlated: topics drift over time.
    """
    out = out_dir() / "filters"
    meta = json.loads((out / "categories.json").read_text(encoding="utf-8"))
    counts = np.array(meta["counts"], dtype=np.int64)
    primary = np.array(meta["query_primary"], dtype=np.int64)
    qdays = np.array(meta["query_days"], dtype=np.int64)
    days = np.fromfile(out / "values-date.i64bin", dtype="<i8", offset=8)
    if days.size != BASE:
        raise ValueError("values-date.i64bin has the wrong size")
    order = np.sort(days)
    rng = np.random.default_rng(seed)
    drawable = np.flatnonzero(counts >= MIN_CATEGORY)

    def in_range(lo: int, hi: int) -> int:
        return int(np.searchsorted(order, hi, "right") - np.searchsorted(order, lo, "left"))

    def window(centre_rank: int, width: int) -> tuple[int, int]:
        lo = min(max(0, centre_rank - width // 2), BASE - width)
        return int(order[lo]), int(order[lo + width - 1])

    lines: dict[str, list[dict[str, Any]]] = {
        "cat-own": [],
        "cat-rand": [],
        "date-rand": [],
        "date-own": [],
    }
    for q in range(QUERIES):
        p = int(primary[q])
        if p >= 0 and counts[p] >= MIN_CATEGORY:
            lines["cat-own"].append(
                {"q": q, "level": bucket(counts[p] / BASE), "any_of": [p]}
            )
        c = int(rng.choice(drawable))
        lines["cat-rand"].append({"q": q, "level": bucket(counts[c] / BASE), "any_of": [c]})
        own_rank = int(np.searchsorted(order, qdays[q]))
        for s in LEVELS:
            width = max(1, round(s * BASE))
            for name, centre in (
                ("date-rand", int(rng.integers(0, BASE))),
                ("date-own", own_rank),
            ):
                lo, hi = window(centre, width)
                lines[name].append(
                    {"q": q, "level": bucket(in_range(lo, hi) / BASE), "range": [lo, hi]}
                )
    for name, entries in lines.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in entries:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary: dict[str, Any] = {"seed": seed, "calib": CALIB, "min_category": MIN_CATEGORY}
    for name, entries in lines.items():
        levels: dict[str, int] = {}
        for row in entries:
            levels[str(row["level"])] = levels.get(str(row["level"]), 0) + 1
        summary[name] = {"lines": len(entries), "per_level": levels}
    (out / "manifest.json").write_text(
        json.dumps(
            {
                **summary,
                "sha256": {
                    f: sha256_file(out / f)
                    for f in sorted(
                        ["labels.spmat", "values-date.i64bin", "categories.json"]
                        + [f"{n}.jsonl" for n in lines]
                    )
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    e = sub.add_parser("embed")
    e.add_argument("--batch-size", type=int, default=128)
    t = sub.add_parser("truth")
    t.add_argument("--threads", type=int, default=0)
    sub.add_parser("workloads")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        info = prepare()
    elif args.command == "embed":
        info = embed(args.batch_size)
    elif args.command == "truth":
        info = truth(args.threads)
    else:
        info = workloads()
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
