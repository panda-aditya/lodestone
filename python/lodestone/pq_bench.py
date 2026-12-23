"""Product quantization against FAISS IVF-PQ: memory and speed against recall (D-067).

Usage (in WSL2, on an idle laptop; ``scripts/pq_sweep.sh`` pins the core and logs load)::

    python -m lodestone.pq_bench run sift-128-euclidean OUT_DIR
    python -m lodestone.pq_bench record OUT_DIR
    python -m lodestone.pq_bench report OUT_DIR

``run`` writes one JSON line per measured point to OUT_DIR/DATASET.jsonl, with the UTC
window of its timed passes. ``record`` checks every window against OUT_DIR/load.csv
(D-043), lists points to re-measure (``run --only FILE``), and records the rest in the
trial registry. ``report`` prints the Pareto table.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone.binfile import read_bin
from lodestone.hnsw_repro import load_during, load_samples, parse_utc
from lodestone.manifest import data_dir
from lodestone.registry import Registry, code_version

K = 10
M_GRAPH = 16
EF_CONSTRUCTION = 200
SEED = 0
BUILD_THREADS = 8
TRAIN_SIZE = 100_000
ITERATIONS = 25
EFS = (10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
NLIST = 4096
NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
REFINE = 10  # IndexRefineFlat k_factor: re-rank K * REFINE candidates
REPEATS = 3
SHORT_PASS = 1_000
SLOW_SECONDS = 1.0
SUBQUANTIZERS = {
    "sift-128-euclidean": (16, 32, 64),
    "glove-100-angular": (10, 20, 50),
    "arxiv-1m": (48, 96, 192),
}
REMEASURE = "remeasure"

# search(queries, threads) -> ids
Search = Callable[[npt.NDArray[np.float32], int], npt.NDArray[np.int64]]


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def dataset(name: str) -> tuple[Any, npt.NDArray[np.float32], npt.NDArray[np.float32], Any]:
    from lodestone import _core

    folder = data_dir() / name
    info_path = folder / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    # The ANN-benchmarks sets name their metric; arXiv (bge embeddings) is cosine.
    metric_name = info.get("metric", "l2" if name.startswith("sift") else "cosine")
    metric = {
        "euclidean": _core.Metric.L2,
        "l2": _core.Metric.L2,
        "angular": _core.Metric.COSINE,
        "cosine": _core.Metric.COSINE,
    }[metric_name]
    base = np.asarray(read_bin(folder / "base.fbin", mmap=True), dtype=np.float32)
    queries = np.asarray(read_bin(folder / "query.fbin"), dtype=np.float32)
    gt = np.asarray(read_bin(folder / "gt.ibin"))[:, :K]
    return metric, base, queries, gt


def recall(ids: npt.NDArray[np.int64], gt: npt.NDArray[Any]) -> float:
    hits = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids[:, :K], gt, strict=True))
    return float(hits) / float(gt.shape[0] * K)


def cpus(variable: str) -> set[int] | None:
    text = os.environ.get(variable)
    return {int(c) for c in text.split(",")} if text else None


def pin(which: set[int] | None) -> None:
    """Moves this process to the given logical CPUs (Linux only; elsewhere a no-op)."""
    if which is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, which)


def measure(
    search: Search, queries: npt.NDArray[np.float32], gt: npt.NDArray[Any]
) -> dict[str, Any]:
    """Recall over every query, then the speed of one core (D-070).

    ``search(queries, threads)`` returns ids. Recall is scored on all queries, searched
    untimed on the build CPUs: neither library's results depend on the thread count. A
    timed pass is all the queries, or the first SHORT_PASS of them for a setting so slow
    that those alone take SLOW_SECONDS. The slow-check pass also warms the caches.
    """
    ids = search(queries, BUILD_THREADS)
    pin(cpus("LODESTONE_SEARCH_CPU"))
    try:
        start = utc_now()
        t0 = time.perf_counter()
        search(queries[:SHORT_PASS], 1)
        slow = time.perf_counter() - t0 >= SLOW_SECONDS
        batch = queries[:SHORT_PASS] if slow else queries
        seconds = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            search(batch, 1)
            seconds.append(time.perf_counter() - t0)
        end = utc_now()
    finally:
        pin(cpus("LODESTONE_BUILD_CPUS"))
    return {
        "recall@10": recall(ids, gt),
        "qps": batch.shape[0] / statistics.median(seconds),
        "timed_queries": int(batch.shape[0]),
        "utc_start": start,
        "utc_end": end,
    }


def graph(name: str, metric: Any, base: npt.NDArray[np.float32]) -> Any:
    """The dataset's HNSW graph (D-067), built once and kept beside the data."""
    from lodestone import _core

    path = data_dir() / name / "pq" / f"hnsw-M{M_GRAPH}-efc{EF_CONSTRUCTION}.bin"
    if path.exists():
        return _core.HnswIndex.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    index = _core.HnswIndex(
        base.shape[1],
        metric,
        M=M_GRAPH,
        ef_construction=EF_CONSTRUCTION,
        seed=SEED,
        capacity=base.shape[0],
    )
    t0 = time.perf_counter()
    index.add(base, threads=BUILD_THREADS)
    print(json.dumps({"built": name, "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    index.save(path)
    return index


def lodestone_points(
    name: str, metric: Any, queries: npt.NDArray[np.float32], gt: npt.NDArray[Any], only: set[str]
) -> Iterator[dict[str, Any]]:
    from lodestone import _core

    base_index = graph(name, metric, read_full(name))
    point_base = {"dataset": name, "M": M_GRAPH, "ef_construction": EF_CONSTRUCTION}
    for ef in EFS:
        key = f"hnsw-ef{ef}"
        if only and key not in only:
            continue

        def search_full(
            q: npt.NDArray[np.float32], threads: int, ef: int = ef
        ) -> npt.NDArray[np.int64]:
            ids: npt.NDArray[np.int64] = base_index.search(q, K, ef, threads=threads)[0]
            return ids

        result = measure(search_full, queries, gt)
        yield {
            **point_base,
            "key": key,
            "method": "hnsw",
            "ef": ef,
            "search_bytes": int(base_index.memory_bytes()),
            "rerank_bytes": 0,
            **result,
        }
    for m in SUBQUANTIZERS[name]:
        keys = [f"hnsw-pq{m}-ef{ef}-r{r}" for ef in EFS for r in (0, ef)]
        if only and not any(k in only for k in keys):
            continue
        t0 = time.perf_counter()
        pq = _core.ProductQuantizer.train(
            base_index, m=m, iterations=ITERATIONS, train_size=TRAIN_SIZE, seed=SEED, threads=8
        )
        index = _core.PqIndex(base_index, pq, threads=8)
        train_seconds = time.perf_counter() - t0
        for ef in EFS:
            for rerank in (0, ef):
                key = f"hnsw-pq{m}-ef{ef}-r{rerank}"
                if only and key not in only:
                    continue

                def search_codes(
                    q: npt.NDArray[np.float32],
                    threads: int,
                    ef: int = ef,
                    rerank: int = rerank,
                    ix: Any = index,
                ) -> npt.NDArray[np.int64]:
                    ids: npt.NDArray[np.int64] = ix.search(q, K, ef, rerank, threads=threads)[0]
                    return ids

                result = measure(search_codes, queries, gt)
                yield {
                    **point_base,
                    "key": key,
                    "method": "hnsw-pq",
                    "m": m,
                    "ef": ef,
                    "rerank": rerank,
                    "search_bytes": int(index.search_bytes),
                    "rerank_bytes": int(index.rerank_bytes) if rerank else 0,
                    "train_encode_seconds": round(train_seconds, 1),
                    **result,
                }
        del pq, index  # each holds its own copy of the vectors: free it before the next


def read_full(name: str) -> npt.NDArray[np.float32]:
    return np.asarray(read_bin(data_dir() / name / "base.fbin", mmap=True), dtype=np.float32)


def training_sample(base: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    # The same rule as the engine's own sampler is not needed for a fair comparison;
    # a seeded uniform sample of the same size is (D-067).
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(base.shape[0], size=min(TRAIN_SIZE, base.shape[0]), replace=False))
    return np.ascontiguousarray(base[pick])


def faiss_points(
    name: str, metric: Any, queries: npt.NDArray[np.float32], gt: npt.NDArray[Any], only: set[str]
) -> Iterator[dict[str, Any]]:
    import faiss

    from lodestone import _core

    faiss.omp_set_num_threads(BUILD_THREADS)
    cosine = metric == _core.Metric.COSINE
    base = np.array(read_full(name), dtype=np.float32)
    q = np.array(queries, dtype=np.float32)
    if cosine:
        faiss.normalize_L2(base)
        faiss.normalize_L2(q)
    faiss_metric = faiss.METRIC_INNER_PRODUCT if cosine else faiss.METRIC_L2
    d = base.shape[1]
    sample = training_sample(base)
    for m in SUBQUANTIZERS[name]:
        keys = [f"ivfpq{m}-np{p}-{r}" for p in NPROBES for r in ("raw", "refine")]
        if only and not any(k in only for k in keys):
            continue
        quantizer = faiss.IndexFlat(d, faiss_metric)
        ivf = faiss.IndexIVFPQ(quantizer, d, NLIST, m, 8, faiss_metric)
        ivf.cp.seed = SEED
        ivf.pq.cp.seed = SEED
        t0 = time.perf_counter()
        ivf.train(sample)
        ivf.add(base)
        train_seconds = time.perf_counter() - t0
        refine = faiss.IndexRefineFlat(ivf, faiss.swig_ptr(base))
        refine.k_factor = REFINE
        code_bytes = ivf.ntotal * (m + 8)  # code and 8-byte id per vector
        search_bytes = code_bytes + NLIST * d * 4 + m * 256 * (d // m) * 4
        for nprobe in NPROBES:
            ivf.nprobe = nprobe
            for variant, index in (("raw", ivf), ("refine", refine)):
                key = f"ivfpq{m}-np{nprobe}-{variant}"
                if only and key not in only:
                    continue

                def search(
                    batch: npt.NDArray[np.float32], threads: int, index: Any = index
                ) -> npt.NDArray[np.int64]:
                    faiss.omp_set_num_threads(threads)
                    ids: npt.NDArray[np.int64] = index.search(batch, K)[1]
                    return ids

                result = measure(search, q, gt)
                yield {
                    "dataset": name,
                    "key": key,
                    "method": "ivf-pq" if variant == "raw" else "ivf-pq-refine",
                    "m": m,
                    "nlist": NLIST,
                    "nprobe": nprobe,
                    "search_bytes": int(search_bytes),
                    "rerank_bytes": int(base.nbytes) if variant == "refine" else 0,
                    "train_encode_seconds": round(train_seconds, 1),
                    "faiss_version": faiss.__version__,
                    **result,
                }
        faiss.omp_set_num_threads(BUILD_THREADS)


def run(name: str, out: Path, only_file: Path | None, methods: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pin(cpus("LODESTONE_BUILD_CPUS"))
    only: set[str] = set()
    if only_file is not None:
        only = {
            line.strip()
            for line in only_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        out = out / REMEASURE
        out.mkdir(exist_ok=True)
    metric, _, queries, gt = dataset(name)
    sinks = []
    if "lodestone" in methods:
        sinks.append(lodestone_points(name, metric, queries, gt, only))
    if "faiss" in methods:
        sinks.append(faiss_points(name, metric, queries, gt, only))
    with (out / f"{name}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for sink in sinks:
            for point in sink:
                f.write(json.dumps(point) + "\n")
                f.flush()
                print(
                    json.dumps({k: point[k] for k in ("key", "recall@10", "qps", "search_bytes")}),
                    flush=True,
                )


def points(out: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """All points of a run, with re-measured points replacing the originals."""
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for folder in (out, out / REMEASURE):
        for path in sorted(folder.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p = json.loads(line)
                    result[(p["dataset"], p["key"])] = p
    return result


def flagged(out: Path) -> dict[str, list[str]]:
    samples = load_samples(out)
    remeasured = load_samples(out / REMEASURE) if (out / REMEASURE).exists() else []
    result: dict[str, list[str]] = {}
    for (name, key), p in sorted(points(out).items()):
        in_remeasure = (out / REMEASURE / f"{name}.jsonl").exists() and any(
            json.loads(line)["key"] == key
            for line in (out / REMEASURE / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        load = load_during(
            remeasured if in_remeasure else samples,
            parse_utc(p["utc_start"]),
            parse_utc(p["utc_end"]),
        )
        if load is not None and load["flagged"]:
            result.setdefault(name, []).append(key)
    return result


def record(out: Path) -> None:
    bad = flagged(out)
    if bad:
        for name, keys in bad.items():
            path = out / f"flagged-{name}.txt"
            path.write_text("\n".join(keys) + "\n", encoding="utf-8", newline="\n")
            print(
                f"{name}: {len(keys)} points ran under outside load; re-measure with --only {path}"
            )
        return
    reg = Registry()
    version = code_version()
    for (name, key), p in sorted(points(out).items()):
        config = {
            k: v
            for k, v in p.items()
            if k not in {"recall@10", "qps", "utc_start", "utc_end", "train_encode_seconds"}
        }
        config["study"] = "pq"
        config["k"] = K
        reg.record_run(
            f"pq-{name}-{key}",
            config,
            {"recall@10": p["recall@10"], "qps": p["qps"]},
            version,
        )
    print(f"recorded {len(points(out))} points")


LEVELS = (0.8, 0.9, 0.95, 0.99)


def pareto(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Points no other point beats on both recall and QPS."""
    rows = sorted(rows, key=lambda r: (-r["recall@10"], -r["qps"]))
    front: list[dict[str, Any]] = []
    best_qps = -1.0
    for r in rows:
        if r["qps"] > best_qps:
            front.append(r)
            best_qps = r["qps"]
    return sorted(front, key=lambda r: r["recall@10"])


def families(out: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Points by dataset and by method and code size."""
    by: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (name, _), p in points(out).items():
        family = p["method"] + (f" m={p['m']}" if "m" in p else "")
        if p["method"] == "hnsw-pq":
            family += " re-rank" if p.get("rerank") else " codes only"
        by.setdefault((name, family), []).append(p)
    return dict(sorted(by.items()))


def summary(out: Path) -> dict[str, Any]:
    """Every family's Pareto front and bytes per vector, and its QPS at each recall level."""
    rows = []
    for (name, family), points_ in families(out).items():
        n = vectors_in(name)
        front = pareto(points_)
        first = points_[0]
        rows.append(
            {
                "dataset": name,
                "family": family,
                "method": first["method"],
                "m": first.get("m"),
                "rerank": bool(first["rerank_bytes"]),
                "search_bytes_per_vector": round(first["search_bytes"] / n, 1),
                "rerank_bytes_per_vector": round(first["rerank_bytes"] / n, 1),
                "best_recall": max(p["recall@10"] for p in points_),
                "front": [[p["recall@10"], p["qps"], p.get("nprobe", p.get("ef"))] for p in front],
                "qps_at": {
                    f"{level:.2f}": max(
                        (p["qps"] for p in points_ if p["recall@10"] >= level), default=None
                    )
                    for level in LEVELS
                },
            }
        )
    return {"levels": list(LEVELS), "families": rows}


def report(out: Path) -> str:
    """Writes summary.json and returns it as a table: at each recall level, the fastest setting."""
    result = summary(out)
    text = json.dumps(result, indent=1) + "\n"
    (out / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    lines = [
        "| Dataset | Method | Recall@10 ≥ | QPS | Setting "
        "| Search bytes/vector | Re-rank bytes/vector |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for f in result["families"]:
        for level in LEVELS:
            ok = [point for point in f["front"] if point[0] >= level]
            if not ok:
                continue
            _, qps, setting = max(ok, key=lambda x: x[1])
            knob = "nprobe" if f["method"].startswith("ivf") else "ef"
            lines.append(
                f"| {f['dataset']} | {f['family']} | {level:.2f} | {qps:,.0f} | {knob} {setting} | "
                f"{f['search_bytes_per_vector']:.0f} | {f['rerank_bytes_per_vector']:.0f} |"
            )
    return "\n".join(lines)


def vectors_in(name: str) -> int:
    from lodestone.binfile import read_header

    rows, _ = read_header(data_dir() / name / "base.fbin")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("name", choices=sorted(SUBQUANTIZERS))
    r.add_argument("out", type=Path)
    r.add_argument("--only", type=Path, default=None)
    r.add_argument("--methods", default="lodestone,faiss")
    c = sub.add_parser("record")
    c.add_argument("out", type=Path)
    p = sub.add_parser("report")
    p.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.name, args.out, args.only, args.methods)
    elif args.command == "record":
        record(args.out)
    else:
        print(report(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
