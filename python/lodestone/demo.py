"""Exports the report site's in-browser demo: a small filtered index of arXiv papers.

Usage (in WSL2, after ``lodestone.arxiv`` has prepared and embedded the set)::

    python -m lodestone.demo OUT_DIR        # normally site/public/demo

The demo holds the first PAPERS papers of the arXiv set, which is in hash order, so they
are a random sample. To keep the download small each vector is stored as int8 (scaled by
its own largest component), and the index is built from exactly those rounded vectors. The
graph file is the index file without its vectors and checksum; the browser puts the two
back together (site/wasm/bindings.cpp) and must arrive at the same checksum.

Files: ``vectors.bin`` and ``queries.bin`` (int8, row-major), ``graph.bin``,
``meta.json`` (titles, categories, dates, preset queries) and ``expected.json``: the
native engine's answers for every preset query, filter and plan, which
``site/wasm/check.mjs`` compares with the WebAssembly build's.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

PAPERS = 10_000
QUERIES = 60
M = 16
EF_CONSTRUCTION = 200
SEED = 0
K = 10
EF = 64
HEADER_BYTES = 56  # include/lodestone/hnsw.hpp, index file format
CHECKSUM_BYTES = 8
PLANS = ("AUTO", "EXACT", "TRAVERSE", "NAVIGATE")
# The planner's thresholds for a collection this small. They are for illustration, not fitted.
PLANNER = {"exactThreshold": 200, "probeLimit": 200, "navigateRate": 0.3}


@dataclass
class Papers:
    """What the demo needs, however it was obtained."""

    vectors: npt.NDArray[np.float32]
    titles: list[str]
    ids: list[str]
    labels: list[list[int]]
    names: list[str]
    days: list[int]
    query_vectors: npt.NDArray[np.float32]
    query_titles: list[str]
    query_ids: list[str]
    query_label: list[int]


def quantize(x: npt.NDArray[np.float32]) -> npt.NDArray[np.int8]:
    """Rounds each row to int8, scaled so its largest component is 127."""
    scale = 127.0 / np.abs(x).max(axis=1, keepdims=True)
    return np.rint(x * scale).astype(np.int8)


def split_index(blob: bytes, n: int, dim: int) -> bytes:
    """The index file without its vectors and checksum."""
    max_links = int.from_bytes(blob[24:28], "little")
    links = 4 * (1 + max_links)
    record = links + 4 * dim
    nodes = np.frombuffer(blob, np.uint8, count=n * record, offset=HEADER_BYTES).reshape(n, record)
    rest = blob[HEADER_BYTES + n * record : -CHECKSUM_BYTES]
    return blob[:HEADER_BYTES] + nodes[:, :links].tobytes() + rest


def export(papers: Papers, out: Path) -> dict[str, Any]:
    from lodestone import _core

    out.mkdir(parents=True, exist_ok=True)
    vectors, queries = quantize(papers.vectors), quantize(papers.query_vectors)
    n, dim = vectors.shape
    index = _core.HnswIndex(
        dim, _core.Metric.COSINE, M=M, ef_construction=EF_CONSTRUCTION, seed=SEED, capacity=n
    )
    index.add(vectors.astype(np.float32), threads=1)
    blob = index.serialize()
    (out / "vectors.bin").write_bytes(vectors.tobytes())
    (out / "queries.bin").write_bytes(queries.tobytes())
    (out / "graph.bin").write_bytes(split_index(blob, n, dim))

    offsets = np.cumsum([0] + [len(x) for x in papers.labels])
    flat = [label for row in papers.labels for label in row]
    meta = {
        "papers": n,
        "dim": dim,
        "m": M,
        "efConstruction": EF_CONSTRUCTION,
        "ids": papers.ids,
        "titles": papers.titles,
        "days": papers.days,
        "names": papers.names,
        "offsets": offsets.tolist(),
        "labels": flat,
        "queries": [
            {"id": i, "title": t, "label": c}
            for i, t, c in zip(
                papers.query_ids, papers.query_titles, papers.query_label, strict=True
            )
        ],
        "planner": PLANNER,
    }
    text = json.dumps(meta, separators=(",", ":"), ensure_ascii=False) + "\n"
    (out / "meta.json").write_text(text, encoding="utf-8", newline="\n")

    attributes = _core.FilterIndex(
        label_offsets=offsets.astype(np.int64),
        labels=np.array(flat, dtype=np.uint32),
        values=np.array(papers.days, dtype=np.int64),
    )
    ordered = sorted(papers.days)
    recent = (ordered[int(0.8 * n)], ordered[-1])
    cases = []
    for q, label in enumerate(papers.query_label):
        for any_of, span in ((None, None), (label, None), (None, recent), (label, recent)):
            for plan in PLANS:
                params = _core.FilterSearchParams()
                params.exact_threshold = int(PLANNER["exactThreshold"])
                params.probe_limit = float(PLANNER["probeLimit"])
                params.navigate_rate = float(PLANNER["navigateRate"])
                params.force = getattr(_core.FilterPlan, plan)
                ids, dists = index.search_filtered(
                    queries[q : q + 1].astype(np.float32),
                    K,
                    EF,
                    attributes,
                    any_of=None if any_of is None else [any_of],
                    range=span,
                    params=params,
                    threads=1,
                )
                found = ids[0] >= 0
                cases.append(
                    {
                        "q": q,
                        "label": -1 if any_of is None else any_of,
                        "range": span,
                        "plan": plan.lower(),
                        "ids": ids[0][found].tolist(),
                        "distances": [float(d) for d in dists[0][found]],
                    }
                )
    expected = {
        "checksum": f"0x{int.from_bytes(blob[-CHECKSUM_BYTES:], 'little'):016x}",
        "k": K,
        "ef": EF,
        "cases": cases,
    }
    (out / "expected.json").write_text(
        json.dumps(expected, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    return {
        "papers": n,
        "checksum": expected["checksum"],
        "cases": len(cases),
        "bytes": {f.name: f.stat().st_size for f in sorted(out.iterdir()) if f.is_file()},
    }


def arxiv_papers(papers: int = PAPERS, queries: int = QUERIES) -> Papers:
    import pyarrow.parquet as pq

    from lodestone import arxiv
    from lodestone.binfile import read_bin

    folder = arxiv.out_dir()
    with (folder / "base.jsonl").open(encoding="utf-8") as f:
        ids = [json.loads(next(f))["id"] for _ in range(papers)]
    with (folder / "query.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(next(f)) for _ in range(queries)]
    wanted = set(ids)
    found: dict[str, tuple[str, list[str]]] = {}
    for path in arxiv.parquet_files():
        table = pq.read_table(path, columns=["id", "title", "categories"])
        for row in table.to_pylist():
            if str(row["id"]) in wanted:
                found[str(row["id"])] = (arxiv.clean(row["title"]), row["categories"].split())
    meta = json.loads((folder / "filters" / "categories.json").read_text(encoding="utf-8"))
    label_of = {name: i for i, name in enumerate(meta["names"])}
    days = np.fromfile(folder / "filters" / "values-date.i64bin", dtype="<i8", offset=8)
    return Papers(
        vectors=np.array(read_bin(folder / "base.fbin", mmap=True)[:papers], dtype=np.float32),
        titles=[found[i][0] for i in ids],
        ids=ids,
        labels=[sorted({label_of[c] for c in found[i][1]}) for i in ids],
        names=meta["names"],
        days=days[:papers].tolist(),
        query_vectors=np.array(read_bin(folder / "query.fbin")[:queries], dtype=np.float32),
        query_titles=[r["text"] for r in rows],
        query_ids=[r["id"] for r in rows],
        query_label=[int(x) for x in meta["query_primary"][:queries]],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(export(arxiv_papers(), args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
