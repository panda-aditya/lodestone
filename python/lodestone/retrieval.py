"""End-to-end retrieval on BEIR through Lodestone, against exact search (D-061).

Usage (in WSL2, after ``lodestone.embed``)::

    python -m lodestone.retrieval run scifact --tag base
    python -m lodestone.retrieval report --tag base

For one dataset and one set of embeddings, ``run``:

1. ranks the corpus for every test query by exact cosine similarity (brute force,
   ``lodestone._core.exact_knn``), the reference;
2. builds Lodestone's HNSW index (seeded, single-threaded, so byte-identical) and ranks
   again at each ef of a fixed sweep;
3. scores nDCG@10 and recall@100 per query (:mod:`lodestone.metrics`), and compares
   each engine setting with exact search by a paired bootstrap over queries;
4. records every setting as a trial (study ``beir-<tag>``) before writing the results
   to ``results/retrieval/<tag>/<name>.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone import beir, metrics
from lodestone.binfile import read_bin
from lodestone.manifest import data_dir
from lodestone.registry import Registry, code_version

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "retrieval"
DEPTH = 100
M = 32
EF_CONSTRUCTION = 200
SEED = 0
EF_SWEEP = (100, 128, 160, 200, 256, 400, 512)
# D-061: the setting judged against exact search, fixed before any measurement.
EF_JUDGED = 256
TOLERANCE = 0.005
SPLIT = "test"


def rankings(
    ids: npt.NDArray[np.int64], doc_ids: list[str], query_ids: list[str]
) -> dict[str, list[str]]:
    return {
        q: [doc_ids[int(i)] for i in row if i >= 0] for q, row in zip(query_ids, ids, strict=True)
    }


def overlap(a: npt.NDArray[np.int64], b: npt.NDArray[np.int64]) -> float:
    """Mean share of the exact top-`DEPTH` ids that the engine also returned."""
    return float(np.mean([len(set(x) & set(y)) / len(x) for x, y in zip(a, b, strict=True)]))


def score(rank: dict[str, list[str]], qrels: metrics.Qrels) -> dict[str, npt.NDArray[np.float64]]:
    _, nd = metrics.per_query(rank, qrels, "ndcg", 10)
    _, rc = metrics.per_query(rank, qrels, "recall", DEPTH)
    return {"ndcg@10": nd, "recall@100": rc}


def run(name: str, tag: str, threads: int) -> dict[str, Any]:
    from lodestone import _core

    data = beir.load(name)
    folder = data_dir() / "beir" / name / tag
    corpus = np.asarray(read_bin(folder / "corpus.fbin"), dtype=np.float32)
    all_queries = np.asarray(read_bin(folder / "queries.fbin"), dtype=np.float32)
    query_ids_all = (folder / "queries.txt").read_text(encoding="utf-8").split()
    row_of = {q: i for i, q in enumerate(query_ids_all)}
    qrels = data.qrels[SPLIT]
    query_ids = metrics.scored_queries(qrels)
    query_ids = [q for q in query_ids if q in row_of]
    queries = all_queries[[row_of[q] for q in query_ids]]
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    exact_ids, _ = _core.exact_knn(corpus, queries, _core.Metric.COSINE, DEPTH, threads)
    t_exact = time.perf_counter() - t0
    exact_rank = rankings(exact_ids, data.doc_ids, query_ids)
    exact_scores = score(exact_rank, qrels)

    t0 = time.perf_counter()
    index = _core.HnswIndex(
        corpus.shape[1],
        _core.Metric.COSINE,
        M=M,
        ef_construction=EF_CONSTRUCTION,
        seed=SEED,
        capacity=corpus.shape[0],
    )
    index.add(corpus, threads=1)
    t_build = time.perf_counter() - t0

    reg = Registry()
    base_config = {
        "study": f"beir-{tag}",
        "dataset": name,
        "split": SPLIT,
        "embeddings_sha256": info["sha256"]["corpus.fbin"],
        "queries_sha256": info["sha256"]["queries.fbin"],
        "M": M,
        "ef_construction": EF_CONSTRUCTION,
        "seed": SEED,
        "depth": DEPTH,
    }
    exact_metrics = {k: float(v.mean()) for k, v in exact_scores.items()}
    reg.record_run(
        f"beir-{tag}-{name}-exact",
        {**base_config, "method": "exact"},
        exact_metrics,
        code_version(),
    )

    settings: list[dict[str, Any]] = []
    for ef in EF_SWEEP:
        t0 = time.perf_counter()
        ids, _ = index.search(queries, DEPTH, ef, threads)
        seconds = time.perf_counter() - t0
        sc = score(rankings(ids, data.doc_ids, query_ids), qrels)
        comparison = {k: metrics.paired_bootstrap(exact_scores[k], sc[k], seed=SEED) for k in sc}
        ann = overlap(exact_ids, ids)
        row: dict[str, Any] = {
            "ef": ef,
            "ann_recall@100": ann,
            "seconds": round(seconds, 3),
            **{k: comparison[k] for k in sc},
        }
        trial_metrics: dict[str, float] = {
            "ann_recall@100": ann,
            **{f"{k}": comparison[k]["mean_b"] for k in sc},
            **{f"delta_{k}": comparison[k]["delta"] for k in sc},
        }
        reg.record_run(
            f"beir-{tag}-{name}-hnsw-ef{ef}",
            {**base_config, "method": "hnsw", "ef": ef},
            trial_metrics,
            code_version(),
        )
        settings.append(row)

    judged = next(s for s in settings if s["ef"] == EF_JUDGED)
    verdict = all(abs(judged[k]["delta"]) <= TOLERANCE for k in exact_scores)
    result: dict[str, Any] = {
        "dataset": name,
        "tag": tag,
        "split": SPLIT,
        "queries": len(query_ids),
        "documents": int(corpus.shape[0]),
        "embedding": {k: info[k] for k in ("model_dir", "fp16", "max_tokens", "sha256")},
        "exact": {**exact_metrics, "seconds": round(t_exact, 3)},
        "index": {
            "M": M,
            "ef_construction": EF_CONSTRUCTION,
            "seed": SEED,
            "build_seconds": round(t_build, 1),
            "memory_bytes": index.memory_bytes(),
        },
        "settings": settings,
        "criterion": {"ef": EF_JUDGED, "tolerance": TOLERANCE, "pass": verdict},
        "code_version": code_version(),
    }
    out = RESULTS / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def report(tag: str) -> str:
    lines = [
        "| Dataset | Queries | Exact nDCG@10 | Exact R@100 | ef | ANN recall@100 "
        "| nDCG@10 Δ [95% CI] | R@100 Δ [95% CI] | Pass |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for name in beir.NAMES:
        path = RESULTS / tag / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        s = next(x for x in r["settings"] if x["ef"] == r["criterion"]["ef"])

        def ci(m: dict[str, float]) -> str:
            return f"{m['delta']:+.4f} [{m['ci_low']:+.4f}, {m['ci_high']:+.4f}]"

        lines.append(
            f"| {name} | {r['queries']} | {r['exact']['ndcg@10']:.4f} | "
            f"{r['exact']['recall@100']:.4f} | {s['ef']} | {s['ann_recall@100']:.4f} | "
            f"{ci(s['ndcg@10'])} | {ci(s['recall@100'])} | "
            f"{'yes' if r['criterion']['pass'] else 'no'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("name", choices=beir.NAMES)
    r.add_argument("--tag", default="base")
    r.add_argument("--threads", type=int, default=0)
    p = sub.add_parser("report")
    p.add_argument("--tag", default="base")
    args = parser.parse_args(argv)
    if args.command == "run":
        res = run(args.name, args.tag, args.threads)
        print(json.dumps({k: res[k] for k in ("dataset", "exact", "criterion")}, indent=2))
    else:
        print(report(args.tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
