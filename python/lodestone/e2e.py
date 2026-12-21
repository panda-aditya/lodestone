"""The end-to-end loop: what the engine's approximations cost retrieval quality (D-066).

Usage (in WSL2, after ``lodestone.embed`` for the tag)::

    python -m lodestone.e2e filtered trec-covid --tag base
    python -m lodestone.e2e pq trec-covid --tag base
    python -m lodestone.e2e report --tag base

``lodestone.retrieval`` already measures nDCG@10 and recall@100 against the engine's
recall (its ef sweep). This module adds filters: for each selectivity s, a random s of
the corpus is allowed (seeded, the same set for every query), relevance judgments are
restricted to allowed documents, and each method's filtered top 100 is scored against
exact filtered search (brute force over the allowed documents):

* ``planner``: Lodestone's planner v2 with parameters fixed in D-066;
* ``navigate``: the plan that is hnswlib's filter callback (stock HNSW filtering);
* ``traverse``: the two-hop ACORN-style walk on its own.

Queries with no allowed relevant document are dropped at that selectivity.

``pq`` measures product quantization the same way (D-069): the graph of D-061 searched
on codes at ef 256, with and without an exact re-rank of the beam, against exact search.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone import beir, metrics
from lodestone.binfile import read_bin
from lodestone.manifest import data_dir
from lodestone.registry import Registry, code_version
from lodestone.retrieval import EF_CONSTRUCTION, EF_JUDGED, SEED, SPLIT, M, rankings

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "e2e"
DEPTH = 100
SELECTIVITIES = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
FILTER_SEED = 20261222
# D-066: planner v2's parameters for the BEIR loop, fixed before measurement.
PLANNER = {"exact_threshold": 2000, "probe_limit": 200.0, "navigate_rate": 0.3}
METHODS = ("planner", "navigate", "traverse")
# D-069: sub-quantizers for 768-d embeddings (16, 8 and 4 dimensions each), and re-rank
# depths: none, or the whole beam.
PQ_M = (48, 96, 192)
PQ_RERANK = (0, EF_JUDGED)
PQ_TRAIN = 100_000
PQ_ITERATIONS = 25


def allowed_set(n: int, s: float, seed: int) -> npt.NDArray[np.uint32]:
    rng = np.random.default_rng([seed, round(s * 1_000_000)])
    k = max(1, round(s * n))
    return np.sort(rng.choice(n, size=k, replace=False)).astype(np.uint32)


def params_for(core: Any, method: str) -> Any:
    p = core.FilterSearchParams()
    if method == "planner":
        p.exact_threshold = PLANNER["exact_threshold"]
        p.probe_limit = PLANNER["probe_limit"]
        p.navigate_rate = PLANNER["navigate_rate"]
    elif method == "navigate":
        p.force = core.FilterPlan.NAVIGATE
    elif method == "traverse":
        p.force = core.FilterPlan.TRAVERSE
    else:
        raise ValueError(method)
    return p


def filtered(name: str, tag: str, threads: int) -> dict[str, Any]:
    from lodestone import _core

    data = beir.load(name)
    folder = data_dir() / "beir" / name / tag
    corpus = np.asarray(read_bin(folder / "corpus.fbin"), dtype=np.float32)
    qids_all = (folder / "queries.txt").read_text(encoding="utf-8").split()
    row_of = {q: i for i, q in enumerate(qids_all)}
    all_queries = np.asarray(read_bin(folder / "queries.fbin"), dtype=np.float32)
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    n = corpus.shape[0]

    index = _core.HnswIndex(
        corpus.shape[1],
        _core.Metric.COSINE,
        M=M,
        ef_construction=EF_CONSTRUCTION,
        seed=SEED,
        capacity=n,
    )
    index.add(corpus, threads=1)
    reg = Registry()
    out_rows: list[dict[str, Any]] = []
    for s in SELECTIVITIES:
        allowed = allowed_set(n, s, FILTER_SEED)
        allowed_ids = {data.doc_ids[int(i)] for i in allowed}
        qrels = {
            q: {d: r for d, r in judged.items() if d in allowed_ids}
            for q, judged in data.qrels[SPLIT].items()
        }
        qids = [q for q in metrics.scored_queries(qrels) if q in row_of]
        if not qids:
            continue
        queries = all_queries[[row_of[q] for q in qids]]
        k = min(DEPTH, len(allowed))
        sub_ids, _ = _core.exact_knn(corpus[allowed], queries, _core.Metric.COSINE, k, threads)
        exact_ids = np.where(sub_ids >= 0, allowed[np.maximum(sub_ids, 0)].astype(np.int64), -1)
        exact_rank = rankings(exact_ids, data.doc_ids, qids)
        _, ex_nd = metrics.per_query(exact_rank, qrels, "ndcg", 10)
        _, ex_rc = metrics.per_query(exact_rank, qrels, "recall", DEPTH)
        row: dict[str, Any] = {
            "selectivity": s,
            "allowed": len(allowed),
            "queries": len(qids),
            "exact": {"ndcg@10": float(ex_nd.mean()), "recall@100": float(ex_rc.mean())},
        }
        for method in METHODS:
            ids, _ = index.search_allowed(
                queries, k, EF_JUDGED, allowed, params=params_for(_core, method), threads=threads
            )
            rank = rankings(ids, data.doc_ids, qids)
            _, nd = metrics.per_query(rank, qrels, "ndcg", 10)
            _, rc = metrics.per_query(rank, qrels, "recall", DEPTH)
            overlap = float(
                np.mean(
                    [
                        len(set(a[a >= 0]) & set(b[b >= 0])) / max(1, int((a >= 0).sum()))
                        for a, b in zip(exact_ids, ids, strict=True)
                    ]
                )
            )
            cmp_nd = metrics.paired_bootstrap(ex_nd, nd, seed=SEED)
            cmp_rc = metrics.paired_bootstrap(ex_rc, rc, seed=SEED)
            reg.record_run(
                f"e2e-{tag}-{name}-s{s:g}-{method}",
                {
                    "study": f"e2e-filtered-{tag}",
                    "dataset": name,
                    "split": SPLIT,
                    "selectivity": s,
                    "filter_seed": FILTER_SEED,
                    "method": method,
                    "ef": EF_JUDGED,
                    "M": M,
                    "ef_construction": EF_CONSTRUCTION,
                    "embeddings_sha256": info["sha256"]["corpus.fbin"],
                    **({k2: v for k2, v in PLANNER.items()} if method == "planner" else {}),
                },
                {
                    "ann_recall@100": overlap,
                    "ndcg@10": cmp_nd["mean_b"],
                    "recall@100": cmp_rc["mean_b"],
                    "delta_ndcg@10": cmp_nd["delta"],
                    "delta_recall@100": cmp_rc["delta"],
                },
                code_version(),
            )
            row[method] = {"ann_recall@100": overlap, "ndcg@10": cmp_nd, "recall@100": cmp_rc}
        out_rows.append(row)
        print(
            json.dumps(
                {
                    "s": s,
                    "q": len(qids),
                    "exact": row["exact"]["ndcg@10"],
                    **{m: round(row[m]["ndcg@10"]["delta"], 4) for m in METHODS},
                }
            ),
            flush=True,
        )
    result = {
        "dataset": name,
        "tag": tag,
        "split": SPLIT,
        "ef": EF_JUDGED,
        "planner": PLANNER,
        "filter_seed": FILTER_SEED,
        "rows": out_rows,
        "code_version": code_version(),
    }
    out = RESULTS / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}-filtered.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def load_tag(name: str, tag: str) -> tuple[Any, Any, dict[str, int], Any, dict[str, Any]]:
    data = beir.load(name)
    folder = data_dir() / "beir" / name / tag
    corpus = np.asarray(read_bin(folder / "corpus.fbin"), dtype=np.float32)
    qids_all = (folder / "queries.txt").read_text(encoding="utf-8").split()
    queries = np.asarray(read_bin(folder / "queries.fbin"), dtype=np.float32)
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    return data, corpus, {q: i for i, q in enumerate(qids_all)}, queries, info


def pq(name: str, tag: str, threads: int) -> dict[str, Any]:
    from lodestone import _core

    data, corpus, row_of, all_queries, info = load_tag(name, tag)
    qrels = data.qrels[SPLIT]
    qids = [q for q in metrics.scored_queries(qrels) if q in row_of]
    queries = all_queries[[row_of[q] for q in qids]]
    index = _core.HnswIndex(
        corpus.shape[1],
        _core.Metric.COSINE,
        M=M,
        ef_construction=EF_CONSTRUCTION,
        seed=SEED,
        capacity=corpus.shape[0],
    )
    index.add(corpus, threads=1)
    exact_ids, _ = _core.exact_knn(corpus, queries, _core.Metric.COSINE, DEPTH, threads)
    exact_rank = rankings(exact_ids, data.doc_ids, qids)
    _, ex_nd = metrics.per_query(exact_rank, qrels, "ndcg", 10)
    _, ex_rc = metrics.per_query(exact_rank, qrels, "recall", DEPTH)
    reg = Registry()
    rows: list[dict[str, Any]] = []
    for m in PQ_M:
        quantizer = _core.ProductQuantizer.train(
            index, m=m, iterations=PQ_ITERATIONS, train_size=PQ_TRAIN, seed=SEED, threads=threads
        )
        pqi = _core.PqIndex(index, quantizer, threads=threads)
        for rerank in PQ_RERANK:
            ids, _ = pqi.search(queries, DEPTH, EF_JUDGED, rerank, threads=threads)
            rank = rankings(ids, data.doc_ids, qids)
            _, nd = metrics.per_query(rank, qrels, "ndcg", 10)
            _, rc = metrics.per_query(rank, qrels, "recall", DEPTH)
            overlap = float(
                np.mean(
                    [
                        len(set(a.tolist()) & set(b.tolist())) / DEPTH
                        for a, b in zip(exact_ids, ids, strict=True)
                    ]
                )
            )
            cmp_nd = metrics.paired_bootstrap(ex_nd, nd, seed=SEED)
            cmp_rc = metrics.paired_bootstrap(ex_rc, rc, seed=SEED)
            reg.record_run(
                f"e2e-pq-{tag}-{name}-m{m}-r{rerank}",
                {
                    "study": f"e2e-pq-{tag}",
                    "dataset": name,
                    "split": SPLIT,
                    "m": m,
                    "rerank": rerank,
                    "ef": EF_JUDGED,
                    "M": M,
                    "ef_construction": EF_CONSTRUCTION,
                    "pq_train": PQ_TRAIN,
                    "pq_iterations": PQ_ITERATIONS,
                    "embeddings_sha256": info["sha256"]["corpus.fbin"],
                },
                {
                    "ann_recall@100": overlap,
                    "ndcg@10": cmp_nd["mean_b"],
                    "recall@100": cmp_rc["mean_b"],
                    "delta_ndcg@10": cmp_nd["delta"],
                    "delta_recall@100": cmp_rc["delta"],
                    "search_bytes_per_doc": pqi.search_bytes / corpus.shape[0],
                },
                code_version(),
            )
            row = {
                "m": m,
                "rerank": rerank,
                "ann_recall@100": overlap,
                "search_bytes_per_doc": pqi.search_bytes / corpus.shape[0],
                "ndcg@10": cmp_nd,
                "recall@100": cmp_rc,
            }
            rows.append(row)
            print(
                json.dumps(
                    {
                        "m": m,
                        "rerank": rerank,
                        "ann_recall@100": round(overlap, 4),
                        "delta_ndcg@10": round(cmp_nd["delta"], 4),
                        "ci": [round(cmp_nd["ci_low"], 4), round(cmp_nd["ci_high"], 4)],
                    }
                ),
                flush=True,
            )
    result = {
        "dataset": name,
        "tag": tag,
        "split": SPLIT,
        "ef": EF_JUDGED,
        "queries": len(qids),
        "exact": {"ndcg@10": float(ex_nd.mean()), "recall@100": float(ex_rc.mean())},
        "full_index_bytes_per_doc": index.memory_bytes() / corpus.shape[0],
        "rows": rows,
        "code_version": code_version(),
    }
    out = RESULTS / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}-pq.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def report_pq(tag: str) -> str:
    lines = [
        "| Dataset | m | Re-rank | Bytes/doc searched | ANN recall@100 "
        "| nDCG@10 Δ vs exact [95% CI] |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in beir.NAMES:
        path = RESULTS / tag / f"{name}-pq.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        lines.append(
            f"| {name} | full | - | {r['full_index_bytes_per_doc']:.0f} | 1.0000 (exact) | "
            f"{r['exact']['ndcg@10']:.4f} |"
        )
        for row in r["rows"]:
            c = row["ndcg@10"]
            lines.append(
                f"| {name} | {row['m']} | {row['rerank'] or 'none'} | "
                f"{row['search_bytes_per_doc']:.0f} | {row['ann_recall@100']:.4f} | "
                f"{c['delta']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] |"
            )
    return "\n".join(lines)


def report(tag: str) -> str:
    lines = [
        "| Dataset | Selectivity | Queries | Exact nDCG@10 | Planner Δ | Navigate Δ | Traverse Δ |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for name in beir.NAMES:
        path = RESULTS / tag / f"{name}-filtered.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        for row in r["rows"]:

            def cell(m: str, row: dict[str, Any] = row) -> str:
                c = row[m]["ndcg@10"]
                return f"{c['delta']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]"

            lines.append(
                f"| {name} | {row['selectivity']:g} | {row['queries']} | "
                f"{row['exact']['ndcg@10']:.4f} | {cell('planner')} | {cell('navigate')} | "
                f"{cell('traverse')} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("filtered")
    f.add_argument("name", choices=beir.NAMES)
    f.add_argument("--tag", default="base")
    f.add_argument("--threads", type=int, default=0)
    q = sub.add_parser("pq")
    q.add_argument("name", choices=beir.NAMES)
    q.add_argument("--tag", default="base")
    q.add_argument("--threads", type=int, default=0)
    p = sub.add_parser("report")
    p.add_argument("--tag", default="base")
    args = parser.parse_args(argv)
    if args.command == "filtered":
        filtered(args.name, args.tag, args.threads)
    elif args.command == "pq":
        pq(args.name, args.tag, args.threads)
    else:
        print(report(args.tag))
        print()
        print(report_pq(args.tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
