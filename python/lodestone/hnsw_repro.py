"""Record the HNSW reproduction runs and compute the comparison fixed in
docs/HNSW_REPRODUCTION.md.

Usage::

    python -m lodestone.hnsw_repro record results/hnsw_repro/raw
    python -m lodestone.hnsw_repro report results/hnsw_repro/raw \
        --out results/hnsw_repro/summary.json

``record`` appends one trial per (library, dataset, M, ef) point to the trial registry; it
must run before ``report``, which refuses points that are not in the registry.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lodestone.registry import Registry

LEVELS = [x / 100 for x in range(80, 100)]  # recall 0.80 ... 0.99
THRESHOLD = 0.80  # D-012: Lodestone's QPS at least 80% of hnswlib's


@dataclass(frozen=True)
class Point:
    recall: float
    qps: float


def load_runs(raw: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """meta.json and every search line, each joined with its build line."""
    meta_path = raw / "meta.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    rows: list[dict[str, Any]] = []
    for path in sorted(raw.glob("*.jsonl")):
        build: dict[str, Any] | None = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["type"] == "build":
                build = row
            elif row["type"] == "search":
                if build is None or (build["lib"], build["M"]) != (row["lib"], row["M"]):
                    raise ValueError(f"{path}: search line without its build line")
                rows.append({"build": build, "search": row})
    return meta, rows


def trial(run: dict[str, Any], study: str) -> tuple[dict[str, Any], dict[str, float]]:
    b, s = run["build"], run["search"]
    config = {
        "study": study,
        "lib": b["lib"],
        "dataset": b["dataset"],
        "metric": b["metric"],
        "n": b["n"],
        "M": b["M"],
        "ef_construction": b["ef_construction"],
        "seed": b["seed"],
        "build_threads": b["build_threads"],
        "ef": s["ef"],
        "k": s["k"],
        "queries": s["queries"],
        "repeats": s["repeats"],
    }
    metrics = {
        "recall": s["recall"],
        "qps_median": s["qps_median"],
        "qps_min": s["qps_min"],
        "qps_max": s["qps_max"],
        "build_seconds": b["build_seconds"],
        "index_bytes": float(b["index_bytes"]),
    }
    return config, metrics


def record(raw: Path, study: str, code_version: str | None, registry: Registry) -> int:
    meta, runs = load_runs(raw)
    version = code_version or str(meta.get("commit", ""))
    for run in runs:
        config, metrics = trial(run, study)
        registry.record_run(f"{study}/{config['lib']}", config, metrics, code_version=version)
    return len(runs)


def pareto(points: list[Point]) -> list[Point]:
    """The points no other point beats on both recall and QPS, by rising recall."""
    best: list[Point] = []
    for p in sorted(points, key=lambda p: (-p.recall, -p.qps)):
        if not best or p.qps > best[-1].qps:
            best.append(p)
    return sorted(best, key=lambda p: p.recall)


def qps_at(front: list[Point], recall: float) -> float | None:
    """QPS at `recall`, interpolating log QPS linearly in recall; None outside the front."""
    if not front or recall < front[0].recall or recall > front[-1].recall:
        return None
    for lo, hi in itertools.pairwise(front):
        if lo.recall <= recall <= hi.recall:
            if hi.recall == lo.recall:
                return max(lo.qps, hi.qps)
            t = (recall - lo.recall) / (hi.recall - lo.recall)
            return math.exp(math.log(lo.qps) + t * (math.log(hi.qps) - math.log(lo.qps)))
    return front[0].qps  # a front of one point, at exactly that recall


def compare(runs: list[dict[str, Any]]) -> dict[str, Any]:
    curves: dict[tuple[str, int, str], list[Point]] = defaultdict(list)
    builds: dict[tuple[str, int, str], dict[str, Any]] = {}
    for run in runs:
        b, s = run["build"], run["search"]
        key = (b["dataset"], b["M"], b["lib"])
        curves[key].append(Point(s["recall"], s["qps_median"]))
        builds[key] = b
    settings = sorted({(d, m) for d, m, _ in curves})
    results = []
    for dataset, m in settings:
        ours = pareto(curves.get((dataset, m, "lodestone"), []))
        theirs = pareto(curves.get((dataset, m, "hnswlib"), []))
        ratios = []
        for level in LEVELS:
            a, b = qps_at(ours, level), qps_at(theirs, level)
            if a is not None and b is not None:
                ratios.append(
                    {"recall": level, "ratio": a / b, "lodestone_qps": a, "hnswlib_qps": b}
                )
        entry: dict[str, Any] = {
            "dataset": dataset,
            "M": m,
            "levels_compared": len(ratios),
            "ratios": ratios,
            "build_seconds": {
                lib: builds[(dataset, m, lib)]["build_seconds"]
                for lib in ("lodestone", "hnswlib")
                if (dataset, m, lib) in builds
            },
            "index_bytes": {
                lib: builds[(dataset, m, lib)]["index_bytes"]
                for lib in ("lodestone", "hnswlib")
                if (dataset, m, lib) in builds
            },
        }
        if ratios:
            values = sorted(r["ratio"] for r in ratios)
            worst = min(ratios, key=lambda r: r["ratio"])
            entry |= {
                "min_ratio": values[0],
                "median_ratio": values[len(values) // 2]
                if len(values) % 2
                else 0.5 * (values[len(values) // 2 - 1] + values[len(values) // 2]),
                "max_ratio": values[-1],
                "min_ratio_at_recall": worst["recall"],
                "passes": values[0] >= THRESHOLD,
            }
        else:
            entry |= {"passes": None}  # not comparable: reported, not dropped
        results.append(entry)
    comparable = [r for r in results if r["passes"] is not None]
    verdict = (
        "reproduced"
        if comparable and all(r["passes"] for r in comparable) and len(comparable) == len(results)
        else "not reproduced"
    )
    return {"threshold": THRESHOLD, "levels": LEVELS, "verdict": verdict, "settings": results}


def check_registered(runs: list[dict[str, Any]], study: str, registry: Registry) -> None:
    missing = 0
    for run in runs:
        config, metrics = trial(run, study)
        found = registry.latest_for(config)
        if found is None or found.metrics != {k: float(v) for k, v in metrics.items()}:
            missing += 1
    if missing:
        raise SystemExit(
            f"{missing} points are not in the registry as measured; run `record` first"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lodestone.hnsw_repro", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="append every point to the trial registry")
    rec.add_argument("raw", type=Path)
    rec.add_argument("--study", default="hnsw-repro")
    rec.add_argument("--code-version", help="defaults to the commit in meta.json")
    rep = sub.add_parser("report", help="compare the curves by the fixed protocol")
    rep.add_argument("raw", type=Path)
    rep.add_argument("--study", default="hnsw-repro")
    rep.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    registry = Registry()
    if args.command == "record":
        n = record(args.raw, args.study, args.code_version, registry)
        print(f"recorded {n} points as {args.study}")
        return 0
    _, runs = load_runs(args.raw)
    check_registered(runs, args.study, registry)
    summary = compare(runs)
    text = json.dumps(summary, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    for s in summary["settings"]:
        if s["passes"] is None:
            print(f"{s['dataset']} M={s['M']}: not comparable (no shared recall level)")
        else:
            print(
                f"{s['dataset']} M={s['M']}: ratio min {s['min_ratio']:.3f} at recall "
                f"{s['min_ratio_at_recall']:.2f}, median {s['median_ratio']:.3f}, "
                f"max {s['max_ratio']:.3f} over {s['levels_compared']} levels"
            )
    print(f"verdict: {summary['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
