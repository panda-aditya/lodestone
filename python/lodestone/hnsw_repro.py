"""Record the HNSW reproduction runs and compute the comparison fixed in
docs/HNSW_REPRODUCTION.md.

Usage::

    python -m lodestone.hnsw_repro record results/hnsw_repro/run3 --study hnsw-repro-run3
    python -m lodestone.hnsw_repro report results/hnsw_repro/run3 --study hnsw-repro-run3 \
        --out results/hnsw_repro/run3/summary.json
    python -m lodestone.hnsw_repro flagged results/hnsw_repro/run3

``record`` appends one trial per (library, dataset, M, ef) point to the trial registry; it
must run before ``report``, which refuses points that are not in the registry. Points in
RUN/remeasure/ are recorded as STUDY-remeasure.

``flagged`` lists the settings whose search ran under more outside CPU load than D-043
allows, from RUN/load.csv; scripts/hnsw_repro.sh measures those once more. ``report``
uses a setting's remeasurement in place of the first measurement, and reports the load
during whichever measurement it uses.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from lodestone.registry import Registry

LEVELS = [x / 100 for x in range(80, 100)]  # recall 0.80 ... 0.99
THRESHOLD = 0.80  # D-012: Lodestone's QPS at least 80% of hnswlib's
LOAD_LIMIT = 1.0  # D-043: mean outside load, in logical CPUs, above which a setting is flagged
PAGE_LIMIT = 2000.0  # D-078: mean pages a second read from disk above which a setting is flagged
SAMPLE_SECONDS = 5  # each load sample covers the 5 s before its timestamp
REMEASURE_DIR = "remeasure"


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
        # The latest build line of each (library, M) in the file. With both libraries
        # interleaved (D-043) two build lines come before their search lines.
        builds: dict[tuple[str, int], dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["type"] == "build":
                builds[(row["lib"], row["M"])] = row
            elif row["type"] == "search":
                build = builds.get((row["lib"], row["M"]))
                if build is None:
                    raise ValueError(f"{path}: search line without its build line")
                rows.append({"build": build, "search": row})
    return meta, rows


def load_with_remeasure(raw: Path) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    """The runs to compare: RUN's, with each setting in RUN/remeasure/ replaced by its
    remeasurement. Also returns the settings that were replaced."""
    _, runs = load_runs(raw)
    again = raw / REMEASURE_DIR
    if not again.is_dir():
        return runs, set()
    _, second = load_runs(again)
    replaced = {(r["build"]["dataset"], r["build"]["M"]) for r in second}
    kept = [r for r in runs if (r["build"]["dataset"], r["build"]["M"]) not in replaced]
    return kept + second, replaced


def parse_utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")


def load_samples(raw: Path) -> list[tuple[datetime, float]]:
    """RUN/load.csv: (UTC time, logical CPUs busy outside the benchmark) per sample."""
    path = raw / "load.csv"
    if not path.exists():
        return []
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            when, cpus = line.split(",")[:2]
            samples.append((parse_utc(when.strip()), float(cpus)))
    return samples


def paging_samples(raw: Path) -> list[tuple[datetime, float]]:
    """RUN/load.csv: (UTC time, pages a second Windows read from disk); [] before D-078."""
    path = raw / "load.csv"
    if not path.exists():
        return []
    rows = [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()[1:]]
    return [(parse_utc(r[0].strip()), float(r[2])) for r in rows if len(r) == 3]


def paging_during(
    samples: list[tuple[datetime, float]], spans: list[tuple[datetime, datetime]]
) -> dict[str, Any] | None:
    """Mean and largest page-in rate over the samples that overlap any of the spans."""
    reach = timedelta(seconds=SAMPLE_SECONDS)
    inside = [v for when, v in samples if any(a < when < b + reach for a, b in spans)]
    if not inside:
        return None
    mean = sum(inside) / len(inside)
    return {
        "mean": mean,
        "max": max(inside),
        "samples": len(inside),
        "flagged": mean > PAGE_LIMIT,
    }


def search_windows(runs: list[dict[str, Any]]) -> dict[tuple[str, int], tuple[datetime, datetime]]:
    """From the first search block's start to the last one's end, per (dataset, M)."""
    windows: dict[tuple[str, int], tuple[datetime, datetime]] = {}
    for run in runs:
        s = run["search"]
        if "utc_start" not in s:
            continue
        key = (s["dataset"], s["M"])
        start, end = parse_utc(s["utc_start"]), parse_utc(s["utc_end"])
        if key in windows:
            start, end = min(start, windows[key][0]), max(end, windows[key][1])
        windows[key] = (start, end)
    return windows


def load_during(
    samples: list[tuple[datetime, float]], start: datetime, end: datetime
) -> dict[str, Any] | None:
    """Mean and largest outside load over the samples that overlap [start, end]."""
    reach = timedelta(seconds=SAMPLE_SECONDS)
    inside = [cpus for when, cpus in samples if start < when < end + reach]
    if not inside:
        return None
    mean = sum(inside) / len(inside)
    return {"mean": mean, "max": max(inside), "samples": len(inside), "flagged": mean > LOAD_LIMIT}


def flagged(raw: Path) -> list[tuple[str, int]]:
    """Settings of RUN (not of its remeasurements) whose search ran under too much load."""
    _, runs = load_runs(raw)
    samples = load_samples(raw)
    out = []
    for key, (start, end) in sorted(search_windows(runs).items()):
        load = load_during(samples, start, end)
        if load is not None and load["flagged"]:
            out.append(key)
    return out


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
    batches = [(runs, study)]
    if (raw / REMEASURE_DIR).is_dir():
        batches.append((load_runs(raw / REMEASURE_DIR)[1], f"{study}-remeasure"))
    n = 0
    for batch, name in batches:
        for run in batch:
            config, metrics = trial(run, name)
            registry.record_run(f"{name}/{config['lib']}", config, metrics, code_version=version)
            n += 1
    return n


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


def compare(
    runs: list[dict[str, Any]],
    samples: list[tuple[datetime, float]] | None = None,
    remeasured: set[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    curves: dict[tuple[str, int, str], list[Point]] = defaultdict(list)
    builds: dict[tuple[str, int, str], dict[str, Any]] = {}
    for run in runs:
        b, s = run["build"], run["search"]
        key = (b["dataset"], b["M"], b["lib"])
        curves[key].append(Point(s["recall"], s["qps_median"]))
        builds[key] = b
    settings = sorted({(d, m) for d, m, _ in curves})
    windows = search_windows(runs)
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
            "remeasured": (dataset, m) in (remeasured or set()),
            "load": load_during(samples or [], *windows[(dataset, m)])
            if (dataset, m) in windows
            else None,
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
    still_flagged = [
        {"dataset": r["dataset"], "M": r["M"]}
        for r in results
        if r["load"] and r["load"]["flagged"]
    ]
    return {
        "threshold": THRESHOLD,
        "levels": LEVELS,
        "load_limit": LOAD_LIMIT,
        "verdict": verdict,
        "still_flagged": still_flagged,
        "settings": results,
    }


def check_registered(raw: Path, study: str, registry: Registry) -> None:
    batches = [(load_runs(raw)[1], study)]
    if (raw / REMEASURE_DIR).is_dir():
        batches.append((load_runs(raw / REMEASURE_DIR)[1], f"{study}-remeasure"))
    missing = 0
    for runs, name in batches:
        missing += sum(not registered(run, name, registry) for run in runs)
    if missing:
        raise SystemExit(
            f"{missing} points are not in the registry as measured; run `record` first"
        )


def registered(run: dict[str, Any], study: str, registry: Registry) -> bool:
    config, metrics = trial(run, study)
    found = registry.latest_for(config)
    return found is not None and found.metrics == {k: float(v) for k, v in metrics.items()}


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
    flg = sub.add_parser("flagged", help="list settings searched under too much outside load")
    flg.add_argument("raw", type=Path)
    args = ap.parse_args(argv)

    if args.command == "flagged":
        for dataset, m in flagged(args.raw):
            print(dataset, m)
        return 0
    registry = Registry()
    if args.command == "record":
        n = record(args.raw, args.study, args.code_version, registry)
        print(f"recorded {n} points as {args.study}")
        return 0
    check_registered(args.raw, args.study, registry)
    runs, remeasured = load_with_remeasure(args.raw)
    summary = compare(runs, load_samples(args.raw), remeasured)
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
    for f in summary["still_flagged"]:
        print(f"{f['dataset']} M={f['M']}: still above the outside-load limit")
    print(f"verdict: {summary['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
