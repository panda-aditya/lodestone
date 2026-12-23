"""Record and judge the filtered-search runs (docs/FILTERED_SEARCH.md section 5).

Usage::

    python -m lodestone.filter_eval record RUN --study filter-calib-sift
    python -m lodestone.filter_eval calibrate RUN --study filter-calib-sift
    python -m lodestone.filter_eval report RUN --study filter-test-1 --out RUN/summary.json
    python -m lodestone.filter_eval flagged RUN

RUN is a directory of JSON-lines files written by ``lodestone_bench_filter search`` (and
``load.csv`` from scripts/load_sampler.ps1). ``record`` appends one trial per point to the
registry and must run first: ``calibrate`` and ``report`` refuse unregistered points.
``calibrate`` chooses the planner threshold T from calibration-split points; ``report``
applies the success criteria of section 5.7 to test-split points. Settings measured under
too much outside load are handled as in D-043: RUN/remeasure/ replaces them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from lodestone.hnsw_repro import (
    LOAD_LIMIT,
    REMEASURE_DIR,
    Point,
    load_during,
    load_samples,
    paging_during,
    paging_samples,
    pareto,
    parse_utc,
    qps_at,
)
from lodestone.registry import Registry

TARGETS = (0.90, 0.95, 0.99)
BAR = 0.95  # criteria 1 and 2 are judged at recall 0.95
SLOW_MEDIAN = 0.8  # D-079: a median under this share of the fastest pass is measured again
CRITERIA_DATASETS = ("sift-128-euclidean", "glove-100-angular")
HEADLINE = (
    ("sift-128-euclidean", "label-rand", 0.01),
    ("sift-128-euclidean", "label-rand", 0.001),
    ("sift-128-euclidean", "label-neg", 0.01),
)

Cell = tuple[str, str, float]  # dataset, workload, level


def load_points(raw: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(raw.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("type") == "filter_search":
                    rows.append(row)
    return rows


def cell(row: dict[str, Any]) -> Cell:
    return (row["dataset"], row["workload"], float(row["level"]))


def load_with_remeasure(raw: Path) -> tuple[list[dict[str, Any]], set[Cell]]:
    """RUN's points, with every cell found in RUN/remeasure/ replaced by its remeasurement."""
    rows = load_points(raw)
    again = raw / REMEASURE_DIR
    if not again.is_dir():
        return rows, set()
    second = load_points(again)
    replaced = {cell(r) for r in second}
    return [r for r in rows if cell(r) not in replaced] + second, replaced


def windows(rows: list[dict[str, Any]]) -> dict[Cell, tuple[Any, Any]]:
    out: dict[Cell, tuple[Any, Any]] = {}
    for r in rows:
        key = cell(r)
        start, end = parse_utc(r["utc_start"]), parse_utc(r["utc_end"])
        if key in out:
            start, end = min(start, out[key][0]), max(end, out[key][1])
        out[key] = (start, end)
    return out


def paging_of(paging: list[Any], rows: list[dict[str, Any]], key: Cell) -> dict[str, Any] | None:
    """Paging while a cell's points were measured, for the method that had the most of it.

    Each method runs in its own process (D-078), so one can be paged while the other is
    not, and between the two an index is loading, which is not part of any point."""
    spans = defaultdict(set)
    for r in rows:
        if cell(r) == key:
            spans[r["method"]].add((parse_utc(r["utc_start"]), parse_utc(r["utc_end"])))
    found = [p for s in spans.values() if (p := paging_during(paging, sorted(s)))]
    return max(found, key=lambda p: float(p["mean"]), default=None)


def slow_median(rows: list[dict[str, Any]], key: Cell) -> bool:
    """Whether some point's median pass is under SLOW_MEDIAN of its fastest: most of its
    passes were disturbed, so the median does not protect it (D-079)."""
    return any(cell(r) == key and r["qps_median"] < SLOW_MEDIAN * r["qps_max"] for r in rows)


def flagged(raw: Path) -> list[Cell]:
    samples = load_samples(raw)
    paging = paging_samples(raw)
    out = []
    rows = load_points(raw)
    for key, (start, end) in sorted(windows(rows).items()):
        load = load_during(samples, start, end)
        # Paging and slow medians are checked in the runs that log paging, from D-078 on.
        paged = paging_of(paging, rows, key)
        slow = bool(paging) and slow_median(rows, key)
        if (load and load["flagged"]) or (paged and paged["flagged"]) or slow:
            out.append(key)
    return out


# ---- Registry ----------------------------------------------------------------------

CONFIG_KEYS = (
    "dataset",
    "workload",
    "values",
    "split",
    "level",
    "method",
    "ef",
    "k",
    "queries",
    "threshold",
    "expansion",
    "M",
    "ef_construction",
    "repeats",
)
# Fields added with planner v2 (D-053, D-054). They are part of a trial only when a
# line has them, so lines written before them keep the trials they were recorded as.
OPTIONAL_CONFIG_KEYS = ("probe_limit", "navigate_rate", "sample_skip")
OPTIONAL_METRIC_KEYS = ("navigate_share",)
METRIC_KEYS = (
    "recall",
    "qps_median",
    "qps_min",
    "qps_max",
    "distances_mean",
    "exact_share",
    "allow_us",
    "passing_mean",
    "passes",
)


def trial(row: dict[str, Any], study: str) -> tuple[dict[str, Any], dict[str, float]]:
    config = {"study": study} | {k: row[k] for k in CONFIG_KEYS}
    config |= {k: row[k] for k in OPTIONAL_CONFIG_KEYS if k in row}
    metrics = {k: float(row[k]) for k in METRIC_KEYS}
    metrics |= {k: float(row[k]) for k in OPTIONAL_METRIC_KEYS if k in row}
    return config, metrics


def batches(raw: Path, study: str) -> list[tuple[list[dict[str, Any]], str]]:
    out = [(load_points(raw), study)]
    if (raw / REMEASURE_DIR).is_dir():
        out.append((load_points(raw / REMEASURE_DIR), f"{study}-remeasure"))
    return out


def record(raw: Path, study: str, code_version: str | None, registry: Registry) -> int:
    meta_path = raw / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    version = code_version or str(meta.get("commit", ""))
    n = 0
    for rows, name in batches(raw, study):
        for row in rows:
            config, metrics = trial(row, name)
            before = registry.latest_for(config)
            if before is not None and before.metrics == metrics:
                continue  # recorded before cells were added to RUN/remeasure/
            registry.record_run(f"{name}/{row['method']}", config, metrics, code_version=version)
            n += 1
    return n


def check_registered(raw: Path, study: str, registry: Registry) -> None:
    missing = 0
    for rows, name in batches(raw, study):
        for row in rows:
            config, metrics = trial(row, name)
            found = registry.latest_for(config)
            missing += found is None or found.metrics != metrics
    if missing:
        raise SystemExit(
            f"{missing} points are not in the registry as measured; run `record` first"
        )


# ---- Curves -----------------------------------------------------------------------------


def qps_reaching(front: list[Point], recall: float) -> float | None:
    """QPS at `recall` on a Pareto front: interpolated inside the front (as in D-041);
    the first point's QPS when even that point exceeds `recall` (a lower bound: the method
    is at least that fast there); None when the front never reaches `recall`."""
    if not front or recall > front[-1].recall:
        return None
    if recall < front[0].recall:
        return front[0].qps
    return qps_at(front, recall)


def curves(rows: list[dict[str, Any]]) -> dict[tuple[Cell, str], dict[str, Any]]:
    points: dict[tuple[Cell, str], list[Point]] = defaultdict(list)
    extra: dict[tuple[Cell, str], dict[str, Any]] = {}
    for r in rows:
        key = (cell(r), r["method"])
        points[key].append(Point(r["recall"], r["qps_median"]))
        info = extra.setdefault(
            key, {"max_ef": 0, "allow_us": r["allow_us"], "passing_mean": r["passing_mean"]}
        )
        info["max_ef"] = max(info["max_ef"], r["ef"])
    out = {}
    for key, pts in points.items():
        front = pareto(pts)
        out[key] = {
            "front": front,
            "best_recall": max(p.recall for p in pts),
            "qps": {f"{t:.2f}": qps_reaching(front, t) for t in TARGETS},
        } | extra[key]
    return out


# ---- Calibration (section 5.6) ------------------------------------------------------------


def calibrate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Planner threshold T per dataset, from calibration points of `exact` and `traverse2`.

    Each candidate T sends a cell to the exact scan when its mean passing count is at most
    T, else to the traversal at its QPS for recall 0.95. A candidate that sends a cell to a
    traversal that never reaches 0.95 is ruled out. Of the rest, T maximises the summed log
    QPS over all cells; ties go to the smaller T. Candidates are 0 and the geometric
    midpoints between neighbouring passing counts, plus the largest count.
    """
    c = curves(rows)
    out: dict[str, Any] = {}
    for dataset in sorted({k[0][0] for k in c}):
        cells = sorted({k[0] for k in c if k[0][0] == dataset})
        table = []
        for cl in cells:
            exact = c.get((cl, "exact"))
            trav = c.get((cl, "traverse2"))
            if exact is None or trav is None:
                continue
            table.append(
                {
                    "workload": cl[1],
                    "level": cl[2],
                    "passing": exact["passing_mean"],
                    "exact_qps": exact["front"][0].qps,
                    "traverse_qps": trav["qps"][f"{BAR:.2f}"],
                }
            )
        counts = sorted({t["passing"] for t in table})
        candidates = [0.0] + [math.sqrt(a * b) for a, b in itertools.pairwise(counts)] + counts[-1:]
        best: tuple[float, float] | None = None
        scored = []
        for cand in candidates:
            score = 0.0
            for t in table:
                q = t["exact_qps"] if t["passing"] <= cand else t["traverse_qps"]
                if q is None:
                    score = -math.inf
                    break
                score += math.log(q)
            scored.append({"threshold": cand, "score": score})
            if score > -math.inf and (best is None or score > best[1]):
                best = (cand, score)
        out[dataset] = {
            "threshold": None if best is None else round(best[0]),
            "cells": table,
            "candidates": scored,
        }
    return out


# ---- Report (section 5.7) -------------------------------------------------------------------


def report(
    rows: list[dict[str, Any]],
    samples: list[Any],
    remeasured: set[Cell],
    paging: list[Any] | None = None,
) -> dict[str, Any]:
    c = curves(rows)
    win = windows(rows)
    cells = sorted({k[0] for k in c})
    table = []
    for cl in cells:
        load = load_during(samples, *win[cl]) if cl in win else None
        entry: dict[str, Any] = {
            "dataset": cl[0],
            "workload": cl[1],
            "level": cl[2],
            "remeasured": cl in remeasured,
            "load": load,
            "methods": {},
        }
        if paging:  # logged since D-078
            entry["paging"] = paging_of(paging, rows, cl)
            entry["slow_median"] = slow_median(rows, cl)
        for (key, method), cv in c.items():
            if key == cl:
                entry["methods"][method] = {
                    "best_recall": cv["best_recall"],
                    "qps": cv["qps"],
                    "max_ef": cv["max_ef"],
                    "allow_us": cv["allow_us"],
                    "passing_mean": cv["passing_mean"],
                    "front": [[p.recall, p.qps] for p in cv["front"]],
                }
        table.append(entry)

    bar = f"{BAR:.2f}"
    # YFCC and arXiv have no pass bar (sections 5.3 and D-071): with only those, not judged.
    judged = any(e["dataset"] in CRITERIA_DATASETS for e in table)
    coverage_fail = []
    speed_fail = []
    for e in table:
        if e["dataset"] not in CRITERIA_DATASETS:
            continue
        ours = e["methods"].get("planner")
        theirs = e["methods"].get("hnswlib")
        if ours is None or ours["qps"][bar] is None:
            coverage_fail.append([e["dataset"], e["workload"], e["level"]])
            continue
        if (
            theirs is not None
            and theirs["qps"][bar] is not None
            and ours["qps"][bar] < theirs["qps"][bar]
        ):
            speed_fail.append(
                [e["dataset"], e["workload"], e["level"], ours["qps"][bar], theirs["qps"][bar]]
            )

    headline = []
    for dataset, workload, level in HEADLINE:
        found = [
            x
            for x in table
            if (x["dataset"], x["workload"], x["level"]) == (dataset, workload, level)
        ]
        if not found:
            continue
        e = found[0]
        row: dict[str, Any] = {"dataset": dataset, "workload": workload, "level": level}
        for method in ("planner", "hnswlib"):
            m = e["methods"].get(method)
            if m is not None:
                row[method] = {"qps_at_0.95": m["qps"][bar], "best_recall": m["best_recall"]}
        ours = e["methods"].get("planner")
        if ours is not None and ours["qps"][bar] is not None:
            # End to end: add back the time to build the query's allow set.
            row["planner_end_to_end_qps"] = 1.0 / (1.0 / ours["qps"][bar] + ours["allow_us"] * 1e-6)
        headline.append(row)

    return {
        "bar": BAR,
        "load_limit": LOAD_LIMIT,
        "criterion_1_coverage": {
            "passes": not coverage_fail if judged else None,
            "failures": coverage_fail,
        },
        "criterion_2_against_hnswlib": {
            "passes": not speed_fail if judged else None,
            "failures": speed_fail,
        },
        "headline": headline,
        "still_flagged": [
            [e["dataset"], e["workload"], e["level"]]
            for e in table
            if any(e.get(k) and e[k]["flagged"] for k in ("load", "paging")) or e.get("slow_median")
        ],
        "cells": table,
    }


def verdict(passes: bool | None) -> str:
    if passes is None:
        return "not judged"
    return "pass" if passes else "FAIL"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lodestone.filter_eval", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("record", "calibrate", "report"):
        p = sub.add_parser(name)
        p.add_argument("raw", type=Path)
        p.add_argument("--study", required=True)
        p.add_argument("--out", type=Path)
        p.add_argument("--code-version")
    flg = sub.add_parser("flagged")
    flg.add_argument("raw", type=Path)
    args = ap.parse_args(argv)

    if args.command == "flagged":
        for dataset, workload, level in flagged(args.raw):
            print(dataset, workload, level)
        return 0
    registry = Registry()
    if args.command == "record":
        print(
            f"recorded {record(args.raw, args.study, args.code_version, registry)} points"
            f" as {args.study}"
        )
        return 0
    check_registered(args.raw, args.study, registry)
    rows, remeasured = load_with_remeasure(args.raw)
    result = (
        calibrate(rows)
        if args.command == "calibrate"
        else report(rows, load_samples(args.raw), remeasured, paging_samples(args.raw))
    )
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    if args.command == "calibrate":
        for dataset, r in result.items():
            print(f"{dataset}: T = {r['threshold']}")
    else:
        print("criterion 1 (coverage): " + verdict(result["criterion_1_coverage"]["passes"]))
        print(
            "criterion 2 (vs hnswlib): " + verdict(result["criterion_2_against_hnswlib"]["passes"])
        )
        for h in result["headline"]:
            print(json.dumps(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
