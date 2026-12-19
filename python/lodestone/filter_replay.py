"""Fit planner v2's rule by replaying calibration queries (D-055).

Usage::

    python -m lodestone.filter_replay RUN --study filter-calib2 --out RUN/replay.json

RUN is a calibration run made with ``PER_QUERY=1`` and the methods ``exact``, ``probe``,
``traverse2`` and ``navigate`` (scripts/filter_sweep.sh). Its per-query lines give, for
every calibration query, its passing count c, its probe, and, for each plan and ef, how
many of its true neighbours the plan found and how long it took.

The planner's rule (docs/FILTERED_SEARCH.md 4.7) sends a query to the exact scan when
c <= T or c * r <= K, where r is the probe's local pass rate; otherwise to the navigating
search when r >= tau, and to the traversal when not. Every (T, K, tau) on the grid below
is replayed: each query takes the hits and time its plan had at that ef, and the cell's
recall and QPS at that ef follow from the sums. Queries that run the probe also pay its
time, measured on its own (which counts the descent to level 0 twice for a graph plan,
so the replay is a little slow against the real planner, never fast).

A plan that stopped climbing the ef grid early (it reached recall 0.99, or one pass took
longer than the cap) keeps its last point at the higher ef values. That is what it would
do at best, so the replay is optimistic there; the planner chosen is measured for real on
test queries, which is what the criteria judge.

The choice follows section 5.6's rule for T: a candidate under which any calibration cell
fails to reach recall 0.95 is ruled out; of the rest, the one with the largest summed log
QPS at 0.95 over all cells wins; ties go to the smaller T, then the smaller K, then the
larger tau. Every candidate is recorded in the registry, with its score, before the
result is written.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lodestone.filter_eval import BAR, check_registered, qps_reaching
from lodestone.hnsw_repro import REMEASURE_DIR, Point, pareto
from lodestone.registry import Registry

# D-055: the grid, fixed before the calibration run.
GRID_T = (0, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
GRID_K = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
GRID_TAU = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 2.0)
PLANS = ("exact", "traverse2", "navigate")  # plan index 0, 1, 2

Key = tuple[str, str, float]  # dataset, workload, level


@dataclass
class CellData:
    key: Key
    want: np.ndarray  # (nq,) true neighbours each query can find
    passing: np.ndarray  # (nq,) c
    rate: np.ndarray  # (nq,) r, smoothed as FilterProbe::rate()
    probe_us: np.ndarray  # (nq,) descent and probe, timed alone
    efs: list[int]  # the ef values replayed
    hits: np.ndarray  # (3, len(efs), nq) per plan, carried forward past a plan's last ef
    us: np.ndarray  # (3, len(efs), nq)


def read_lines(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def per_query_files(run: Path) -> list[Path]:
    d = run / "perquery"
    return sorted(d.glob("*.jsonl")) + sorted(d.glob("*.jsonl.gz")) if d.is_dir() else []


def load_cells(run: Path) -> dict[Key, CellData]:
    """Every cell with all four methods, the remeasured copy where there is one (D-043)."""
    raw = _collect(per_query_files(run))
    again = _collect(per_query_files(run / REMEASURE_DIR))
    raw.update(again)
    out = {}
    for key, (meta, lines) in sorted(raw.items()):
        cell = _build(key, meta, lines)
        if cell is not None:
            out[key] = cell
    return out


def _collect(paths: list[Path]) -> dict[Key, tuple[dict[str, Any], list[dict[str, Any]]]]:
    found: dict[Key, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for path in paths:
        for row in read_lines(path):
            key = (row["dataset"], row["workload"], float(row["level"]))
            if row["type"] == "per_query_level":
                found[key] = (row, [])  # a later run of the same cell replaces an earlier one
            elif row["type"] == "per_query":
                found[key][1].append(row)
    return found


def _build(key: Key, meta: dict[str, Any], lines: list[dict[str, Any]]) -> CellData | None:
    by_method: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for r in lines:
        by_method.setdefault(r["method"], {})[int(r["ef"])] = (
            np.asarray(r["hits"], dtype=np.float64),
            np.asarray(r["us"], dtype=np.float64),
        )
    if any(m not in by_method for m in (*PLANS, "probe")):
        return None
    efs = sorted({ef for m in ("traverse2", "navigate") for ef in by_method[m]})
    nq = len(meta["lines"])
    hits = np.zeros((3, len(efs), nq))
    us = np.zeros((3, len(efs), nq))
    exact_hits, exact_us = by_method["exact"][0]
    hits[0], us[0] = exact_hits, exact_us
    for p, plan in enumerate(PLANS[1:], start=1):
        have = sorted(by_method[plan])
        for e, ef in enumerate(efs):
            below = [x for x in have if x <= ef]
            use = below[-1] if below else have[0]
            hits[p, e], us[p, e] = by_method[plan][use]
    pp = np.asarray(meta["probe_passing"], dtype=np.float64)
    ps = np.asarray(meta["probe_seen"], dtype=np.float64)
    return CellData(
        key=key,
        want=np.asarray(meta["want"], dtype=np.float64),
        passing=np.asarray(meta["passing"], dtype=np.float64),
        rate=(pp + 1.0) / (ps + 2.0),
        probe_us=by_method["probe"][0][1],
        efs=efs,
        hits=hits,
        us=us,
    )


def plans_for(cell: CellData, t: float, k: float, tau: float) -> np.ndarray:
    """The plan index of each query under the rule (0 exact, 1 traverse, 2 navigate)."""
    exact = cell.passing <= t
    if k > 0.0 or tau <= 1.0:
        exact = exact | (cell.passing * cell.rate <= k)
        nav = ~exact & (cell.rate >= tau)
    else:
        nav = np.zeros_like(exact)
    return np.where(exact, 0, np.where(nav, 2, 1))


def replay(cell: CellData, t: float, k: float, tau: float) -> dict[str, Any]:
    plan = plans_for(cell, t, k, tau)
    masks = np.stack([plan == p for p in range(3)]).astype(np.float64)  # (3, nq)
    hit_sum = np.einsum("pen,pn->e", cell.hits, masks)
    us_sum = np.einsum("pen,pn->e", cell.us, masks)
    probing = (k > 0.0 or tau <= 1.0) & (cell.passing > t)
    us_sum = us_sum + float(cell.probe_us[probing].sum())
    wanted = float(cell.want.sum())
    nq = len(plan)
    points = [
        Point(1.0 if wanted == 0 else h / wanted, nq / (u * 1e-6))
        for h, u in zip(hit_sum, us_sum, strict=True)
    ]
    front = pareto(points)
    return {
        "qps": qps_reaching(front, BAR),
        "best_recall": max(p.recall for p in points),
        "shares": [float(masks[p].mean()) for p in range(3)],
    }


def best_of(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The highest score; ties to the smaller T, then the smaller K, then the larger tau."""
    allowed = [c for c in candidates if c["score"] > -math.inf]
    if not allowed:
        return None
    top = max(c["score"] for c in allowed)
    ties = [c for c in allowed if c["score"] == top]
    return min(ties, key=lambda c: (c["threshold"], c["probe_limit"], -c["navigate_rate"]))


def fit(cells: list[CellData]) -> dict[str, Any]:
    candidates = []
    for t in GRID_T:
        for k in GRID_K:
            for tau in GRID_TAU:
                score = 0.0
                reached = 0
                for c in cells:
                    q = replay(c, t, k, tau)["qps"]
                    if q is None:
                        score = -math.inf
                    else:
                        reached += 1
                        score += math.log(q)
                candidates.append(
                    {
                        "threshold": t,
                        "probe_limit": k,
                        "navigate_rate": tau,
                        "score": score,
                        "cells_reaching": reached,
                    }
                )
    out: dict[str, Any] = {
        "candidates": candidates,
        "chosen": None,
        "count_only": None,
        "cells": [],
    }
    chosen = best_of(candidates)
    if chosen is None:
        return out
    out["chosen"] = dict(chosen)
    # For the write-up: the best rule without the probe, which is D-051's kind of planner.
    count_only = best_of(
        [c for c in candidates if c["probe_limit"] == 0.0 and c["navigate_rate"] > 1.0]
    )
    out["count_only"] = None if count_only is None else dict(count_only)
    t, k, tau = chosen["threshold"], chosen["probe_limit"], chosen["navigate_rate"]
    for c in cells:
        r = replay(c, t, k, tau)
        out["cells"].append(
            {
                "workload": c.key[1],
                "level": c.key[2],
                "queries": len(c.want),
                "passing_mean": float(c.passing.mean()),
                "rate_mean": float(c.rate.mean()),
                "qps_at_0.95": r["qps"],
                "best_recall": r["best_recall"],
                "share_exact": r["shares"][0],
                "share_traverse": r["shares"][1],
                "share_navigate": r["shares"][2],
            }
        )
    return out


def run(raw: Path, study: str, code_version: str | None, registry: Registry) -> dict[str, Any]:
    check_registered(raw, study, registry)
    cells = load_cells(raw)
    meta_path = raw / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    version = code_version or str(meta.get("commit", ""))
    result: dict[str, Any] = {}
    for dataset in sorted({k[0] for k in cells}):
        mine = [c for k, c in cells.items() if k[0] == dataset]
        fitted = fit(mine)
        # Every candidate is a configuration tried; it is recorded before it is used.
        for cand in fitted["candidates"]:
            config = {
                "study": f"{study}-replay",
                "dataset": dataset,
                "threshold": cand["threshold"],
                "probe_limit": cand["probe_limit"],
                "navigate_rate": cand["navigate_rate"],
            }
            ruled_out = cand["score"] == -math.inf
            metrics = {
                "score": 0.0 if ruled_out else cand["score"],
                "ruled_out": 1.0 if ruled_out else 0.0,
                "cells_reaching": float(cand["cells_reaching"]),
                "cells": float(len(mine)),
            }
            if registry.latest_for(config) is None:
                registry.record_run(
                    f"{study}-replay/{dataset}", config, metrics, code_version=version
                )
        for cand in fitted["candidates"]:
            if cand["score"] == -math.inf:
                cand["score"] = None  # JSON has no infinity
        result[dataset] = fitted
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lodestone.filter_replay", description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--study", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--code-version")
    args = ap.parse_args(argv)
    result = run(args.raw, args.study, args.code_version, Registry())
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    for dataset, r in result.items():
        print(f"{dataset}: {r['chosen']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
