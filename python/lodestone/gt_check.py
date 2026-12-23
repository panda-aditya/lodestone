"""Compare Lodestone's exact ground truth with the neighbours ANN-benchmarks ships.

Usage::

    uv run python -m lodestone.gt_check sift-128-euclidean [--out results/gt_check/x.json]

Reads, from ``$LODESTONE_DATA/<name>/``: ``base.fbin``, ``query.fbin``,
``gt_annb.ibin`` (from the HDF5 file) and ``gt.ibin`` (from
``lodestone_ground_truth``).

Two exact searches can disagree only where distances tie or nearly tie: they
may order tied neighbours differently, and code with different rounding may
keep a different one of two near-tied neighbours at rank k. So for every query
whose lists differ, both lists' distances are recomputed in float64 and compared
rank by rank; if every rank agrees to within a relative 1e-5 of the k-th
distance, the difference is only in ties. Anything else is a real disagreement
and is reported as such.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone.binfile import read_bin
from lodestone.datasets import data_dir

REL_TOL = 1e-5


def distances64(
    base: npt.NDArray[np.float32],
    query: npt.NDArray[np.float32],
    ids: npt.NDArray[np.int64],
    metric: str,
) -> npt.NDArray[np.float64]:
    """Distances in float64 from one query to base rows `ids`, smaller is closer."""
    q = query.astype(np.float64)
    rows = base[ids].astype(np.float64)
    if metric == "l2":
        diff = rows - q
        squared: npt.NDArray[np.float64] = np.einsum("ij,ij->i", diff, diff)
        return squared
    if metric == "cosine":
        qn = q / np.linalg.norm(q)
        rn = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        return 1.0 - rn @ qn
    raise ValueError(f"unknown metric {metric!r}")


def compare(
    base: npt.NDArray[np.float32],
    query: npt.NDArray[np.float32],
    ours: npt.NDArray[np.int32],
    theirs: npt.NDArray[np.int32],
    metric: str,
    k: int,
) -> dict[str, Any]:
    """Classify each query by how the two top-k lists differ.

    Two correct exact lists have the same distance at every rank, whatever order they
    give tied neighbours and whichever tied neighbour they keep at rank k. So a query
    agrees when, rank by rank, the float64 distances of the two lists' ids are equal to
    within REL_TOL of the k-th distance; anything else is a real disagreement.
    """
    identical = 0
    reordered = 0
    near_tie_at_k = 0
    disagreeing: list[dict[str, Any]] = []
    for qi in range(query.shape[0]):
        a = ours[qi, :k].astype(np.int64)
        b = theirs[qi, :k].astype(np.int64)
        if np.array_equal(a, b):
            identical += 1
            continue
        da = distances64(base, query[qi], a, metric)
        db = distances64(base, query[qi], b, metric)
        tol = REL_TOL * max(abs(float(da[-1])), 1e-30)
        worst = int(np.argmax(np.abs(da - db)))
        if abs(da[worst] - db[worst]) > tol:
            disagreeing.append(
                {"query": qi, "rank": worst, "ours": float(da[worst]), "theirs": float(db[worst])}
            )
        elif np.setxor1d(a, b).size == 0:
            reordered += 1
        else:
            near_tie_at_k += 1
    return {
        "metric": metric,
        "k": k,
        "queries": int(query.shape[0]),
        "identical_lists": identical,
        "same_neighbours_tied_ones_in_another_order": reordered,
        "differ_only_by_near_ties_at_k": near_tie_at_k,
        "real_disagreements": len(disagreeing),
        "disagreeing_queries": disagreeing[:20],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lodestone.gt_check", description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    d = data_dir() / args.name
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    # read_bin returns the dtype the suffix names; asarray only tells the type checker.
    base = np.asarray(read_bin(d / "base.fbin", mmap=True), dtype=np.float32)
    query = np.asarray(read_bin(d / "query.fbin"), dtype=np.float32)
    ours = np.asarray(read_bin(d / "gt.ibin"), dtype=np.int32)
    theirs = np.asarray(read_bin(d / "gt_annb.ibin"), dtype=np.int32)
    k = min(args.k, ours.shape[1], theirs.shape[1])
    if ours.shape[0] != theirs.shape[0]:
        print(f"error: {ours.shape[0]} vs {theirs.shape[0]} query rows", file=sys.stderr)
        return 1
    result = {"dataset": args.name, **compare(base, query, ours, theirs, info["metric"], k)}
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    return 0 if result["real_disagreements"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
