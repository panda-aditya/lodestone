"""Records and summarises runs of `lodestone_bench_service` (D-075).

    python -m lodestone.service_bench record results/service/run1
    python -m lodestone.service_bench report results/service/run1

`scripts/service_bench.sh` writes one `repeat-N.json` per repeat, with its start
and end times, and logs outside load beside them.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from lodestone.hnsw_repro import load_during, load_samples, parse_utc
from lodestone.registry import Registry, code_version

SETTINGS = ("records", "dim", "queries")


def repeats(out: Path) -> list[dict[str, Any]]:
    found = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("repeat-*.json"))]
    if not found:
        raise SystemExit(f"no repeat-*.json in {out}")
    return found


def flatten(result: dict[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in result.items():
        if isinstance(value, dict):
            flat.update({f"{key}.{k}": float(v) for k, v in value.items()})
        else:
            flat[key] = float(value)
    return flat


def disturbed(out: Path, runs: list[dict[str, Any]]) -> list[int]:
    """The repeats that ran under more outside load than D-043 allows."""
    samples = load_samples(out)
    bad = []
    for r in runs:
        load = load_during(samples, parse_utc(r["utc_start"]), parse_utc(r["utc_end"]))
        if load is not None and load["flagged"]:
            bad.append(int(r["repeat"]))
    return bad


def summarise(runs: list[dict[str, Any]]) -> dict[str, float]:
    """The median over repeats of every number the benchmark prints."""
    flat = [flatten(r["result"]) for r in runs]
    return {key: statistics.median(f[key] for f in flat) for key in flat[0]}


def record(out: Path) -> None:
    runs = repeats(out)
    if bad := disturbed(out, runs):
        raise SystemExit(f"repeats {bad} ran under outside load; run them again")
    reg = Registry()
    version = code_version()
    for r in runs:
        flat = flatten(r["result"])
        config: dict[str, Any] = {k: int(flat.pop(k)) for k in SETTINGS}
        config |= {"study": "service", "dataset": r["dataset"], "repeat": r["repeat"]}
        config |= {"binary_commit": r["binary_commit"]}
        reg.record_run(f"service-{r['dataset']}-{r['repeat']}", config, flat, version)
    print(f"recorded {len(runs)} repeats")


def report(out: Path) -> Path:
    runs = repeats(out)
    path = out / "summary.json"
    summary = {
        "dataset": runs[0]["dataset"],
        "repeats": len(runs),
        "disturbed": disturbed(out, runs),
        "median": summarise(runs),
    }
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["record", "report"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "record":
        record(args.out)
    else:
        print(report(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
