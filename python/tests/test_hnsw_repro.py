import json
import math
from pathlib import Path
from typing import Any

import pytest

from lodestone import hnsw_repro as hr
from lodestone.registry import Registry


def test_pareto_keeps_only_undominated_points() -> None:
    pts = [hr.Point(0.80, 1000), hr.Point(0.85, 1200), hr.Point(0.90, 500), hr.Point(0.88, 400)]
    assert hr.pareto(pts) == [hr.Point(0.85, 1200), hr.Point(0.90, 500)]


def test_interpolation_is_log_linear_and_does_not_extrapolate() -> None:
    front = [hr.Point(0.80, 1000), hr.Point(0.90, 100)]
    mid = hr.qps_at(front, 0.85)
    assert mid is not None
    assert math.isclose(mid, math.sqrt(1000 * 100))
    assert hr.qps_at(front, 0.80) == pytest.approx(1000)
    assert hr.qps_at(front, 0.79) is None
    assert hr.qps_at(front, 0.91) is None


def run(
    lib: str, m: int, points: list[tuple[float, float]], dataset: str = "d"
) -> list[dict[str, Any]]:
    build = {
        "type": "build",
        "lib": lib,
        "dataset": dataset,
        "metric": "l2",
        "n": 100,
        "M": m,
        "ef_construction": 200,
        "seed": 0,
        "build_threads": 8,
        "build_seconds": 1.0,
        "index_bytes": 10,
    }
    return [
        {
            "build": build,
            "search": {
                "type": "search",
                "lib": lib,
                "dataset": dataset,
                "M": m,
                "ef": 10 * (i + 1),
                "k": 10,
                "queries": 5,
                "recall": r,
                "qps_median": q,
                "qps_min": q,
                "qps_max": q,
                "repeats": 5,
            },
        }
        for i, (r, q) in enumerate(points)
    ]


def test_verdict_uses_the_smallest_ratio() -> None:
    ours = run("lodestone", 16, [(0.80, 900), (0.99, 90)])
    theirs = run("hnswlib", 16, [(0.80, 1000), (0.99, 100)])
    s = hr.compare(ours + theirs)
    assert s["verdict"] == "reproduced"
    assert s["settings"][0]["min_ratio"] == pytest.approx(0.9)
    slow = run("lodestone", 16, [(0.80, 900), (0.99, 70)])
    s = hr.compare(slow + theirs)
    assert s["verdict"] == "not reproduced"
    assert s["settings"][0]["min_ratio_at_recall"] == pytest.approx(0.99)


def test_a_setting_without_shared_recall_is_kept_and_fails_the_verdict() -> None:
    ours = run("lodestone", 8, [(0.50, 900), (0.60, 500)])
    theirs = run("hnswlib", 8, [(0.85, 1000), (0.95, 100)])
    s = hr.compare(ours + theirs)
    assert s["settings"][0]["passes"] is None
    assert s["verdict"] == "not reproduced"


def write_raw(tmp: Path, runs: list[dict[str, Any]]) -> Path:
    raw = tmp / "raw"
    raw.mkdir()
    (raw / "meta.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
    lines = []
    last = None
    for r in runs:
        if r["build"] is not last:
            lines.append(json.dumps(r["build"]))
            last = r["build"]
        lines.append(json.dumps(r["search"]))
    (raw / "d.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return raw


def test_record_then_report_and_refuse_unrecorded(tmp_path: Path) -> None:
    raw = write_raw(
        tmp_path,
        run("lodestone", 16, [(0.8, 900), (0.9, 300)])
        + run("hnswlib", 16, [(0.8, 1000), (0.9, 320)]),
    )
    registry = Registry(tmp_path / "trials.jsonl")
    _, runs = hr.load_runs(raw)
    with pytest.raises(SystemExit, match="not in the registry"):
        hr.check_registered(runs, "s", registry)
    assert hr.record(raw, "s", None, registry) == 4
    assert registry.trials[0].code_version == "abc"
    hr.check_registered(runs, "s", Registry(tmp_path / "trials.jsonl"))
    with pytest.raises(Exception, match="already trial"):
        hr.record(raw, "s", None, registry)
