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
    with pytest.raises(SystemExit, match="not in the registry"):
        hr.check_registered(raw, "s", registry)
    assert hr.record(raw, "s", None, registry) == 4
    assert registry.trials[0].code_version == "abc"
    hr.check_registered(raw, "s", Registry(tmp_path / "trials.jsonl"))
    with pytest.raises(Exception, match="already trial"):
        hr.record(raw, "s", None, registry)


def interleaved(m: int, start: str, end: str, dataset: str = "d") -> list[str]:
    """The lines lodestone_bench_hnsw --lib both writes for one setting and one ef."""
    lines = []
    for lib in ("lodestone", "hnswlib"):
        lines.append(
            json.dumps(
                {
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
            )
        )
    for lib, qps in (("lodestone", 900.0), ("hnswlib", 1000.0)):
        lines.append(
            json.dumps(
                {
                    "type": "search",
                    "lib": lib,
                    "dataset": dataset,
                    "M": m,
                    "ef": 10,
                    "k": 10,
                    "queries": 5,
                    "recall": 0.9,
                    "qps_median": qps,
                    "qps_min": qps,
                    "qps_max": qps,
                    "repeats": 5,
                    "mode": "interleaved",
                    "utc_start": start,
                    "utc_end": end,
                }
            )
        )
    return lines


def test_interleaved_files_pair_each_search_line_with_its_own_build(tmp_path: Path) -> None:
    (tmp_path / "d.jsonl").write_text(
        "\n".join(interleaved(16, "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z")) + "\n",
        encoding="utf-8",
    )
    _, runs = hr.load_runs(tmp_path)
    assert [(r["build"]["lib"], r["search"]["lib"]) for r in runs] == [
        ("lodestone", "lodestone"),
        ("hnswlib", "hnswlib"),
    ]


def test_load_flags_only_settings_searched_under_too_much_outside_load(tmp_path: Path) -> None:
    lines = interleaved(8, "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z")
    lines += interleaved(16, "2026-01-01T00:02:00Z", "2026-01-01T00:03:00Z")
    (tmp_path / "d.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    samples = ["utc,other_cpus"]
    samples += [f"2026-01-01T00:00:{s:02d}Z,0.200" for s in range(5, 60, 5)]
    samples += [f"2026-01-01T00:02:{s:02d}Z,3.000" for s in range(5, 60, 5)]
    (tmp_path / "load.csv").write_text("\n".join(samples) + "\n", encoding="utf-8")
    assert hr.flagged(tmp_path) == [("d", 16)]
    runs, replaced = hr.load_with_remeasure(tmp_path)
    s = hr.compare(runs, hr.load_samples(tmp_path), replaced)
    assert [x["load"]["flagged"] for x in s["settings"]] == [False, True]
    assert s["still_flagged"] == [{"dataset": "d", "M": 16}]


def test_a_remeasurement_replaces_the_first_measurement(tmp_path: Path) -> None:
    (tmp_path / "d.jsonl").write_text(
        "\n".join(interleaved(16, "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z")) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "remeasure").mkdir()
    again = [
        line.replace("900.0", "950.0")
        for line in interleaved(16, "2026-01-01T01:00:00Z", "2026-01-01T01:01:00Z")
    ]
    (tmp_path / "remeasure" / "d.jsonl").write_text("\n".join(again) + "\n", encoding="utf-8")
    runs, replaced = hr.load_with_remeasure(tmp_path)
    assert replaced == {("d", 16)}
    assert sorted(r["search"]["qps_median"] for r in runs) == [950.0, 1000.0]
    registry = Registry(tmp_path.parent / f"{tmp_path.name}-trials.jsonl")
    assert hr.record(tmp_path, "s", "abc", registry) == 4
    assert {t.config["study"] for t in registry.trials} == {"s", "s-remeasure"}
    hr.check_registered(tmp_path, "s", registry)
