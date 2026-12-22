import json
from pathlib import Path
from typing import Any

import pytest

from lodestone import filter_eval as fe
from lodestone import hnsw_repro as hr
from lodestone.hnsw_repro import Point
from lodestone.registry import Registry


def row(method: str, level: float, ef: int, recall: float, qps: float, **kw: Any) -> dict[str, Any]:
    r = {
        "type": "filter_search",
        "dataset": "sift-128-euclidean",
        "workload": "label-rand",
        "values": "",
        "split": "calib",
        "level": level,
        "method": method,
        "ef": ef,
        "k": 10,
        "queries": 1000,
        "passing_mean": level * 1_000_000,
        "allow_us": 50.0,
        "recall": recall,
        "qps_median": qps,
        "qps_min": qps * 0.9,
        "qps_max": qps * 1.1,
        "distances_mean": 100.0,
        "exact_share": 0.0,
        "threshold": 0,
        "passes": 5,
        "expansion": 2,
        "M": 32,
        "ef_construction": 200,
        "repeats": 5,
        "search_cpu": 2,
        "utc_start": "2026-12-16T10:00:00Z",
        "utc_end": "2026-12-16T10:01:00Z",
    }
    return r | kw


def test_qps_reaching_uses_the_first_point_below_the_front() -> None:
    front = [Point(0.97, 800.0), Point(0.99, 400.0)]
    assert fe.qps_reaching(front, 0.95) == 800.0
    assert fe.qps_reaching(front, 0.99) == pytest.approx(400.0)
    assert fe.qps_reaching(front, 0.995) is None
    assert fe.qps_reaching([], 0.9) is None


def test_calibration_prefers_exact_where_it_is_faster() -> None:
    rows = []
    # Exact gets slower as more passes; traversal gets faster.
    for level, exact_qps, trav in [
        (0.001, 20000.0, 2000.0),
        (0.01, 3000.0, 4000.0),
        (0.1, 300.0, 8000.0),
    ]:
        rows.append(row("exact", level, 0, 1.0, exact_qps, exact_share=1.0))
        rows += [
            row("traverse2", level, 32, 0.9, trav * 2),
            row("traverse2", level, 64, 0.97, trav),
        ]
    result = fe.calibrate(rows)["sift-128-euclidean"]
    # Exact for 1,000 passing only: T sits between 1,000 and 10,000.
    assert result["threshold"] == round((1000 * 10000) ** 0.5)


def test_calibration_rules_out_traversal_that_never_reaches_the_bar() -> None:
    rows = [
        row("exact", 0.001, 0, 1.0, 100.0, exact_share=1.0),
        row("traverse2", 0.001, 64, 0.8, 5000.0),  # fast but never reaches 0.95
        row("exact", 0.1, 0, 1.0, 10.0, exact_share=1.0),
        row("traverse2", 0.1, 64, 0.99, 3000.0),
    ]
    assert fe.calibrate(rows)["sift-128-euclidean"]["threshold"] == round((1000 * 100000) ** 0.5)


def test_report_applies_both_criteria() -> None:
    rows = [
        row("planner", 0.01, 64, 0.96, 3000.0, split="test"),
        row("hnswlib", 0.01, 64, 0.96, 1000.0, split="test"),
        row("planner", 0.001, 64, 0.96, 500.0, split="test"),
        row("hnswlib", 0.001, 64, 0.97, 900.0, split="test"),  # faster: criterion 2 fails here
        row(
            "planner", 0.1, 64, 0.90, 9000.0, split="test"
        ),  # never reaches 0.95: criterion 1 fails
    ]
    out = fe.report(rows, [], set())
    assert not out["criterion_1_coverage"]["passes"]
    assert out["criterion_1_coverage"]["failures"] == [["sift-128-euclidean", "label-rand", 0.1]]
    assert not out["criterion_2_against_hnswlib"]["passes"]
    assert [f[2] for f in out["criterion_2_against_hnswlib"]["failures"]] == [0.001]
    head = {(h["workload"], h["level"]): h for h in out["headline"]}
    h = head[("label-rand", 0.01)]
    assert h["planner"]["qps_at_0.95"] == pytest.approx(3000.0)
    assert h["planner_end_to_end_qps"] == pytest.approx(1 / (1 / 3000 + 50e-6))


def test_a_dataset_without_a_pass_bar_is_not_judged() -> None:
    rows = [
        row("planner", 0.1, 64, 0.90, 100.0, split="test", dataset="arxiv-1m", workload="cat-own"),
        row("hnswlib", 0.1, 64, 0.97, 900.0, split="test", dataset="arxiv-1m", workload="cat-own"),
    ]
    out = fe.report(rows, [], set())
    assert out["criterion_1_coverage"] == {"passes": None, "failures": []}
    assert out["criterion_2_against_hnswlib"] == {"passes": None, "failures": []}
    assert fe.verdict(None) == "not judged"


def test_unrecorded_points_are_refused(tmp_path: Path) -> None:
    raw = tmp_path / "run"
    raw.mkdir()
    rows = [row("planner", 0.01, 64, 0.96, 3000.0), row("hnswlib", 0.01, 64, 0.96, 1000.0)]
    (raw / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    registry = Registry(tmp_path / "trials.jsonl")
    with pytest.raises(SystemExit):
        fe.check_registered(raw, "s", registry)
    assert fe.record(raw, "s", "abc", registry) == 2
    fe.check_registered(raw, "s", registry)


def test_remeasured_cells_replace_the_first_measurement(tmp_path: Path) -> None:
    raw = tmp_path / "run"
    (raw / "remeasure").mkdir(parents=True)
    first = [row("planner", 0.01, 64, 0.96, 3000.0), row("planner", 0.1, 64, 0.96, 5000.0)]
    again = [row("planner", 0.01, 64, 0.96, 3500.0)]
    (raw / "a.jsonl").write_text("\n".join(json.dumps(r) for r in first) + "\n", encoding="utf-8")
    (raw / "remeasure" / "a.jsonl").write_text(json.dumps(again[0]) + "\n", encoding="utf-8")
    rows, replaced = fe.load_with_remeasure(raw)
    assert replaced == {("sift-128-euclidean", "label-rand", 0.01)}
    assert sorted(r["qps_median"] for r in rows) == [3500.0, 5000.0]


def test_a_cell_that_windows_paged_out_is_flagged(tmp_path: Path) -> None:
    (tmp_path / "arxiv-1m.jsonl").write_text(
        json.dumps(row("planner", 0.1, 64, 0.97, 900.0, dataset="arxiv-1m")) + "\n"
    )
    load = tmp_path / "load.csv"
    load.write_text("utc,other_cpus,pages_in_per_s\n2026-12-16T10:00:30Z,0.100,12000\n")
    assert fe.flagged(tmp_path) == [("arxiv-1m", "label-rand", 0.1)]
    rows = fe.load_points(tmp_path)
    out = fe.report(rows, hr.load_samples(tmp_path), set(), hr.paging_samples(tmp_path))
    assert out["still_flagged"] == [["arxiv-1m", "label-rand", 0.1]]
    load.write_text("utc,other_cpus,pages_in_per_s\n2026-12-16T10:00:30Z,0.100,20\n")
    assert fe.flagged(tmp_path) == []
    load.write_text("utc,other_cpus\n2026-12-16T10:00:30Z,0.100\n")  # before D-078
    assert fe.flagged(tmp_path) == []


def test_paging_is_judged_for_each_method_and_a_slow_median_is_flagged(tmp_path: Path) -> None:
    key = ("arxiv-1m", "label-rand", 0.1)
    ours = row("planner", 0.1, 64, 0.97, 900.0, dataset="arxiv-1m")
    theirs = row("hnswlib", 0.1, 64, 0.97, 500.0, dataset="arxiv-1m")
    theirs |= {"utc_start": "2026-12-16T11:00:00Z", "utc_end": "2026-12-16T11:01:00Z"}
    points = tmp_path / "arxiv-1m.jsonl"
    points.write_text(json.dumps(ours) + "\n" + json.dumps(theirs) + "\n")
    load = tmp_path / "load.csv"
    header = "utc,other_cpus,pages_in_per_s\n"
    # 3,000 pages a second during one method is over the limit, though the mean is not.
    load.write_text(header + "2026-12-16T10:00:30Z,0.1,0\n2026-12-16T11:00:30Z,0.1,3000\n")
    assert fe.flagged(tmp_path) == [key]
    load.write_text(header + "2026-12-16T10:00:30Z,0.1,0\n2026-12-16T11:00:30Z,0.1,0\n")
    assert fe.flagged(tmp_path) == []
    theirs |= {"qps_max": 700.0}  # median 500
    points.write_text(json.dumps(ours) + "\n" + json.dumps(theirs) + "\n")
    assert fe.flagged(tmp_path) == [key]
