from __future__ import annotations

import json
from pathlib import Path

import pytest

from lodestone import service_bench


def write(out: Path, repeat: int, seconds: float) -> None:
    result = {"records": 100, "dim": 4, "queries": 5, "load_seconds": seconds}
    run = {
        "repeat": repeat,
        "dataset": "toy",
        "binary_commit": "abc",
        "utc_start": f"2026-12-22T10:0{repeat}:00Z",
        "utc_end": f"2026-12-22T10:0{repeat}:50Z",
        "result": result | {"search_alone": {"p50_us": seconds * 10}},
    }
    (out / f"repeat-{repeat}.json").write_text(json.dumps(run), encoding="utf-8")


def test_report_takes_the_median_of_each_number(tmp_path: Path) -> None:
    for repeat, seconds in ((1, 3.0), (2, 1.0), (3, 2.0)):
        write(tmp_path, repeat, seconds)
    (tmp_path / "load.csv").write_text("utc,cpus\n", encoding="utf-8")
    summary = json.loads(service_bench.report(tmp_path).read_text(encoding="utf-8"))
    assert summary["repeats"] == 3
    assert summary["median"]["load_seconds"] == 2.0
    assert summary["median"]["search_alone.p50_us"] == 20.0


def test_an_empty_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        service_bench.repeats(tmp_path)
