import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lodestone import filter_replay as fr

NQ = 4


def level_line(workload: str, level: float, passing: list[int], probe: list[int]) -> dict[str, Any]:
    return {
        "type": "per_query_level",
        "dataset": "sift-128-euclidean",
        "workload": workload,
        "split": "calib",
        "sample_skip": 0,
        "level": level,
        "lines": list(range(NQ)),
        "want": [10] * NQ,
        "passing": passing,
        "probe_passing": probe,
        "probe_seen": [98] * NQ,  # rate = (passing + 1) / 100
    }


def pq_line(
    workload: str, level: float, method: str, ef: int, hits: list[int], us: list[float]
) -> dict[str, Any]:
    return {
        "type": "per_query",
        "dataset": "sift-128-euclidean",
        "workload": workload,
        "split": "calib",
        "sample_skip": 0,
        "level": level,
        "method": method,
        "ef": ef,
        "hits": hits,
        "us": us,
    }


def write_run(tmp: Path, lines: list[dict[str, Any]], gz: bool = False) -> Path:
    d = tmp / "perquery"
    d.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(x) + "\n" for x in lines)
    if gz:
        with gzip.open(d / "sift-128-euclidean.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        (d / "sift-128-euclidean.jsonl").write_text(text, encoding="utf-8")
    return tmp


def cell_lines(workload: str = "w", level: float = 0.01) -> list[dict[str, Any]]:
    # Queries 0 and 1: locally sparse (probe rate 0.01); 2 and 3: dense (rate 0.9).
    return [
        level_line(workload, level, [5000, 5000, 5000, 5000], [0, 0, 89, 89]),
        pq_line(workload, level, "exact", 0, [10] * NQ, [1000.0] * NQ),
        pq_line(workload, level, "probe", 0, [0] * NQ, [5.0] * NQ),
        # The traversal is right on dense queries only; it stops climbing after ef 32.
        pq_line(workload, level, "traverse2", 10, [2, 2, 10, 10], [100.0] * NQ),
        pq_line(workload, level, "traverse2", 32, [3, 3, 10, 10], [200.0] * NQ),
        # Navigating is right on dense queries and slow on sparse ones.
        pq_line(workload, level, "navigate", 10, [9, 9, 10, 10], [5000.0, 5000.0, 50.0, 50.0]),
        pq_line(workload, level, "navigate", 32, [10, 10, 10, 10], [9000.0, 9000.0, 80.0, 80.0]),
        pq_line(workload, level, "navigate", 64, [10, 10, 10, 10], [9500.0, 9500.0, 90.0, 90.0]),
    ]


def test_loads_cells_and_carries_a_stopped_plan_forward(tmp_path: Path) -> None:
    for gz in (False, True):
        run = write_run(tmp_path / str(gz), cell_lines(), gz=gz)
        cells = fr.load_cells(run)
        assert list(cells) == [("sift-128-euclidean", "w", 0.01)]
        c = cells[("sift-128-euclidean", "w", 0.01)]
        assert c.efs == [10, 32, 64]
        assert c.hits.shape == (3, 3, NQ)
        # The traversal has no ef 64 line: it keeps its ef 32 point there.
        assert list(c.hits[1, 2]) == [3, 3, 10, 10]
        assert list(c.us[1, 2]) == [200.0] * NQ
        # The exact scan does not depend on ef.
        assert np.all(c.us[0] == 1000.0)
        assert np.allclose(c.rate, [0.01, 0.01, 0.9, 0.9])


def test_a_cell_missing_a_method_is_left_out(tmp_path: Path) -> None:
    lines = [x for x in cell_lines() if x.get("method") != "probe"]
    assert fr.load_cells(write_run(tmp_path, lines)) == {}


def test_remeasured_cells_replace_the_first_measurement(tmp_path: Path) -> None:
    run = write_run(tmp_path, cell_lines())
    again = cell_lines()
    again[1] = pq_line("w", 0.01, "exact", 0, [10] * NQ, [7.0] * NQ)
    write_run(tmp_path / "remeasure", again)
    c = fr.load_cells(run)[("sift-128-euclidean", "w", 0.01)]
    assert np.all(c.us[0] == 7.0)


def test_plans_follow_the_rule_of_the_cpp_planner(tmp_path: Path) -> None:
    c = fr.load_cells(write_run(tmp_path, cell_lines()))[("sift-128-euclidean", "w", 0.01)]
    # c * r = 50 for sparse queries, 4500 for dense ones.
    assert list(fr.plans_for(c, 0, 0.0, 2.0)) == [1, 1, 1, 1]  # probe off: traverse
    assert list(fr.plans_for(c, 5000, 0.0, 2.0)) == [0, 0, 0, 0]  # c <= T
    assert list(fr.plans_for(c, 0, 50.0, 2.0)) == [0, 0, 1, 1]  # c * r <= K
    assert list(fr.plans_for(c, 0, 50.0, 0.5)) == [0, 0, 2, 2]  # dense ones navigate
    assert list(fr.plans_for(c, 0, 0.0, 0.005)) == [2, 2, 2, 2]  # tau below every rate


def test_replay_sums_the_chosen_plans(tmp_path: Path) -> None:
    c = fr.load_cells(write_run(tmp_path, cell_lines()))[("sift-128-euclidean", "w", 0.01)]
    r = fr.replay(c, 0, 50.0, 0.5)
    # Exact for 0 and 1, navigate for 2 and 3: recall 1.0 at every ef. At ef 10 the time is
    # 2 * 1000 + 2 * 50, plus the probe for all four queries (none is decided by T).
    assert r["best_recall"] == 1.0
    assert r["qps"] == pytest.approx(NQ / ((2 * 1000 + 2 * 50 + 4 * 5) * 1e-6))
    assert r["shares"] == [0.5, 0.0, 0.5]
    # Probe off and T = 0: traversal everywhere, which never reaches 0.95 here.
    assert fr.replay(c, 0, 0.0, 2.0)["qps"] is None


def test_fit_rules_out_failing_candidates_and_picks_the_fastest(tmp_path: Path) -> None:
    lines = cell_lines("a", 0.01) + cell_lines("b", 0.02)
    cells = list(fr.load_cells(write_run(tmp_path, lines)).values())
    out = fr.fit(cells)
    n = len(fr.GRID_T) * len(fr.GRID_K) * len(fr.GRID_TAU)
    assert len(out["candidates"]) == n
    chosen = out["chosen"]
    # Exact for the sparse pair and navigate for the dense pair is the fastest that covers.
    assert chosen["navigate_rate"] <= 0.9
    for c in cells:
        assert list(
            fr.plans_for(c, chosen["threshold"], chosen["probe_limit"], chosen["navigate_rate"])
        ) == [
            0,
            0,
            2,
            2,
        ]
    # Ties go to the smallest T and K and the largest tau among those that do this.
    assert chosen["threshold"] == 0
    assert chosen["probe_limit"] == 50.0
    assert chosen["navigate_rate"] == 0.9
    # Without the probe the only covering rule is the exact scan for everything.
    assert out["count_only"]["threshold"] == 5000
    assert out["count_only"]["score"] < chosen["score"]
    assert all(
        (cand["score"] == -math.inf) == (cand["cells_reaching"] < 2) for cand in out["candidates"]
    )
