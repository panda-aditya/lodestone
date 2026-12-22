from __future__ import annotations

import json
from pathlib import Path

import pytest

from lodestone import pq_bench


def point(key: str, recall: float, qps: float, **more: object) -> dict[str, object]:
    base = {"dataset": "toy", "key": key, "recall@10": recall, "qps": qps, "rerank_bytes": 0}
    return base | {"search_bytes": 1600} | more


def test_summary_keeps_the_front_and_the_fastest_setting_at_each_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pq_bench, "vectors_in", lambda name: 100)
    rows = [
        point("a", 0.70, 900.0, method="hnsw", ef=10),
        point("b", 0.92, 500.0, method="hnsw", ef=20),
        point("c", 0.91, 400.0, method="hnsw", ef=30),  # beaten by b
        point("d", 0.96, 100.0, method="hnsw", ef=40),
        point("e", 0.85, 300.0, method="ivf-pq", m=8, nprobe=4),
        point("f", 0.80, 700.0, method="hnsw-pq", m=8, ef=10, rerank=True, rerank_bytes=5000),
        point("g", 0.60, 800.0, method="hnsw-pq", m=8, ef=10, rerank=False),
    ]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (tmp_path / "toy.jsonl").write_text(text, encoding="utf-8")

    table = pq_bench.report(tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    by = {f["family"]: f for f in result["families"]}
    assert set(by) == {"hnsw", "ivf-pq m=8", "hnsw-pq m=8 re-rank", "hnsw-pq m=8 codes only"}
    assert by["hnsw"]["front"] == [[0.70, 900.0, 10], [0.92, 500.0, 20], [0.96, 100.0, 40]]
    assert by["hnsw"]["qps_at"] == {"0.80": 500.0, "0.90": 500.0, "0.95": 100.0, "0.99": None}
    assert by["hnsw"]["search_bytes_per_vector"] == 16.0
    assert by["hnsw-pq m=8 re-rank"]["rerank_bytes_per_vector"] == 50.0
    assert not by["hnsw-pq m=8 codes only"]["rerank"]
    assert "| toy | ivf-pq m=8 | 0.80 | 300 | nprobe 4 | 16 | 0 |" in table
