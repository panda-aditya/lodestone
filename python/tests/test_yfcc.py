import json
from pathlib import Path

import numpy as np
import pytest

from lodestone import yfcc
from lodestone.binfile import read_bin


def write_u8bin(path: Path, x: np.ndarray) -> None:
    with path.open("wb") as f:
        np.array(x.shape, dtype=np.uint32).tofile(f)
        x.astype(np.uint8).tofile(f)


def write_raw_spmat(path: Path, rows: list[list[int]], cols: int) -> None:
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(r) for r in rows])
    idx = np.array([t for r in rows for t in r], dtype=np.int32)
    yfcc.write_spmat(path, ptr, idx, cols)


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, list[list[int]]]:
    monkeypatch.setattr(yfcc, "SUBSET", 500)
    monkeypatch.setattr(yfcc, "CALIB", 5)
    rng = np.random.default_rng(0)
    n, d, cols = 2000, 6, 12
    raw = tmp_path / "raw"
    raw.mkdir()
    write_u8bin(raw / "base.10M.u8bin", rng.integers(0, 256, size=(n, d)))
    # Tag t is on roughly 1 row in (t + 1); rows list tags unsorted, some twice.
    base_tags = [[t for t in range(cols) if rng.random() < 1 / (t + 1)][::-1] * 2 for _ in range(n)]
    write_raw_spmat(raw / "base.metadata.10M.spmat", base_tags, cols)
    nq = 40
    write_u8bin(raw / "query.public.100K.u8bin", rng.integers(0, 256, size=(nq, d)))
    q_tags = [
        [int(rng.integers(cols))] if i % 2 else [0, int(rng.integers(1, cols))] for i in range(nq)
    ]
    write_raw_spmat(raw / "query.metadata.public.100K.spmat", q_tags, cols)
    return raw, tmp_path / "out", base_tags


def test_subset_keeps_rows_and_their_tags(small: tuple[Path, Path, list[list[int]]]) -> None:
    raw, out, base_tags = small
    yfcc.build(raw, out)
    ids = np.fromfile(out / "base_ids.i64bin", dtype=np.int64)[1:]
    assert ids.size == 500
    assert np.all(np.diff(ids) > 0)
    full = yfcc.read_u8bin(raw / "base.10M.u8bin")
    assert np.array_equal(read_bin(out / "base.fbin"), full[ids].astype(np.float32))
    rows, cols, ptr, idx = yfcc.read_spmat(out / "filters" / "labels.spmat")
    assert (rows, cols) == (500, 12)
    for j in range(0, 500, 37):
        assert list(idx[ptr[j] : ptr[j + 1]]) == sorted(set(base_tags[ids[j]]))


def test_queries_are_bucketed_by_exact_counts(small: tuple[Path, Path, list[list[int]]]) -> None:
    raw, out, _ = small
    manifest = yfcc.build(raw, out)
    _, _, ptr, idx = yfcc.read_spmat(out / "filters" / "labels.spmat")
    sets = [set(idx[ptr[j] : ptr[j + 1]].tolist()) for j in range(500)]
    lines = [json.loads(x) for x in (out / "filters" / "tags.jsonl").read_text().splitlines()]
    assert len(lines) == manifest["queries_public"] - manifest["queries_dropped_under_min_passing"]
    assert [x["q"] for x in lines] == list(range(len(lines)))
    for line in lines:
        count = sum(1 for s in sets if set(line["all_of"]) <= s)
        assert count >= yfcc.MIN_PASSING
        assert line["level"] == yfcc.bucket(count / 500)
    assert read_bin(out / "query.fbin").shape[0] == len(lines)


def test_same_seed_same_bytes(small: tuple[Path, Path, list[list[int]]], tmp_path: Path) -> None:
    raw, out, _ = small
    a = yfcc.build(raw, out)
    b = yfcc.build(raw, tmp_path / "again")
    assert a["sha256"] == b["sha256"]


def test_bucket_edges() -> None:
    assert yfcc.bucket(0.9) == 0.5
    assert yfcc.bucket(0.01) == 0.01
    assert yfcc.bucket(0.0099) == 0.005
    assert yfcc.bucket(0.000001) == yfcc.EDGES[-1]
