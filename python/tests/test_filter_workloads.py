import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lodestone import filter_workloads as fw
from lodestone.binfile import write_bin

N = 2000
NQ = 12
DIM = 8


def read_spmat(path: Path) -> tuple[int, int, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    rows, cols, nnz = np.frombuffer(raw[:24], dtype="<i8")
    indptr = np.frombuffer(raw[24 : 24 + 8 * (rows + 1)], dtype="<i8")
    start = 24 + 8 * (rows + 1)
    indices = np.frombuffer(raw[start : start + 4 * nnz], dtype="<i4")
    assert len(raw) == start + 8 * nnz
    return int(rows), int(cols), indptr, indices


def read_i64bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    count, dim = np.frombuffer(raw[:8], dtype="<u4")
    assert dim == 1
    return np.frombuffer(raw[8:], dtype="<i8", count=int(count))


def make_dataset(root: Path) -> Path:
    rng = np.random.default_rng(1)
    root.mkdir(parents=True)
    write_bin(root / "base.fbin", rng.standard_normal((N, DIM)).astype("<f4"))
    write_bin(root / "query.fbin", rng.standard_normal((NQ, DIM)).astype("<f4"))
    return root


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    d = make_dataset(tmp_path_factory.mktemp("w") / "set")
    return d, fw.generate(d, "l2", 7)


def lines(d: Path, workload: str) -> list[dict[str, Any]]:
    text = (d / "filters" / f"{workload}.jsonl").read_text(encoding="utf-8")
    return [json.loads(s) for s in text.splitlines()]


def test_label_layout_counts() -> None:
    assert fw.cluster_counts() == [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    assert fw.cluster_label_base()[0] == 72
    assert fw.total_labels() == 72 + 1887


def test_every_file_is_listed_with_its_hash(generated: tuple[Path, dict[str, Any]]) -> None:
    d, manifest = generated
    names = {p.name for p in (d / "filters").iterdir()} - {"manifest.json"}
    assert set(manifest["sha256"]) == names
    for name, digest in manifest["sha256"].items():
        assert fw.sha256(d / "filters" / name) == digest


def test_labels_are_csr_sorted_and_cover_every_level(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    d, _ = generated
    rows, cols, indptr, indices = read_spmat(d / "filters" / "labels.spmat")
    assert rows == N
    assert cols == fw.total_labels()
    for i in range(rows):
        row = indices[indptr[i] : indptr[i + 1]]
        assert np.all(np.diff(row) > 0)
        # One cluster label per level.
        assert int(np.sum(row >= fw.cluster_label_base()[0])) == len(fw.LEVELS)
    # Random labels at level 0.5 are on about half the vectors.
    on = np.isin(indices, [fw.rand_label(0, j) for j in range(fw.RAND_LABELS_PER_LEVEL)])
    assert 0.45 < on.sum() / (N * fw.RAND_LABELS_PER_LEVEL) < 0.55


def test_workload_shapes(generated: tuple[Path, dict[str, Any]]) -> None:
    d, _ = generated
    for w in fw.WORKLOADS:
        rows = lines(d, w)
        levels_used = [s for s in fw.LEVELS if w != "mixed" or s <= 0.05]
        assert len(rows) == NQ * len(levels_used), w
        assert {r["q"] for r in rows} == set(range(NQ))
    for r in lines(d, "range-pos") + lines(d, "range-neg"):
        lo, hi = r["range"]
        assert hi - lo + 1 == max(1, round(r["level"] * N))
        assert 0 <= lo <= hi < N
    for r in lines(d, "range-rand"):
        lo, hi = r["range"]
        assert hi - lo + 1 == max(1, round(r["level"] * fw.VALUE_SPAN))


def test_negative_cluster_is_not_the_positive_one(generated: tuple[Path, dict[str, Any]]) -> None:
    d, _ = generated
    pos = lines(d, "label-pos")
    neg = lines(d, "label-neg")
    assert all(p["any_of"] != n["any_of"] for p, n in zip(pos, neg, strict=True))


def test_projection_ranks_are_a_permutation(generated: tuple[Path, dict[str, Any]]) -> None:
    d, _ = generated
    ranks = read_i64bin(d / "filters" / "values-proj.i64bin")
    assert sorted(ranks.tolist()) == list(range(N))


def test_same_seed_same_bytes(tmp_path: Path, generated: tuple[Path, dict[str, Any]]) -> None:
    _, first = generated
    again = fw.generate(make_dataset(tmp_path / "again"), "l2", 7)
    assert again["sha256"] == first["sha256"]
