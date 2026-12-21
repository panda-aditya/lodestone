"""The pybind11 module, checked against numpy and against itself.

Skipped where the module isn't built (docs/PYTHON.md shows how); CI builds it.
"""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

core: Any = pytest.importorskip("lodestone._core")
F32 = npt.NDArray[np.float32]
Data = tuple[F32, F32]


def brute_force(base: F32, queries: F32, k: int) -> npt.NDArray[np.intp]:
    d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


@pytest.fixture(scope="module")
def data() -> Data:
    rng = np.random.default_rng(7)
    return rng.standard_normal((2000, 24), dtype=np.float32), rng.standard_normal(
        (30, 24), dtype=np.float32
    )


def test_exact_knn_matches_numpy(data: Data) -> None:
    base, queries = data
    ids, dists = core.exact_knn(base, queries, core.Metric.L2, 10)
    assert ids.shape == (30, 10)
    assert dists.dtype == np.float32
    np.testing.assert_array_equal(ids, brute_force(base, queries, 10))
    assert np.all(np.diff(dists, axis=1) >= 0)


def test_exact_knn_cosine_ignores_vector_length(data: Data) -> None:
    base, queries = data
    a, _ = core.exact_knn(base, queries, core.Metric.COSINE, 5)
    b, _ = core.exact_knn(base * 3.0, queries * 0.5, core.Metric.COSINE, 5)
    np.testing.assert_array_equal(a, b)


def build(base: F32, metric: Any = None, threads: int = 1) -> Any:
    metric = core.Metric.L2 if metric is None else metric
    index = core.HnswIndex(
        base.shape[1], metric, M=16, ef_construction=100, seed=3, capacity=len(base)
    )
    index.add(base, threads=threads)
    return index


def test_hnsw_with_large_ef_finds_the_exact_neighbours(data: Data) -> None:
    base, queries = data
    index = build(base)
    assert len(index) == len(base)
    ids, _ = index.search(queries, 10, 400)
    exact, _ = core.exact_knn(base, queries, core.Metric.L2, 10)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, exact, strict=True)])
    assert recall >= 0.99


def test_search_results_do_not_depend_on_threads(data: Data) -> None:
    base, queries = data
    index = build(base)
    a = index.search(queries, 10, 50, threads=1)
    b = index.search(queries, 10, 50, threads=4)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_single_threaded_build_is_byte_identical(data: Data) -> None:
    base, _ = data
    assert build(base).serialize() == build(base).serialize()


def test_save_and_load_round_trip(data: Data, tmp_path: Path) -> None:
    base, queries = data
    index = build(base)
    path = tmp_path / "index.lodestone"
    index.save(path)
    loaded = core.HnswIndex.load(path)
    assert loaded.serialize() == index.serialize()
    np.testing.assert_array_equal(loaded.search(queries, 5, 64)[0], index.search(queries, 5, 64)[0])


def test_filtered_search_returns_only_allowed_ids(data: Data) -> None:
    base, queries = data
    index = build(base)
    n = len(base)
    # Label 1 on every tenth vector, label 2 on the rest; values are the ids.
    labels = np.where(np.arange(n) % 10 == 0, 1, 2).astype(np.uint32)
    offsets = np.arange(n + 1, dtype=np.uint32)
    attrs = core.FilterIndex(offsets, labels, np.arange(n, dtype=np.int64))
    assert attrs.count(any_of=[1]) == 200
    assert attrs.count(range=(100, 199)) == 100
    assert attrs.count(any_of=[1], range=(0, 999)) == 100
    ids, _ = index.search_filtered(queries, 10, 64, attrs, any_of=[1])
    assert np.all(ids % 10 == 0)
    # Forcing the exact plan gives exactly the brute-force answer over allowed ids.
    params = core.FilterSearchParams()
    params.force = core.FilterPlan.EXACT
    forced, _ = index.search_filtered(queries, 10, 64, attrs, any_of=[1], params=params)
    allowed = attrs.allowed(any_of=[1])
    exact, _ = core.exact_knn(base[allowed], queries, core.Metric.L2, 10)
    np.testing.assert_array_equal(forced, allowed[exact])


def test_filter_with_fewer_matches_than_k_pads_with_minus_one(data: Data) -> None:
    base, queries = data
    index = build(base)
    # With so few matches the planner should scan them exactly (as Phase 3 tunes it to);
    # the default threshold of 0 would send even three ids through the graph walk.
    params = core.FilterSearchParams()
    params.exact_threshold = 1000
    allowed = np.array([5, 9, 11], dtype=np.uint32)
    ids, dists = index.search_allowed(queries[:2], 10, 64, allowed, params=params)
    assert np.all(np.sort(ids[:, :3], axis=1) == [5, 9, 11])
    assert np.all(ids[:, 3:] == -1)
    assert np.all(np.isinf(dists[:, 3:]))


def test_wrong_dimension_is_an_error(data: Data) -> None:
    base, _ = data
    index = build(base[:100])
    with pytest.raises(ValueError, match="dimension"):
        index.search(np.zeros((1, 5), dtype=np.float32), 1, 10)
