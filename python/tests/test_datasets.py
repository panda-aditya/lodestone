import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from lodestone import datasets
from lodestone.binfile import read_bin


def make_hdf5(path: Path, n: int = 50, nq: int = 5, dim: int = 8, k: int = 10) -> None:
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["train"] = rng.standard_normal((n, dim)).astype(np.float32)
        f["test"] = rng.standard_normal((nq, dim)).astype(np.float32)
        f["neighbors"] = rng.integers(0, n, size=(nq, k)).astype(np.int64)


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data directory, a private manifest and a fake download."""
    source = tmp_path / "published.hdf5"
    make_hdf5(source)
    monkeypatch.setattr(datasets, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(datasets, "download", lambda url, dest: shutil.copyfile(source, dest))
    (tmp_path / "data" / "raw").mkdir(parents=True)
    return tmp_path


def test_convert_keeps_vectors_exactly(tmp_path: Path) -> None:
    src = tmp_path / "x.hdf5"
    make_hdf5(src)
    out = tmp_path / "out"
    info = datasets.convert(src, out, "l2")
    with h5py.File(src, "r") as f:
        np.testing.assert_array_equal(read_bin(out / "base.fbin"), f["train"][:])
        np.testing.assert_array_equal(read_bin(out / "query.fbin"), f["test"][:])
        np.testing.assert_array_equal(read_bin(out / "gt_annb.ibin"), f["neighbors"][:])
    assert info["base"] == [50, 8]
    assert info["gt_annb_k"] == 10
    on_disk = json.loads((out / "info.json").read_text(encoding="utf-8"))
    assert on_disk == info


def test_unpinned_dataset_is_refused_without_record(sandbox: Path) -> None:
    with pytest.raises(datasets.ManifestError, match="--record"):
        datasets.fetch("sift-128-euclidean", root=sandbox / "data")


def test_record_then_fetch_verifies(sandbox: Path) -> None:
    datasets.fetch("sift-128-euclidean", record=True, root=sandbox / "data")
    entry = datasets.load_manifest()["sift-128-euclidean"]
    assert set(entry["outputs"]) == set(datasets.OUTPUTS)
    # A second fetch reuses the download and checks every digest.
    datasets.fetch("sift-128-euclidean", root=sandbox / "data")


def test_changed_download_is_refused(sandbox: Path) -> None:
    datasets.fetch("sift-128-euclidean", record=True, root=sandbox / "data")
    raw = sandbox / "data" / "raw" / "sift-128-euclidean.hdf5"
    make_hdf5(raw, n=51)
    with pytest.raises(datasets.ManifestError, match="SHA-256"):
        datasets.fetch("sift-128-euclidean", root=sandbox / "data")


def test_out_of_range_neighbour_ids_are_refused(tmp_path: Path) -> None:
    src = tmp_path / "x.hdf5"
    make_hdf5(src)
    with h5py.File(src, "r+") as f:
        f["neighbors"][0, 0] = 50
    with pytest.raises(datasets.ManifestError, match="outside"):
        datasets.convert(src, tmp_path / "out", "l2")
