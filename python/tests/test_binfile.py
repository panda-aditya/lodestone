from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from lodestone.binfile import BinFormatError, read_bin, read_header, write_bin

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "data"


@pytest.mark.parametrize(
    ("suffix", "dtype"), [(".fbin", np.float32), (".u8bin", np.uint8), (".ibin", np.int32)]
)
def test_round_trip(tmp_path: Path, suffix: str, dtype: type) -> None:
    rng = np.random.default_rng(1)
    array: npt.NDArray[np.generic] = (rng.random((7, 5)) * 100).astype(dtype)
    path = tmp_path / f"x{suffix}"
    write_bin(path, array)
    assert read_header(path) == (7, 5)
    assert path.stat().st_size == 8 + array.nbytes
    np.testing.assert_array_equal(read_bin(path), array)
    np.testing.assert_array_equal(read_bin(path, mmap=True), array)
    assert not path.with_name(path.name + ".part").exists()


def test_empty_array_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "empty.fbin"
    write_bin(path, np.zeros((0, 4), dtype=np.float32))
    assert read_bin(path).shape == (0, 4)


def test_wrong_dtype_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BinFormatError, match="suffix needs"):
        write_bin(tmp_path / "x.fbin", np.zeros((2, 2), dtype=np.float64))


def test_unknown_suffix_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BinFormatError, match="unknown suffix"):
        write_bin(tmp_path / "x.npy", np.zeros((2, 2), dtype=np.float32))


def test_one_dimensional_array_is_refused(tmp_path: Path) -> None:
    with pytest.raises(BinFormatError, match="2-D"):
        write_bin(tmp_path / "x.fbin", np.zeros(3, dtype=np.float32))


def test_truncated_and_oversized_files_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.fbin"
    write_bin(path, np.ones((3, 2), dtype=np.float32))
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(BinFormatError, match="file has"):
        read_bin(path)
    path.write_bytes(data + b"\0")
    with pytest.raises(BinFormatError, match="file has"):
        read_bin(path)
    path.write_bytes(data[:5])
    with pytest.raises(BinFormatError, match="header"):
        read_bin(path)


def test_committed_fixtures_are_what_write_bin_produces(tmp_path: Path) -> None:
    """tests/data/*.fbin and *.ibin are read by the C++ tests; they must be
    exactly the bytes this module writes, so both readers agree on the format."""
    fbin = np.array([[1.5, -2.0, 0.0], [3.25, 1e-30, -7.0]], dtype=np.float32)
    ibin = np.array([[0, 1], [2147483647, -1], [5, 6]], dtype=np.int32)
    for name, array in (("small.fbin", fbin), ("small.ibin", ibin)):
        write_bin(tmp_path / name, array)
        assert (FIXTURES / name).read_bytes() == (tmp_path / name).read_bytes(), name
