"""Read and write vectors in BigANN's binary format (D-032).

A file is a little-endian uint32 row count, a little-endian uint32 dimension,
then the rows, row-major, little-endian. The suffix gives the element type:

- ``.fbin``  float32 (vectors)
- ``.u8bin`` uint8 (vectors, e.g. YFCC)
- ``.ibin``  int32 (ground-truth neighbour ids)

The C++ reader is ``include/lodestone/bin_io.hpp``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

HEADER_BYTES = 8

SUFFIX_DTYPES: dict[str, np.dtype[np.generic]] = {
    ".fbin": np.dtype("<f4"),
    ".u8bin": np.dtype("u1"),
    ".ibin": np.dtype("<i4"),
}


class BinFormatError(ValueError):
    """A file does not hold what its header and suffix say."""


def dtype_for(path: Path) -> np.dtype[np.generic]:
    try:
        return SUFFIX_DTYPES[path.suffix]
    except KeyError:
        raise BinFormatError(
            f"{path}: unknown suffix {path.suffix!r} (expected one of {sorted(SUFFIX_DTYPES)})"
        ) from None


CHUNK_BYTES = 64 << 20


def write_array(f: BinaryIO, array: npt.NDArray[np.generic]) -> None:
    """Write an array's bytes in C order, at most 64 MiB per call. One large
    write to a file on a network or WSL share can fail with EINVAL."""
    data = memoryview(np.ascontiguousarray(array).reshape(-1).view(np.uint8))
    for start in range(0, len(data), CHUNK_BYTES):
        f.write(data[start : start + CHUNK_BYTES])


def write_bin(path: Path, array: npt.NDArray[np.generic]) -> None:
    """Write a 2-D array. Its dtype must already match the suffix: nothing is
    converted silently. The file is written beside its target and renamed into
    place, so a reader never sees half a file."""
    dtype = dtype_for(path)
    if array.ndim != 2:
        raise BinFormatError(f"{path}: expected a 2-D array, got {array.ndim}-D")
    if array.dtype.newbyteorder("<") != dtype.newbyteorder("<"):
        raise BinFormatError(f"{path}: array is {array.dtype}, the suffix needs {dtype}")
    rows, cols = array.shape
    if rows >= 2**32 or cols >= 2**32:
        raise BinFormatError(f"{path}: shape {array.shape} does not fit uint32")
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as f:
        f.write(np.array([rows, cols], dtype="<u4").tobytes())
        write_array(f, np.ascontiguousarray(array, dtype=dtype))
    os.replace(tmp, path)


def read_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        raw = f.read(HEADER_BYTES)
    if len(raw) != HEADER_BYTES:
        raise BinFormatError(f"{path}: shorter than the {HEADER_BYTES}-byte header")
    rows, cols = (int(x) for x in np.frombuffer(raw, dtype="<u4"))
    return rows, cols


def read_bin(path: Path, *, mmap: bool = False) -> npt.NDArray[np.generic]:
    """Read a whole file as a (rows, cols) array, checking its size exactly."""
    dtype = dtype_for(path)
    rows, cols = read_header(path)
    expected = HEADER_BYTES + rows * cols * dtype.itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise BinFormatError(
            f"{path}: header says {rows} x {cols} ({expected} bytes), file has {actual} bytes"
        )
    if mmap:
        return np.memmap(path, dtype=dtype, mode="r", offset=HEADER_BYTES, shape=(rows, cols))
    data = np.fromfile(path, dtype=dtype, offset=HEADER_BYTES)
    return data.reshape(rows, cols)
