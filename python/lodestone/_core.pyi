"""Type stub for the pybind11 module built from src/python/module.cpp (D-057)."""

import enum
from os import PathLike

import numpy as np
import numpy.typing as npt

__version__: str
FORMAT_VERSION: int

_Floats = npt.ArrayLike
_Ids = npt.NDArray[np.int64]
_Dists = npt.NDArray[np.float32]
_Range = tuple[int, int]

class Metric(enum.Enum):
    L2 = 0
    INNER_PRODUCT = 1
    COSINE = 2

class FilterPlan(enum.Enum):
    AUTO = 0
    EXACT = 1
    TRAVERSE = 2
    NAVIGATE = 3

def active_isa() -> str: ...
def exact_knn(
    base: _Floats, queries: _Floats, metric: Metric, k: int, threads: int = 0
) -> tuple[_Ids, _Dists]: ...

class FilterIndex:
    def __init__(
        self,
        label_offsets: npt.ArrayLike | None = None,
        labels: npt.ArrayLike | None = None,
        values: npt.ArrayLike | None = None,
        n: int = 0,
    ) -> None: ...
    def __len__(self) -> int: ...
    def count(
        self,
        any_of: list[int] | None = None,
        all_of: list[int] | None = None,
        range: _Range | None = None,
    ) -> int: ...
    def allowed(
        self,
        any_of: list[int] | None = None,
        all_of: list[int] | None = None,
        range: _Range | None = None,
    ) -> npt.NDArray[np.uint32]: ...
    def memory_bytes(self) -> int: ...

class FilterSearchParams:
    exact_threshold: int
    probe_limit: float
    navigate_rate: float
    force: FilterPlan
    expansion: int
    max_neighbors: int
    def __init__(self) -> None: ...

class HnswIndex:
    def __init__(
        self,
        dim: int,
        metric: Metric,
        M: int = 16,
        ef_construction: int = 200,
        seed: int = 0,
        *,
        capacity: int,
    ) -> None: ...
    def add(self, vectors: _Floats, threads: int = 1) -> None: ...
    def search(
        self, queries: _Floats, k: int, ef: int, threads: int = 0
    ) -> tuple[_Ids, _Dists]: ...
    def search_filtered(
        self,
        queries: _Floats,
        k: int,
        ef: int,
        attributes: FilterIndex,
        any_of: list[int] | None = None,
        all_of: list[int] | None = None,
        range: _Range | None = None,
        params: FilterSearchParams = ...,
        threads: int = 0,
    ) -> tuple[_Ids, _Dists]: ...
    def search_allowed(
        self,
        queries: _Floats,
        k: int,
        ef: int,
        allowed: npt.ArrayLike,
        params: FilterSearchParams = ...,
        threads: int = 0,
    ) -> tuple[_Ids, _Dists]: ...
    def save(self, path: str | PathLike[str]) -> None: ...
    @staticmethod
    def load(path: str | PathLike[str]) -> HnswIndex: ...
    def __len__(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def metric(self) -> Metric: ...
    @property
    def M(self) -> int: ...
    @property
    def ef_construction(self) -> int: ...
    @property
    def seed(self) -> int: ...
    def memory_bytes(self) -> int: ...
    def serialize(self) -> bytes: ...

class ProductQuantizer:
    @staticmethod
    def train(
        index: HnswIndex,
        m: int,
        iterations: int = 25,
        train_size: int = 100000,
        seed: int = 0,
        threads: int = 0,
    ) -> ProductQuantizer: ...
    @property
    def dim(self) -> int: ...
    @property
    def m(self) -> int: ...
    @property
    def metric(self) -> Metric: ...
    @property
    def centroids(self) -> npt.NDArray[np.float32]: ...
    def serialize(self) -> bytes: ...

class PqIndex:
    def __init__(self, index: HnswIndex, pq: ProductQuantizer, threads: int = 0) -> None: ...
    def search(
        self, queries: npt.ArrayLike, k: int, ef: int, rerank: int, threads: int = 0
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    def __len__(self) -> int: ...
    @property
    def search_bytes(self) -> int: ...
    @property
    def rerank_bytes(self) -> int: ...
    @property
    def codes(self) -> npt.NDArray[np.uint8]: ...
